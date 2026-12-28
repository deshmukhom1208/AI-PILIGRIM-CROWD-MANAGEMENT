import os
import re
import time
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import (
    Flask, Response, request, redirect, url_for, flash,
    render_template_string, send_from_directory, jsonify
)
from ultralytics import YOLO
from werkzeug.utils import secure_filename

# ============================================================
# Avishkar: AI Pilgrim Crowd Monitoring + Missing Person Review
# Local prototype. No facial recognition is used.
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "references"
SNAPSHOT_DIR = DATA_DIR / "sightings"
DB_PATH = DATA_DIR / "avishkar.db"

for folder in (DATA_DIR, UPLOAD_DIR, SNAPSHOT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)

app.secret_key = os.environ.get("AVISHKAR_SECRET_KEY", "change-this-local-demo-key")

# Configuration
CAMERA_INDEX = int(os.environ.get("AVISHKAR_CAMERA_INDEX", "0"))
MODEL_NAME = os.environ.get("AVISHKAR_MODEL", "yolo11n.pt")
DEFAULT_CROWD_THRESHOLD = 15
DEFAULT_MATCH_THRESHOLD = 65.0
SIGHTING_COOLDOWN_SECONDS = 20
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# RFID listener is managed only by rfid_manager.py; configure port with AVISHKAR_RFID_PORT.

# Shared state: exactly one background camera worker reads the camera.
state_lock = threading.Lock()
camera = None
model = None
worker_started = False
worker_thread = None
latest_jpeg = None
latest_count = 0
latest_status = "STARTING"
latest_error = ""
last_frame_time = None
reference_cases = {}  # case_id -> {label, upper_hist, lower_hist, path}
match_threshold = DEFAULT_MATCH_THRESHOLD
crowd_threshold = DEFAULT_CROWD_THRESHOLD
last_saved_by_case = {}
next_track_id = None


def db_connect():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with db_connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                age TEXT,
                category TEXT,
                description TEXT,
                last_seen TEXT,
                contact TEXT,
                tag_id TEXT,
                status TEXT NOT NULL DEFAULT 'OPEN',
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sightings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_id INTEGER,
                case_name TEXT,
                timestamp TEXT NOT NULL,
                score REAL NOT NULL,
                upper_score REAL,
                lower_score REAL,
                snapshot TEXT NOT NULL,
                review_status TEXT NOT NULL DEFAULT 'PENDING',
                track_id INTEGER,
                FOREIGN KEY(case_id) REFERENCES reports(id)
            )
        """)
        conn.commit()


def allowed_image(filename):
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def make_hist(crop):
    """Normalized HSV histogram for clothing colour comparison."""
    if crop is None or crop.size == 0:
        return None
    h, w = crop.shape[:2]
    if h < 12 or w < 8:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1, norm_type=cv2.NORM_L1)
    return hist


def clothing_features(image):
    """Split a person image into approximate upper/lower regions."""
    if image is None or image.size == 0:
        return None, None
    h, w = image.shape[:2]
    if h < 30 or w < 12:
        return None, None
    # Avoid a little of the head and feet; this is a rough crop, not pose estimation.
    upper = image[int(h * 0.18):int(h * 0.58), :]
    lower = image[int(h * 0.58):int(h * 0.95), :]
    return make_hist(upper), make_hist(lower)


def similarity(hist_a, hist_b):
    if hist_a is None or hist_b is None:
        return None
    distance = cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_BHATTACHARYYA)
    return float(np.clip(1.0 - distance, 0.0, 1.0) * 100.0)


def compare_person_to_case(person_crop, case):
    up, low = clothing_features(person_crop)
    up_score = similarity(case.get("upper_hist"), up)
    low_score = similarity(case.get("lower_hist"), low)
    scores = []
    if up_score is not None:
        scores.append((up_score, 0.6))
    if low_score is not None:
        scores.append((low_score, 0.4))
    if not scores:
        return None, up_score, low_score
    weight_total = sum(weight for _, weight in scores)
    total = sum(score * weight for score, weight in scores) / weight_total
    return round(total, 1), round(up_score, 1) if up_score is not None else None, round(low_score, 1) if low_score is not None else None


def load_open_cases():
    """Load reference images for open reports; histogram comparison only."""
    global reference_cases
    cases = {}
    try:
        with db_connect() as conn:
            rows = conn.execute(
                "SELECT id, name FROM reports WHERE status = 'OPEN' ORDER BY id DESC"
            ).fetchall()
        for row in rows:
            image_path = UPLOAD_DIR / f"case_{row['id']}.jpg"
            if not image_path.exists():
                # Also support the original uploaded extension.
                matches = list(UPLOAD_DIR.glob(f"case_{row['id']}.*"))
                if matches:
                    image_path = matches[0]
            if image_path.exists():
                img = cv2.imread(str(image_path))
                if img is not None:
                    up, low = clothing_features(img)
                    cases[row["id"]] = {
                        "label": row["name"],
                        "upper_hist": up,
                        "lower_hist": low,
                        "path": str(image_path),
                    }
    except Exception as exc:
        print("Could not load reference cases:", exc)
    with state_lock:
        reference_cases = cases


def save_sighting(frame, case_id, case_name, score, upper_score, lower_score, track_id):
    now = time.time()
    with state_lock:
        previous = last_saved_by_case.get(case_id, 0)
        if now - previous < SIGHTING_COOLDOWN_SECONDS:
            return
        last_saved_by_case[case_id] = now

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"sighting_case{case_id}_{stamp}_{int(now * 1000) % 100000}.jpg"
    path = SNAPSHOT_DIR / filename
    if not cv2.imwrite(str(path), frame):
        return

    with db_connect() as conn:
        conn.execute("""
            INSERT INTO sightings
            (case_id, case_name, timestamp, score, upper_score, lower_score,
             snapshot, review_status, track_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)
        """, (
            case_id, case_name, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            score, upper_score, lower_score, filename, track_id
        ))
        conn.commit()


def camera_worker():
    global camera, model, latest_jpeg, latest_count, latest_status, latest_error, last_frame_time
    try:
        print(f"Loading YOLO model: {MODEL_NAME}")
        model = YOLO(MODEL_NAME)  # Downloads model on first run if needed.
        camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        if not camera.isOpened():
            camera.release()
            camera = cv2.VideoCapture(CAMERA_INDEX)
        if not camera.isOpened():
            with state_lock:
                latest_status = "CAMERA ERROR"
                latest_error = f"Could not open camera index {CAMERA_INDEX}. Close apps using the camera or change AVISHKAR_CAMERA_INDEX."
            return

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
        load_open_cases()

        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                with state_lock:
                    latest_status = "CAMERA ERROR"
                    latest_error = "Camera opened but no frame was received."
                time.sleep(0.25)
                continue

            try:
                result = model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=[0],
                    conf=0.35,
                    verbose=False
                )[0]

                annotated = frame.copy()
                boxes = result.boxes
                count = 0
                current_cases = {}
                with state_lock:
                    current_cases = dict(reference_cases)
                    active_crowd_threshold = crowd_threshold
                    active_match_threshold = match_threshold

                if boxes is not None:
                    count = len(boxes)
                    for box in boxes:
                        coords = box.xyxy[0].cpu().numpy().astype(int)
                        x1, y1, x2, y2 = coords.tolist()
                        x1 = max(0, x1); y1 = max(0, y1)
                        x2 = min(frame.shape[1], x2); y2 = min(frame.shape[0], y2)
                        if x2 <= x1 or y2 <= y1:
                            continue

                        track_id = None
                        if box.id is not None:
                            try:
                                track_id = int(box.id[0].cpu().item())
                            except Exception:
                                track_id = None

                        crop = frame[y1:y2, x1:x2]
                        best = None
                        for case_id, case in current_cases.items():
                            score, up_score, low_score = compare_person_to_case(crop, case)
                            if score is not None and (best is None or score > best[0]):
                                best = (score, case_id, case, up_score, low_score)

                        is_candidate = best is not None and best[0] >= active_match_threshold
                        if is_candidate:
                            color = (0, 190, 255)  # amber: needs human review
                            label = f"REVIEW CANDIDATE {best[0]:.0f}% | Case #{best[1]}"
                        else:
                            color = (45, 210, 115)
                            label = f"Person {track_id if track_id is not None else ''}".strip()

                        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                        text_y = max(24, y1 - 8)
                        cv2.putText(annotated, label[:60], (x1, text_y),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)

                        if is_candidate:
                            save_sighting(
                                annotated, best[1], best[2]["label"], best[0],
                                best[3], best[4], track_id
                            )

                crowd_high = count >= active_crowd_threshold
                status = "HIGH CROWD" if crowd_high else "NORMAL"
                cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 42),
                              (30, 30, 30), -1)
                cv2.putText(
                    annotated,
                    f"PEOPLE: {count}   CROWD STATUS: {status}",
                    (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                    (0, 80, 255) if crowd_high else (80, 230, 140), 2, cv2.LINE_AA
                )

                ok, encoded = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok:
                    with state_lock:
                        latest_jpeg = encoded.tobytes()
                        latest_count = count
                        latest_status = status
                        latest_error = ""
                        last_frame_time = datetime.now().strftime("%H:%M:%S")
            except Exception as exc:
                with state_lock:
                    latest_error = f"Frame processing error: {exc}"
                    latest_status = "PROCESSING ERROR"
                print("Frame processing error:", exc)
                time.sleep(0.1)

    except Exception as exc:
        with state_lock:
            latest_status = "STARTUP ERROR"
            latest_error = str(exc)
        print("Camera worker failed:", exc)
    finally:
        if camera is not None:
            camera.release()


def start_worker():
    global worker_started, worker_thread
    if not worker_started:
        worker_started = True
        worker_thread = threading.Thread(target=camera_worker, daemon=True)
        worker_thread.start()


init_db()
start_worker()


HTML = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Avishkar | Pilgrim Safety Intelligence</title>
<style>
:root{--bg:#0b1020;--panel:#121a2e;--panel2:#18223a;--line:#283552;--text:#edf2ff;--muted:#a0aec8;--cyan:#64d8ff;--green:#48d597;--amber:#ffbd59;--red:#ff7373}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at top right,#18284a 0,#0b1020 44%);color:var(--text);font-family:Inter,Segoe UI,Arial,sans-serif}
header{padding:22px 28px;border-bottom:1px solid var(--line);display:flex;justify-content:space-between;align-items:center;gap:15px;flex-wrap:wrap;background:#0b1020cc}
.brand{display:flex;gap:13px;align-items:center}.logo{width:44px;height:44px;border-radius:14px;background:linear-gradient(135deg,#35c6ee,#6579ff);display:grid;place-items:center;font-size:22px;font-weight:900;color:#081020}
h1{font-size:20px;margin:0 0 5px} .subtitle{color:var(--muted);font-size:12px;letter-spacing:.08em;text-transform:uppercase}
.pill{padding:8px 12px;border:1px solid var(--line);border-radius:999px;color:var(--muted);font-size:12px}
main{max-width:1500px;margin:auto;padding:24px;display:grid;gap:18px}
.kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px}.card,.panel{background:linear-gradient(145deg,#141e34,#10182b);border:1px solid var(--line);border-radius:18px;box-shadow:0 12px 35px #0002}
.card{padding:18px}.metric-label{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.08em}.metric{font-size:30px;font-weight:750;margin:9px 0 4px}.metric-note{font-size:12px;color:var(--muted)}
.layout{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(310px,1fr);gap:18px}.panel{padding:18px;min-width:0}.panel-head{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:14px}.panel h2{font-size:16px;margin:0}.live{color:var(--green);font-size:11px;letter-spacing:.12em;font-weight:800}
.feed{width:100%;display:block;aspect-ratio:16/9;object-fit:contain;background:#060a13;border-radius:12px;border:1px solid var(--line)}
.note{font-size:12px;color:var(--muted);line-height:1.6;margin-top:10px}.status{display:inline-block;padding:6px 10px;border-radius:8px;background:#143b2d;color:var(--green);font-weight:700;font-size:12px}.status.warn{background:#4a3018;color:var(--amber)}.status.error{background:#4a2028;color:var(--red)}
.form-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}.full{grid-column:1/-1}label{font-size:12px;color:var(--muted);display:block;margin-bottom:6px}input,select,textarea{width:100%;background:#0b1324;color:var(--text);border:1px solid #30405e;border-radius:9px;padding:10px 11px;font:inherit;font-size:13px}textarea{min-height:75px;resize:vertical}button,.button{background:linear-gradient(135deg,#36bfe7,#6d7cff);border:0;border-radius:9px;padding:11px 14px;color:#07101e;font-weight:800;cursor:pointer;text-decoration:none;font-size:13px;display:inline-block}button.secondary,.button.secondary{background:#202d48;color:var(--text);border:1px solid #354565}
table{width:100%;border-collapse:collapse;font-size:12px}th,td{text-align:left;padding:11px 8px;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--muted);font-weight:600}td{overflow-wrap:anywhere}.table-wrap{overflow-x:auto}.thumb{width:96px;height:58px;object-fit:cover;border-radius:7px;border:1px solid var(--line)}.score{font-weight:800;color:var(--amber)}.flash{padding:11px 14px;background:#20364c;border:1px solid #355875;border-radius:10px;font-size:13px}.section-grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.small{font-size:11px;color:var(--muted)}.inline-form{display:flex;gap:6px;align-items:center}.inline-form select{min-width:100px;padding:7px}.inline-form button{padding:8px}
footer{text-align:center;color:var(--muted);font-size:11px;padding:10px 24px 28px}
@media(max-width:950px){.layout,.section-grid{grid-template-columns:1fr}.kpis{grid-template-columns:repeat(2,1fr)}}@media(max-width:560px){main{padding:13px}.kpis{grid-template-columns:1fr 1fr}.metric{font-size:24px}.panel{padding:13px}.form-grid{grid-template-columns:1fr}.full{grid-column:auto}header{padding:16px}}

/* Professional navigation shell */
:root{--sidebar-width:252px;--accent:#6ee7f9;--accent-2:#818cf8;--surface:#10192b}
body{background:#080e1a;min-height:100vh}
.sidebar{position:fixed;inset:0 auto 0 0;width:var(--sidebar-width);z-index:50;padding:22px 14px;background:linear-gradient(180deg,#0d1728 0%,#0a1120 100%);border-right:1px solid #26344d;display:flex;flex-direction:column;gap:5px;overflow-y:auto}
.side-brand{display:flex;align-items:center;gap:11px;padding:8px 9px 25px;border-bottom:1px solid #26344d;margin-bottom:14px}
.side-brand strong{display:block;font-size:14px;letter-spacing:.13em}.side-brand small{display:block;color:#8da1bf;font-size:9px;letter-spacing:.13em;margin-top:4px}
.side-label{color:#7183a0;font-size:9px;letter-spacing:.16em;font-weight:800;padding:13px 12px 5px}
.side-link{display:flex;align-items:center;gap:12px;padding:11px 12px;border:1px solid transparent;border-radius:10px;color:#aab9d1;text-decoration:none;font-size:12px;font-weight:650;transition:all .16s ease}
.side-link span{display:inline-grid;place-items:center;width:20px;height:20px;font-size:17px;color:#91a5c5}
.side-link:hover,.side-link.active{background:linear-gradient(100deg,#1b3651,#202b4b);border-color:#345170;color:#f2f7ff}.side-link.active span{color:var(--accent)}
.side-footer{margin-top:auto;padding:18px 12px 6px;border-top:1px solid #26344d;color:#dce7fa;font-size:11px}.side-footer small{color:#8da1bf;margin-left:16px}.online-dot{display:inline-block;width:7px;height:7px;background:#4adea3;border-radius:50%;margin-right:7px;box-shadow:0 0 12px #4adea366}
.app-shell{margin-left:var(--sidebar-width);min-width:0}.app-shell>header{position:sticky;top:0;z-index:20;padding:16px 26px;background:#0b1323eF;backdrop-filter:blur(16px);border-bottom:1px solid #26344d}
.app-shell>main{max-width:none;padding:24px 26px;gap:18px}.app-shell>footer{padding:12px 24px 24px}
.mobile-menu{display:none;position:fixed;top:12px;left:12px;z-index:70;background:#182742;color:#fff;border:1px solid #344a6a;border-radius:10px;padding:10px 12px}
.panel,.card{box-shadow:0 16px 38px #0002}.panel{scroll-margin-top:95px}.kpis,.layout,.section-grid{scroll-margin-top:95px}
.panel-head h2{font-size:16px;letter-spacing:-.02em}.pill{background:#111d30}.status{border-radius:999px}
button:focus-visible,a:focus-visible,input:focus-visible,select:focus-visible,textarea:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
#participants-section{scroll-margin-top:95px}
@media(max-width:1000px){:root{--sidebar-width:220px}.app-shell>main{padding:18px}}
@media(max-width:760px){.sidebar{transform:translateX(-100%);transition:transform .2s ease;width:260px;box-shadow:20px 0 45px #0005}.sidebar.open{transform:translateX(0)}.app-shell{margin-left:0}.mobile-menu{display:block}.app-shell>header{padding:16px 16px 16px 62px}.app-shell>main{padding:14px}.app-shell .pill{max-width:100%}}

</style>
</head>
<body>
<aside class="sidebar" id="app-sidebar">
  <div class="side-brand"><div class="logo">A</div><div><strong>AVISHKAR</strong><small>SAFETY INTELLIGENCE</small></div></div>
  <div class="side-label">WORKSPACE</div>
  <a class="side-link active" href="#dashboard-section"><span>▦</span> Overview</a>
  <a class="side-link" href="#camera-section"><span>◉</span> Live Monitoring</a>
  <div class="side-label">RFID MANAGEMENT</div>
  <a class="side-link" href="#registration-section"><span>＋</span> ID Registration</a>
  <a class="side-link" href="#checkpoint-section"><span>⌁</span> RFID Checkpoint</a>
  <a class="side-link" href="#participants-section"><span>♙</span> Participant Records</a>
  <div class="side-label">MISSING PERSON</div>
  <a class="side-link" href="#missing-case-section"><span>＋</span> New Case</a>
  <a class="side-link" href="#sightings-section"><span>⌕</span> Candidate Sightings</a>
  <a class="side-link" href="#cases-section"><span>▤</span> Case Register</a>
  <a class="side-link" href="#settings-section"><span>⚙</span> Settings & Status</a>
  <div class="side-footer"><span class="online-dot"></span> Local system<br><small>No facial recognition</small></div>
</aside>
<div class="app-shell">
<button class="mobile-menu" id="mobile-menu" aria-label="Toggle navigation">☰</button>
<header>
  <div class="brand"><div class="logo">A</div><div><h1>Avishkar · Pilgrim Safety Intelligence</h1><div class="subtitle">Crowd monitoring & missing-person review</div></div></div>
  <div class="pill">LOCAL PROTOTYPE · NO FACIAL RECOGNITION</div>
</header>
<main>
{% with messages = get_flashed_messages() %}{% if messages %}{% for message in messages %}<div class="flash">{{ message }}</div>{% endfor %}{% endif %}{% endwith %}
<section class="kpis" id="dashboard-section">
  <div class="card"><div class="metric-label">People in current frame</div><div class="metric" id="people">{{ count }}</div><div class="metric-note">YOLO person detections</div></div>
  <div class="card"><div class="metric-label">Crowd status</div><div class="metric"><span id="crowd" class="status {{ 'warn' if status == 'HIGH CROWD' else ('error' if 'ERROR' in status else '') }}">{{ status }}</span></div><div class="metric-note">Threshold: <span id="crowd-threshold">{{ crowd_threshold }}</span> people</div></div>
  <div class="card"><div class="metric-label">Open missing-person cases</div><div class="metric">{{ open_cases }}</div><div class="metric-note">Cases with status OPEN</div></div>
  <div class="card"><div class="metric-label">Pending sightings</div><div class="metric">{{ pending_sightings }}</div><div class="metric-note">Require operator review</div></div>
</section>
<section class="layout" id="operations-section">
  <div class="panel" id="camera-section">
    <div class="panel-head"><h2>Live camera analytics</h2><span class="live">● LIVE <span id="frame-time">{{ frame_time or 'waiting' }}</span></span></div>
    <img class="feed" src="{{ url_for('video_feed') }}" alt="Live camera feed">
    <div style="display:flex;justify-content:space-between;gap:10px;align-items:center;flex-wrap:wrap;margin-top:12px">
      <span id="error" class="small">{{ error }}</span>
      <a class="button secondary" href="{{ url_for('index') }}">Refresh dashboard</a>
    </div>
    <div class="note">Crowd count represents people detected in the current frame, not unique visitors. A clothing-colour candidate is only a visual lead and must be reviewed by an authorised operator.</div>
  </div>
  <div class="panel" id="missing-case-section">
    <div class="panel-head"><h2>Register missing-person case</h2><span class="pill">CASE INTAKE</span></div>
    <form action="{{ url_for('add_report') }}" method="post" enctype="multipart/form-data">
      <div class="form-grid">
        <div><label>Person's name / case label *</label><input name="name" required maxlength="100" placeholder="e.g. Child - Case 01"></div>
        <div><label>Age</label><input name="age" maxlength="20" placeholder="Approximate age"></div>
        <div><label>Category</label><select name="category"><option>Child</option><option>Older adult</option><option>Other</option></select></div>
        <div><label>Contact (optional)</label><input name="contact" maxlength="100" placeholder="Authorised contact"></div>
        <div class="full"><label>Description</label><textarea name="description" maxlength="1000" placeholder="Clothing, height, distinguishing non-sensitive details"></textarea></div>
        <div class="full"><label>Last seen / location</label><input name="last_seen" maxlength="200" placeholder="Checkpoint or location"></div>
        <div class="full"><label>Reference photograph (optional, authorised use only)</label><input type="file" name="reference" accept=".jpg,.jpeg,.png,.webp"></div>
        <div class="full"><button type="submit">Save missing-person case</button></div>
      </div>
    </form>
    <div class="note">Upload a clear, full-body image if available. The prototype compares approximate clothing colours only; it does not recognise faces or verify identity.</div>
  </div>
</section>
<section class="section-grid" id="settings-section">
  <div class="panel">
    <div class="panel-head"><h2>Detection settings</h2></div>
    <form action="{{ url_for('settings') }}" method="post">
      <div class="form-grid">
        <div><label>High-crowd threshold</label><input type="number" name="crowd_threshold" min="1" max="1000" value="{{ crowd_threshold }}" required></div>
        <div><label>Clothing candidate threshold (%)</label><input type="number" name="match_threshold" min="1" max="100" step="1" value="{{ match_threshold }}" required></div>
        <div class="full"><button type="submit">Save settings</button></div>
      </div>
    </form>
    <p class="note">Increasing the match threshold usually reduces candidate alerts but may miss potential matches. A similarity score is not a probability of identity.</p>
  </div>
  <div class="panel">
    <div class="panel-head"><h2>System status</h2><span class="pill">DIAGNOSTICS</span></div>
    <p><span class="small">Camera / processing</span><br><strong>{{ status }}</strong></p>
    <p><span class="small">Last processed frame</span><br><strong>{{ frame_time or 'Not available yet' }}</strong></p>
    <p><span class="small">Model</span><br><strong>{{ model_name }}</strong></p>
    <p class="note">{{ error or 'No current error reported.' }}</p>
  </div>
</section>
<section class="panel" id="registration-section">
  <div class="panel-head"><h2>1. ID Registration</h2><span class="pill">SCAN FIRST · THEN SAVE</span></div>
  <p class="note">Click Scan Card UID, tap the card on the RC522, then enter the participant details and save.</p>
  <div class="form-grid" style="margin-bottom:12px">
    <div class="full"><button type="button" id="scan-registration-btn">Scan Card UID</button> <span id="registration-scan-state" class="small">Ready to scan</span></div>
  </div>
  <form id="rfid-register-form" class="form-grid">
    <div><label>Scanned Card UID</label><input id="rfid-uid" required readonly placeholder="Click Scan Card UID first"></div>
    <div><label>Participant name *</label><input id="rfid-name" required maxlength="100" placeholder="Enter full name"></div>
    <div><label>Age</label><input id="rfid-age" type="number" min="0" max="120" placeholder="Age"></div>
    <div><label>Category *</label><select id="rfid-category"><option>Child</option><option>Elderly</option><option selected>General</option></select></div>
    <div><label>Guardian contact (optional)</label><input id="rfid-guardian" maxlength="100" placeholder="Guardian contact"></div>
    <div><label>Emergency contact (optional)</label><input id="rfid-emergency" maxlength="100" placeholder="Emergency contact"></div>
    <div class="full"><button type="submit">Save Registration</button></div>
  </form>
  <p class="note" id="rfid-message" aria-live="polite">No participant details have been saved yet.</p>
</section>

<section class="panel" id="participants-section">
  <div class="panel-head"><div><h2>Participant Records</h2><p class="note">Registered RFID participants. Select a record in the registration form by scanning the same card to update it.</p></div><span class="pill" id="participants-count">LIVE RECORDS</span></div>
  <div class="table-wrap"><table><thead><tr><th>Name</th><th>Age</th><th>Category</th><th>Card UID</th><th>Registered / Updated</th></tr></thead><tbody id="rfid-participant-rows"><tr><td colspan="5" class="small">Loading participants…</td></tr></tbody></table></div>
</section>

<section class="panel" id="checkpoint-section">
  <div class="panel-head"><h2>2. RFID Checkpoint</h2><span class="pill" id="rfid-connection">Loading RFID status…</span></div>
  <div class="kpis" style="grid-template-columns:repeat(3,minmax(0,1fr));margin-bottom:14px">
    <div class="card"><div class="metric-label">Registered cards</div><div class="metric" id="rfid-registered-count">—</div></div>
    <div class="card"><div class="metric-label">Total scans</div><div class="metric" id="rfid-scan-count">—</div></div>
    <div class="card"><div class="metric-label">Last scanned UID</div><div class="metric" style="font-size:17px" id="rfid-last-uid">—</div><div class="metric-note" id="rfid-last-time">No scan yet</div></div>
  </div>
  <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:12px"><button type="button" id="checkpoint-scan-btn">Scan at Checkpoint</button><span id="checkpoint-message" class="small">Tap a registered card to display saved details.</span></div>
  <div id="checkpoint-result" class="card" style="margin-bottom:14px"><div class="metric-label">Latest checkpoint result</div><p class="note">No card scanned yet.</p></div>
  <h3 style="font-size:14px">Recent checkpoint scans</h3>
  <div class="table-wrap"><table><thead><tr><th>Participant</th><th>Age</th><th>Category</th><th>UID</th><th>Checkpoint</th><th>Scan time</th><th>Status</th></tr></thead><tbody id="rfid-scan-rows"><tr><td colspan="7">Loading scans…</td></tr></tbody></table></div>
</section>
<nav class="panel" style="display:flex;gap:12px;flex-wrap:wrap"><a class="button secondary" href="#registration-section">Open Registration</a><a class="button secondary" href="#checkpoint-section">Open RFID Checkpoint</a></nav>
<section class="panel" id="sightings-section">
  <div class="panel-head"><h2>Recent candidate sightings</h2><span class="pill">HUMAN REVIEW REQUIRED</span></div>
  <div class="table-wrap"><table><thead><tr><th>Snapshot</th><th>Case</th><th>Time</th><th>Colour similarity</th><th>Review</th><th>Update</th></tr></thead><tbody>
  {% for s in sightings %}
  <tr>
    <td><a href="{{ url_for('sighting_image', filename=s['snapshot']) }}" target="_blank"><img class="thumb" src="{{ url_for('sighting_image', filename=s['snapshot']) }}" alt="Sighting snapshot"></a></td>
    <td>#{{ s['case_id'] }} · {{ s['case_name'] }}</td><td>{{ s['timestamp'] }}</td>
    <td><span class="score">{{ '%.1f'|format(s['score']) }}%</span><div class="small">Upper {{ '%.1f'|format(s['upper_score']) if s['upper_score'] is not none else '—' }}% · Lower {{ '%.1f'|format(s['lower_score']) if s['lower_score'] is not none else '—' }}%</div></td>
    <td>{{ s['review_status'] }}</td>
    <td><form class="inline-form" action="{{ url_for('review_sighting', sighting_id=s['id']) }}" method="post"><select name="review_status"><option>PENDING</option><option>REVIEWED - NOT MATCH</option><option>POSSIBLE MATCH</option><option>CLOSED</option></select><button type="submit">Save</button></form></td>
  </tr>
  {% else %}<tr><td colspan="6" class="small">No candidate sightings yet. Add a case with a reference photograph to enable clothing comparison.</td></tr>{% endfor %}
  </tbody></table></div>
</section>
<section class="panel" id="cases-section">
  <div class="panel-head"><h2>Missing-person case register</h2><span class="pill">{{ reports|length }} TOTAL</span></div>
  <div class="table-wrap"><table><thead><tr><th>Case</th><th>Details</th><th>Last seen</th><th>Reference</th><th>Status</th><th>Update</th></tr></thead><tbody>
  {% for r in reports %}
  <tr><td><strong>#{{ r['id'] }} · {{ r['name'] }}</strong><div class="small">Created {{ r['created_at'] }}</div></td>
  <td>{{ r['category'] or '—' }} · Age {{ r['age'] or '—' }}<div class="small">{{ r['description'] or '' }}</div></td>
  <td>{{ r['last_seen'] or '—' }}</td><td>{% if r['has_reference'] %}<span class="status">Uploaded</span>{% else %}<span class="small">No image</span>{% endif %}</td><td>{{ r['status'] }}</td>
  <td><form class="inline-form" action="{{ url_for('update_report', report_id=r['id']) }}" method="post"><select name="status"><option>OPEN</option><option>RESOLVED</option><option>ARCHIVED</option></select><button type="submit">Save</button></form></td></tr>
  {% else %}<tr><td colspan="6" class="small">No cases registered yet.</td></tr>{% endfor %}
  </tbody></table></div>
</section>
</main>
<footer>Avishkar · Local prototype · Protect personal information and obtain consent before collecting or processing images.</footer>
</div>
<script>

// Sidebar navigation: highlight the selected section and close the drawer on mobile.
const sidebar=document.getElementById('app-sidebar');
const mobileMenu=document.getElementById('mobile-menu');
if(mobileMenu) mobileMenu.addEventListener('click',()=>sidebar.classList.toggle('open'));
document.querySelectorAll('.side-link').forEach(link=>link.addEventListener('click',()=>{
  document.querySelectorAll('.side-link').forEach(item=>item.classList.remove('active'));
  link.classList.add('active'); sidebar.classList.remove('open');
}));

async function refreshStatus(){
 try{
  const r=await fetch('/status'); const d=await r.json();
  document.getElementById('people').textContent=d.count;
  const c=document.getElementById('crowd'); c.textContent=d.status;
  c.className='status'+(d.status==='HIGH CROWD'?' warn':(d.status.includes('ERROR')?' error':''));
  document.getElementById('crowd-threshold').textContent=d.crowd_threshold;
  document.getElementById('frame-time').textContent=d.frame_time||'waiting';
  document.getElementById('error').textContent=d.error||'';
 }catch(e){}
}
setInterval(refreshStatus,2000);

async function refreshRFID(){
  try {
    const response = await fetch('/api/rfid'); const data = await response.json();
    document.getElementById('rfid-connection').textContent = 'Serial: ' + data.serial_status + (data.serial_error ? ' · ' + data.serial_error : '');
    document.getElementById('rfid-registered-count').textContent = data.participants.length;
    document.getElementById('participants-count').textContent = data.participants.length + ' REGISTERED';
    const participantsBody=document.getElementById('rfid-participant-rows'); participantsBody.replaceChildren();
    if(!data.participants.length){const row=document.createElement('tr');const cell=document.createElement('td');cell.colSpan=5;cell.textContent='No participants registered yet.';row.appendChild(cell);participantsBody.appendChild(row);}
    else for(const person of data.participants){const row=document.createElement('tr');[person.name,person.age??'—',person.category,person.uid,person.registered_at||'—'].forEach(value=>{const cell=document.createElement('td');cell.textContent=value==null?'—':String(value);row.appendChild(cell);});participantsBody.appendChild(row);}

    document.getElementById('rfid-scan-count').textContent = data.total_scans;
    document.getElementById('rfid-last-uid').textContent = data.last_uid || '—';
    document.getElementById('rfid-last-time').textContent = data.last_scan_time || 'No scan yet';
    const body = document.getElementById('rfid-scan-rows'); body.replaceChildren();
    if (!data.scans.length) { const row=document.createElement('tr'); const cell=document.createElement('td'); cell.colSpan=7; cell.textContent='No RFID scans recorded yet.'; row.appendChild(cell); body.appendChild(row); }
    else for (const scan of data.scans) { const row=document.createElement('tr'); [scan.name || 'Unregistered card', scan.age ?? '—', scan.category || '—', scan.uid, scan.checkpoint, scan.scanned_at, scan.status].forEach(value=>{const cell=document.createElement('td');cell.textContent=value==null?'—':String(value);row.appendChild(cell);}); body.appendChild(row); }
  } catch (error) { document.getElementById('rfid-connection').textContent='RFID API unavailable'; }
}
async function pollRegistrationScan(){
  const button=document.getElementById('scan-registration-btn');
  button.disabled=true; document.getElementById('registration-scan-state').textContent='Waiting for card…';
  try {
    const start=await fetch('/api/rfid/request-scan',{method:'POST'}); const startData=await start.json().catch(()=>({error:'Server returned HTML instead of JSON. Check the Flask terminal and route.'}));
    if(!start.ok) throw new Error(startData.error||'Could not start scan');
    const deadline=Date.now()+30000;
    while(Date.now()<deadline){
      await new Promise(resolve=>setTimeout(resolve,500));
      const r=await fetch('/api/rfid/scan-status'); const d=await r.json().catch(()=>({error:'Scan status endpoint returned a non-JSON response.'})); if(!r.ok) throw new Error(d.error||'Scan status request failed');
      if(d.uid){ document.getElementById('rfid-uid').value=d.uid; document.getElementById('registration-scan-state').textContent='Card captured: '+d.uid; document.getElementById('rfid-message').textContent='UID captured. Enter participant details, then save. Saving the same UID updates its existing record.'; return; }
      if(d.error) throw new Error(d.error);
    }
    throw new Error('Scan timed out. Click Scan Card UID and tap the card again.');
  } catch(e){document.getElementById('registration-scan-state').textContent=e.message;}
  finally{button.disabled=false;}
}
document.getElementById('scan-registration-btn').addEventListener('click',pollRegistrationScan);
document.getElementById('rfid-register-form').addEventListener('submit',async event=>{
  event.preventDefault(); const payload={uid:document.getElementById('rfid-uid').value,name:document.getElementById('rfid-name').value,age:document.getElementById('rfid-age').value,category:document.getElementById('rfid-category').value,guardian_contact:document.getElementById('rfid-guardian').value,emergency_contact:document.getElementById('rfid-emergency').value};
  try{const r=await fetch('/api/rfid/register',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});const d=await r.json();document.getElementById('rfid-message').textContent=d.message||d.error||'Registration request completed.';if(r.ok){event.target.reset();document.getElementById('rfid-uid').value='';document.getElementById('registration-scan-state').textContent='Registration saved';refreshRFID();}}
  catch(e){document.getElementById('rfid-message').textContent='Could not save registration.';}
});
document.getElementById('checkpoint-scan-btn').addEventListener('click',async()=>{
  const btn=document.getElementById('checkpoint-scan-btn');btn.disabled=true;document.getElementById('checkpoint-message').textContent='Waiting for card scan…';
  try{const r=await fetch('/api/rfid/request-checkpoint-scan',{method:'POST'});const d=await r.json();if(!r.ok)throw new Error(d.error||'Could not start checkpoint scan');
    const deadline=Date.now()+30000;while(Date.now()<deadline){await new Promise(resolve=>setTimeout(resolve,500));const sr=await fetch('/api/rfid/checkpoint-status');const result=await sr.json();if(result.event){const p=result.event;document.getElementById('checkpoint-message').textContent=p.status;const card=document.getElementById('checkpoint-result');card.replaceChildren();const title=document.createElement('div');title.className='metric-label';title.textContent=p.status;card.appendChild(title);[["Name",p.name||'Unknown card'],["Age",p.age??'—'],["Category",p.category||'—'],["UID",p.uid],["Checkpoint",p.checkpoint],["Scan time",p.scanned_at]].forEach(([k,v])=>{const line=document.createElement('p');line.style.margin='8px 0';const strong=document.createElement('strong');strong.textContent=k+': ';line.appendChild(strong);line.appendChild(document.createTextNode(String(v)));card.appendChild(line);});refreshRFID();return;}}
    throw new Error('No card detected within 30 seconds. Try again.');
  }catch(e){document.getElementById('checkpoint-message').textContent=e.message;}finally{btn.disabled=false;}
});
refreshRFID();setInterval(refreshRFID,2000);
</script>
</body>
</html>
"""


@app.route("/")
def index():
    with db_connect() as conn:
        reports = conn.execute("SELECT * FROM reports ORDER BY id DESC").fetchall()
        # Check reference files on disk without storing personal image data in the DB.
        report_items = []
        for row in reports:
            item = dict(row)
            item["has_reference"] = any(UPLOAD_DIR.glob(f"case_{row['id']}.*"))
            report_items.append(item)
        sightings = conn.execute(
            "SELECT * FROM sightings ORDER BY id DESC LIMIT 30"
        ).fetchall()
        open_cases = conn.execute("SELECT COUNT(*) FROM reports WHERE status='OPEN'").fetchone()[0]
        pending = conn.execute("SELECT COUNT(*) FROM sightings WHERE review_status='PENDING'").fetchone()[0]
    with state_lock:
        count = latest_count
        status = latest_status
        error = latest_error
        frame_time = last_frame_time
        current_crowd_threshold = crowd_threshold
        current_match_threshold = match_threshold
    return render_template_string(
        HTML, reports=report_items, sightings=sightings,
        open_cases=open_cases, pending_sightings=pending,
        count=count, status=status, error=error, frame_time=frame_time,
        crowd_threshold=current_crowd_threshold,
        match_threshold=current_match_threshold, model_name=MODEL_NAME
    )


@app.route("/add_report", methods=["POST"])
def add_report():
    name = request.form.get("name", "").strip()
    if not name:
        flash("Name / case label is required.")
        return redirect(url_for("index"))

    age = request.form.get("age", "").strip()
    category = request.form.get("category", "Other").strip()
    description = request.form.get("description", "").strip()
    last_seen = request.form.get("last_seen", "").strip()
    contact = request.form.get("contact", "").strip()
    created = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with db_connect() as conn:
        cur = conn.execute("""
            INSERT INTO reports (name, age, category, description, last_seen, contact, tag_id, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, '', 'OPEN', ?)
        """, (name, age, category, description, last_seen, contact, created))
        case_id = cur.lastrowid
        conn.commit()

    file = request.files.get("reference")
    if file and file.filename:
        if not allowed_image(file.filename):
            flash("Case saved, but reference image must be JPG, JPEG, PNG, or WEBP.")
        else:
            safe_name = secure_filename(file.filename)
            ext = Path(safe_name).suffix.lower()
            image_path = UPLOAD_DIR / f"case_{case_id}{ext}"
            file.save(image_path)
            img = cv2.imread(str(image_path))
            if img is None:
                image_path.unlink(missing_ok=True)
                flash("Case saved, but the uploaded image could not be read.")
            else:
                # Normalize accepted reference images to a predictable, bounded size.
                h, w = img.shape[:2]
                scale = min(1.0, 1200 / max(h, w))
                if scale < 1:
                    img = cv2.resize(img, (int(w * scale), int(h * scale)))
                cv2.imwrite(str(image_path), img)
                load_open_cases()
                flash(f"Case #{case_id} saved with a reference photo.")
    else:
        flash(f"Case #{case_id} saved. Add a reference photograph to enable visual comparison.")
    return redirect(url_for("index"))


@app.route("/update_report/<int:report_id>", methods=["POST"])
def update_report(report_id):
    status = request.form.get("status", "OPEN")
    if status not in {"OPEN", "RESOLVED", "ARCHIVED"}:
        flash("Invalid case status.")
        return redirect(url_for("index"))
    with db_connect() as conn:
        conn.execute("UPDATE reports SET status=? WHERE id=?", (status, report_id))
        conn.commit()
    load_open_cases()
    flash(f"Case #{report_id} updated to {status}.")
    return redirect(url_for("index"))


@app.route("/review_sighting/<int:sighting_id>", methods=["POST"])
def review_sighting(sighting_id):
    status = request.form.get("review_status", "PENDING")
    allowed = {"PENDING", "REVIEWED - NOT MATCH", "POSSIBLE MATCH", "CLOSED"}
    if status not in allowed:
        flash("Invalid review status.")
        return redirect(url_for("index"))
    with db_connect() as conn:
        conn.execute("UPDATE sightings SET review_status=? WHERE id=?", (status, sighting_id))
        conn.commit()
    flash(f"Sighting #{sighting_id} review status updated.")
    return redirect(url_for("index"))


@app.route("/settings", methods=["POST"])
def settings():
    global crowd_threshold, match_threshold
    try:
        new_crowd = int(request.form.get("crowd_threshold", DEFAULT_CROWD_THRESHOLD))
        new_match = float(request.form.get("match_threshold", DEFAULT_MATCH_THRESHOLD))
        if not 1 <= new_crowd <= 1000 or not 1 <= new_match <= 100:
            raise ValueError("Settings are outside the allowed range.")
        with state_lock:
            crowd_threshold = new_crowd
            match_threshold = new_match
        flash("Detection settings saved.")
    except ValueError:
        flash("Invalid settings. Crowd threshold must be 1–1000 and match threshold 1–100.")
    return redirect(url_for("index"))


@app.route("/api/rfid", methods=["GET"])
def rfid_api():
    from rfid_manager import dashboard_data
    return jsonify(dashboard_data())


@app.route("/api/rfid/request-scan", methods=["POST"])
def rfid_request_scan_api():
    from rfid_manager import request_registration_scan
    try:
        return jsonify(request_registration_scan())
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 503


@app.route("/api/rfid/scan-status", methods=["GET"])
def rfid_scan_status_api():
    from rfid_manager import registration_scan_status
    return jsonify(registration_scan_status())


@app.route("/api/rfid/request-checkpoint-scan", methods=["POST"])
def rfid_request_checkpoint_scan_api():
    from rfid_manager import request_checkpoint_scan
    try:
        return jsonify(request_checkpoint_scan())
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 503


@app.route("/api/rfid/checkpoint-status", methods=["GET"])
def rfid_checkpoint_status_api():
    from rfid_manager import checkpoint_scan_status
    return jsonify(checkpoint_scan_status())


@app.route("/api/rfid/register", methods=["POST"])
def rfid_register_api():
    from rfid_manager import save_registration
    payload = request.get_json(silent=True) or {}
    try:
        return jsonify(save_registration(payload))
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/status")
def status_api():
    with state_lock:
        return jsonify({
            "count": latest_count,
            "status": latest_status,
            "error": latest_error,
            "frame_time": last_frame_time,
            "crowd_threshold": crowd_threshold,
            "match_threshold": match_threshold
        })


@app.route("/video_feed")
def video_feed():
    def generate():
        # All browsers consume the same latest frame; they do not read the camera themselves.
        last_sent = None
        while True:
            with state_lock:
                frame = latest_jpeg
            if frame is not None and frame is not last_sent:
                last_sent = frame
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nCache-Control: no-cache\r\n\r\n" + frame + b"\r\n")
            time.sleep(0.04)
    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/sightings/<path:filename>")
def sighting_image(filename):
    # Only serve files from the sightings directory.
    return send_from_directory(SNAPSHOT_DIR, filename)


if __name__ == "__main__":
    from rfid_manager import start_rfid
    start_rfid()
    print("\nAvishkar dashboard starting...")
    print("Open: http://127.0.0.1:5000")
    print("Press Ctrl+C to stop.")
    # Keep local-only by default. Do not change host to 0.0.0.0 for this prototype.
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True, use_reloader=False)

"""Single RFID manager shared by Avishkar registration and checkpoint screens."""
import os
import re
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "avishkar.db"  # Same database folder as app.py
SERIAL_PORT = os.environ.get("AVISHKAR_RFID_PORT", "COM3")
BAUD_RATE = int(os.environ.get("AVISHKAR_RFID_BAUD", "9600"))
CHECKPOINT_NAME = os.environ.get("AVISHKAR_RFID_CHECKPOINT", "Main Entrance")
ENABLE_SERIAL = os.environ.get("AVISHKAR_RFID_ENABLED", "1").lower() in {"1", "true", "yes", "on"}

_lock = threading.RLock()
_start_lock = threading.Lock()
_worker_started = False
_serial_status = "NOT STARTED"
_serial_error = ""
_scan_mode = None  # None, 'registration', or 'checkpoint'
_registration_uid = None
_checkpoint_event = None
_last_uid = None
_last_scan_time = None
_last_event_epoch = 0.0


def db():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    with db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS participants (
                uid TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                age INTEGER,
                category TEXT NOT NULL,
                guardian_contact TEXT,
                emergency_contact TEXT,
                registered_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                uid TEXT NOT NULL,
                checkpoint TEXT NOT NULL,
                scanned_at TEXT NOT NULL,
                status TEXT NOT NULL
            )
        """)


def normalize_uid(value):
    parts = re.split(r"[:-]", str(value).strip().upper())
    if not parts or any(not re.fullmatch(r"[0-9A-F]{1,2}", p) for p in parts):
        raise ValueError("Invalid RFID UID received from reader")
    return ":".join(p.zfill(2) for p in parts)


def _serial_ready():
    with _lock:
        if not ENABLE_SERIAL:
            raise RuntimeError("RFID serial listener is disabled. Set AVISHKAR_RFID_ENABLED=1 after checking safe wiring.")
        if _serial_status in {"ERROR", "DISCONNECTED"} and _serial_error:
            # A disconnected listener can reconnect in the background; still allow a request.
            pass


def request_registration_scan():
    global _scan_mode, _registration_uid
    _serial_ready()
    with _lock:
        _scan_mode = "registration"
        _registration_uid = None
    return {"ok": True, "message": "Waiting for one RFID card scan"}


def registration_scan_status():
    global _registration_uid

    with _lock:
        uid = _registration_uid

        if uid:
            _registration_uid = None
            return {
                "uid": uid,
                "waiting": False,
                "error": None
            }

        return {
            "uid": None,
            "waiting": _scan_mode == "registration",
            "error": _serial_error or None
        }


def request_checkpoint_scan():
    global _scan_mode, _checkpoint_event
    _serial_ready()
    with _lock:
        _scan_mode = "checkpoint"
        _checkpoint_event = None
    return {"ok": True, "message": "Waiting for one checkpoint card scan"}


def checkpoint_scan_status():
    global _checkpoint_event
    with _lock:
        event = _checkpoint_event
        if event:
            _checkpoint_event = None
            return {"event": event}
        return {"event": None, "waiting": _scan_mode == "checkpoint", "error": _serial_error if _serial_status in {"ERROR", "DISCONNECTED"} else ""}


def save_registration(payload):
    uid = normalize_uid(payload.get("uid", ""))
    name = str(payload.get("name", "")).strip()
    category = str(payload.get("category", "General")).strip()
    if not name or len(name) > 100:
        raise ValueError("Participant name is required (maximum 100 characters).")
    if category not in {"Child", "Elderly", "General"}:
        raise ValueError("Choose Child, Elderly, or General.")
    age_raw = payload.get("age", "")
    try:
        age = int(age_raw) if str(age_raw).strip() else None
    except (TypeError, ValueError):
        raise ValueError("Age must be a number.")
    if age is not None and not 0 <= age <= 120:
        raise ValueError("Age must be between 0 and 120.")
    guardian = str(payload.get("guardian_contact", "")).strip()[:100]
    emergency = str(payload.get("emergency_contact", "")).strip()[:100]
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    with db() as conn:
        exists = conn.execute("SELECT uid FROM participants WHERE uid=?", (uid,)).fetchone()
        conn.execute("""
            INSERT INTO participants (uid, name, age, category, guardian_contact, emergency_contact, registered_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(uid) DO UPDATE SET name=excluded.name, age=excluded.age,
                category=excluded.category, guardian_contact=excluded.guardian_contact,
                emergency_contact=excluded.emergency_contact, registered_at=excluded.registered_at
        """, (uid, name, age, category, guardian, emergency, now))
    with _lock:
        # Clear any old scan mode; registration only saves after the user submits the form.
        if _scan_mode == "registration":
            globals()["_scan_mode"] = None
    action = "Updated" if exists else "Registered"
    return {"ok": True, "message": f"{action} {name} successfully.", "uid": uid}


def process_uid(raw_uid):
    global _scan_mode, _registration_uid, _checkpoint_event, _last_uid, _last_scan_time, _last_event_epoch
    uid = normalize_uid(raw_uid)
    epoch = time.monotonic()
    with _lock:
        # Ignore a card held on the reader; allow the same card again after 3 seconds.
        if uid == _last_uid and epoch - _last_event_epoch < 3:
            return
        _last_uid, _last_event_epoch = uid, epoch
        mode = _scan_mode
        if mode == "registration":
            _registration_uid = uid
            _scan_mode = None
            _last_scan_time = datetime.now().astimezone().isoformat(timespec="seconds")
            return
        if mode != "checkpoint":
            # Unrequested scans are ignored, so registration and checkpoint actions are explicit.
            return
        _scan_mode = None

    now = datetime.now().astimezone().isoformat(timespec="seconds")
    with db() as conn:
        person = conn.execute("""
            SELECT uid, name, age, category, guardian_contact, emergency_contact
            FROM participants WHERE uid=?
        """, (uid,)).fetchone()
        status = "REGISTERED" if person else "UNKNOWN CARD"
        conn.execute("INSERT INTO scans (uid, checkpoint, scanned_at, status) VALUES (?, ?, ?, ?)",
                     (uid, CHECKPOINT_NAME, now, status))
    event = {
        "uid": uid, "name": person["name"] if person else None,
        "age": person["age"] if person else None,
        "category": person["category"] if person else None,
        "guardian_contact": person["guardian_contact"] if person else None,
        "emergency_contact": person["emergency_contact"] if person else None,
        "checkpoint": CHECKPOINT_NAME, "scanned_at": now, "status": status,
    }
    with _lock:
        _checkpoint_event = event
        _last_uid = uid
        _last_scan_time = now


def _serial_worker():
    global _serial_status, _serial_error
    try:
        import serial
    except ImportError:
        with _lock:
            _serial_status = "ERROR"
            _serial_error = "pyserial is missing. Install it with: python -m pip install pyserial"
        return
    while True:
        try:
            with serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1) as port:
                time.sleep(2)  # Arduino Uno may reset when the port opens.
                with _lock:
                    _serial_status, _serial_error = "CONNECTED", ""
                while True:
                    line = port.readline().decode("utf-8", errors="ignore").strip()
                    match = re.search(r"CARD UID:\s*([0-9A-Fa-f: -]+)", line)
                    if match:
                        try:
                            process_uid(match.group(1))
                        except ValueError as exc:
                            with _lock:
                                _serial_error = str(exc)
        except Exception as exc:
            with _lock:
                _serial_status = "DISCONNECTED"
                _serial_error = f"{type(exc).__name__}: {exc}"
            time.sleep(3)


def start_rfid():
    global _worker_started, _serial_status
    init_db()
    if not ENABLE_SERIAL:
        with _lock:
            _serial_status = "DISABLED"
        print("RFID serial listener disabled. Set AVISHKAR_RFID_ENABLED=1 when hardware is safe and ready.")
        return
    with _start_lock:
        if _worker_started:
            return
        _worker_started = True
    threading.Thread(target=_serial_worker, daemon=True, name="AvishkarRFID").start()


def dashboard_data():
    init_db()
    with db() as conn:
        participants = conn.execute("SELECT uid, name, age, category, registered_at FROM participants ORDER BY name COLLATE NOCASE").fetchall()
        scans = conn.execute("""
            SELECT s.id, s.uid, s.checkpoint, s.scanned_at, s.status,
                   p.name, p.age, p.category
            FROM scans s LEFT JOIN participants p ON p.uid=s.uid
            ORDER BY s.id DESC LIMIT 50
        """).fetchall()
        total_scans = conn.execute("SELECT COUNT(*) FROM scans").fetchone()[0]
    with _lock:
        status, error, uid, stamp = _serial_status, _serial_error, _last_uid, _last_scan_time
    return {"participants": [dict(r) for r in participants], "scans": [dict(r) for r in scans],
            "total_scans": total_scans, "serial_status": status, "serial_error": error,
            "last_uid": uid, "last_scan_time": stamp, "checkpoint": CHECKPOINT_NAME}


init_db()

# AI-PILIGRIM-CROWD-MANAGEMENT
# AI Pilgrimage Crowd Management System

## Overview

AI Pilgrimage Crowd Management is an intelligent crowd monitoring system designed to improve public safety and crowd management during religious gatherings, pilgrimages, and large public events.

The project uses Artificial Intelligence and Computer Vision to detect and monitor people in real time through a webcam. It helps monitor crowd levels, generate alerts, assist in missing-person searches, and support RFID-based participant tracking.

## Features

- **Real-Time Person Detection:** Detects people using YOLO11.
- **Live Webcam Monitoring:** Captures and processes live video using OpenCV.
- **Crowd Counting:** Estimates the number of people detected in the camera feed.
- **Crowd Alerts:** Generates alerts when the crowd exceeds a predefined threshold.
- **Missing Person Assistance:** Uses clothing-colour similarity to identify possible visual matches for human review.
- **RFID Integration:** Supports participant tracking using RFID technology.
- **Web Dashboard:** Displays live video and monitoring information.
- **Database Management:** Uses SQLite to store reports and sightings.

## Technologies Used

- Python
- Flask
- YOLO11
- OpenCV
- NumPy
- HTML
- CSS
- JavaScript
- SQLite
- RFID

## Project Structure

```text
AI-Pilgrimage-Crowd-Management/
│
├── .gitignore
├── README.md
├── app.py
├── rfid_manager.py
└── yolo11n.pt
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the Project Folder

```bash
cd AI-Pilgrimage-Crowd-Management
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install flask opencv-python numpy ultralytics
```

### 6. Run the Application

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

## How It Works

1. The webcam captures live video.
2. YOLO11 detects people in the video stream.
3. OpenCV processes the video frames.
4. The system tracks detected people and calculates the current crowd count.
5. Crowd alerts are generated when the configured threshold is exceeded.
6. Missing-person assistance compares clothing-colour features and displays possible matches for human verification.
7. RFID integration supports participant tracking.

## Important Notes

- A working webcam is required for live monitoring.
- The YOLO11 model file is included in the project.
- Missing-person assistance uses clothing-colour similarity, not facial recognition.
- Similarity scores do not confirm identity. Human verification is necessary.
- RFID hardware is required for actual RFID tracking.
- The application is configured for local use.

## Future Enhancements

- Advanced crowd density analysis.
- Multi-camera monitoring.
- GPS-based location tracking.
- Emergency notification system.
- Improved missing-person assistance.
- Cloud-based monitoring dashboard.

## Author

Developed as an AI-based pilgrimage crowd management project.

## License

This project is intended for educational and development purposes.
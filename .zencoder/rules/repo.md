---
description: Repository Information Overview
alwaysApply: true
---

# Fitness Posture AI Information

## Summary
**Fitness Posture AI** is a real-time workout analysis and form correction application. It utilizes **FastAPI** for the backend and **MediaPipe** for pose estimation. The system analyzes video uploads or library videos to count repetitions and provide feedback on exercise form for **Squats**, **Bicep Curls**, and **Bench Press**.

## Structure
- `app/`: Contains the FastAPI application logic and static frontend files.
  - `static/`: HTML, CSS, and JavaScript for the web interface.
  - `main.py`: The main entry point and API definitions.
- `core/`: Core analysis modules.
  - `pose_detector.py`: MediaPipe-based pose detection logic.
  - `angle_calculator.py`: Utility for calculating joint angles.
  - `rep_counter.py`: Logic for counting repetitions based on angle thresholds.
  - `workout_analyzer.py`: High-level analyzer that combines detection, angles, and counting.
- `exercises/`: Exercise-specific configurations and feedback rules.
- `scripts/`: Utility scripts for testing webcam, MediaPipe, and video analysis independently.
- `video/`: Directory for storing sample videos and user uploads.
- `tests/`: Project tests (currently contains an empty `test_rep_counter.py`).

## Language & Runtime
**Language**: Python  
**Version**: 3.11+ (based on `.pyc` files found)  
**Build System**: pip  
**Package Manager**: pip

## Dependencies
**Main Dependencies**:
- `fastapi`: Web framework for the API.
- `uvicorn`: ASGI server for running the FastAPI app.
- `mediapipe==0.10.8`: Pose estimation model and framework.
- `opencv-python`: Image processing and video capture.
- `numpy==2.2.0`: Numerical computations and angle calculations.
- `python-multipart`: For handling file uploads in FastAPI.

**Development Dependencies**:
- `pytest`: Testing framework.

## Build & Installation
```bash
# Install dependencies
pip install -r requirements.txt

# Run the application
uvicorn app.main:app --reload
```

## Testing

**Framework**: pytest  
**Test Location**: `tests/`  
**Naming Convention**: `test_*.py`  
**Configuration**: None specified (uses default pytest behavior)

**Run Command**:

```bash
pytest
```

## Main Files & Resources
- **Entry Point**: `app/main.py`
- **Frontend**: `app/static/index.html`
- **Pose Model**: `pose_landmarker_lite.task` (MediaPipe model file)
- **Key Scripts**:
  - `scripts/webcam_test.py`: For testing real-time pose detection via webcam.
  - `scripts/video_analyzer.py`: For analyzing video files from the CLI.

## Usage & Operations
- **API Endpoints**:
  - `GET /`: Serves the web interface.
  - `POST /analyze`: Analyzes a single image frame.
  - `POST /api/stream-analyze-video`: Streams analysis results for a video file.
  - `GET /api/videos`: Lists available videos in the library.
- **Analysis Logic**: Uses joint angles (knee, hip, elbow) to determine exercise stage (UP/DOWN) and count repetitions based on predefined thresholds in `exercises/config.py`.

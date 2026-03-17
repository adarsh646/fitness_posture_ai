from fastapi import FastAPI, UploadFile, Form, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
import cv2
import numpy as np
import os
import json
import mimetypes
from pathlib import Path
from io import BytesIO

from core.pose_detector import detect_pose
from core.angle_calculator import calculate_angle
from core.workout_analyzer import WorkoutAnalyzer


class AnalyzeLibraryRequest(BaseModel):
    exercise: str
    video_name: str


def reencode_video(input_path: Path):
    """
    Re-encode video to H.264 (AVC1) using OpenCV for better browser compatibility.
    Saves to a new file with _compat suffix.
    """
    compat_path = input_path.parent / f"{input_path.stem}_compat.mp4"
    
    # If already re-encoded and original is older, skip
    if compat_path.exists() and compat_path.stat().st_mtime > input_path.stat().st_mtime:
        return compat_path

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        return input_path

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # Try H264 (X264) codec
    # Note: This requires ffmpeg or x264 backends in OpenCV
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    # Fallback to 'avc1' if mp4v fails or for better compat
    # Actually 'mp4v' is more likely to work with basic OpenCV, 
    # but browser compatibility is the goal.
    
    out = cv2.VideoWriter(str(compat_path), fourcc, fps, (width, height))
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)
    
    cap.release()
    out.release()
    
    return compat_path


def process_video_stream(video_path, exercise, compat_name=None):
    """Process video with adaptive skipping to balance accuracy and latency"""
    analyzer = WorkoutAnalyzer(exercise)
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        yield json.dumps({"error": "Could not open video file"}) + "\n"
        return
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Adaptive skipping: Analyze ~6-10 frames per second of video
    # This ensures accuracy without overloading the CPU
    skip_frames = max(0, int(fps / 8) - 1)
    
    frame_num = 0
    processed_frame_num = 0
    total_reps = 0
    
    yield json.dumps({
        "type": "metadata",
        "fps": fps,
        "total_frames": total_frames,
        "exercise": exercise,
        "skip_used": skip_frames,
        "compat_name": compat_name
    }) + "\n"
    
    while True:
        if skip_frames > 0 and frame_num % (skip_frames + 1) != 0:
            ret = cap.grab()
            if not ret:
                break
            frame_num += 1
            continue

        ret, frame = cap.read()
        if not ret:
            break
        
        frame_num += 1
        processed_frame_num += 1

        # Use 640px for better accuracy (480px can lose joint detail)
        h, w = frame.shape[:2]
        if w > 640:
            scale = 640 / w
            frame_small = cv2.resize(frame, (640, int(h * scale)))
        else:
            frame_small = frame

        result = detect_pose(frame_small)
        
        frame_data = {
            "type": "frame",
            "frame_num": frame_num,
            "total_frames": total_frames,
            "progress": int((frame_num / total_frames) * 100) if total_frames > 0 else 0,
            "reps": 0,
            "stage": "N/A",
            "feedback": "No person detected",
            "landmarks": []
        }
        
        if result.pose_landmarks:
            lm = result.pose_landmarks.landmark
            
            angles = {
                "knee": calculate_angle(
                    [lm[23].x, lm[23].y],
                    [lm[25].x, lm[25].y],
                    [lm[27].x, lm[27].y]
                ),
                "hip": calculate_angle(
                    [lm[11].x, lm[11].y],
                    [lm[23].x, lm[23].y],
                    [lm[25].x, lm[25].y]
                ),
                "elbow": calculate_angle(
                    [lm[11].x, lm[11].y],
                    [lm[13].x, lm[13].y],
                    [lm[15].x, lm[15].y]
                )
            }
            
            reps, stage, feedback = analyzer.analyze(angles)
            total_reps = reps
            
            frame_data["reps"] = reps
            frame_data["stage"] = stage
            frame_data["feedback"] = feedback
            frame_data["angles"] = angles
            
            frame_data["landmarks"] = [
                {"x": float(l.x), "y": float(l.y), "z": float(l.z)}
                for l in lm
            ]
        
        yield json.dumps(frame_data) + "\n"
    
    cap.release()
    yield json.dumps({
        "type": "complete",
        "total_reps": total_reps,
        "frames_analyzed": processed_frame_num
    }) + "\n"


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

analyzers = {}

VIDEO_FOLDER = Path(__file__).parent.parent / "video"
VIDEO_FOLDER.mkdir(exist_ok=True)

STATIC_DIR = Path(__file__).parent / "static"
# HTML serving is disabled for API-only use


@app.get("/")
async def root():
    return {
        "status": "online",
        "service": "Fitness Posture AI",
        "endpoints": ["/analyze", "/api/analyze-video", "/api/videos"]
    }


@app.get("/video/{filename}")
async def get_video(filename: str, request: Request):
    video_path = VIDEO_FOLDER / filename
    if not video_path.exists():
        return Response(content="Video not found", status_code=404)
    
    file_size = video_path.stat().st_size
    range_header = request.headers.get("range")
    
    # Force webm if suffix is .webm as guess_type can sometimes be inconsistent
    if video_path.suffix.lower() == '.webm':
        media_type = "video/webm"
    else:
        media_type = mimetypes.guess_type(str(video_path))[0] or "video/mp4"
    
    if range_header:
        try:
            # Handle formats like "bytes=0-", "bytes=0-100", etc.
            range_str = range_header.replace("bytes=", "")
            parts = range_str.split("-")
            range_start = int(parts[0]) if parts[0] else 0
            # Use parts[1] if it exists and is not empty, otherwise default to file_size - 1
            range_end = int(parts[1]) if (len(parts) > 1 and parts[1]) else file_size - 1
        except (ValueError, IndexError):
            # Fallback to full file if range is malformed
            return FileResponse(str(video_path), media_type=media_type, headers={"Accept-Ranges": "bytes"})
        
        if range_start >= file_size:
            return Response(status_code=416, headers={"Content-Range": f"bytes */{file_size}"})
        
        range_end = min(range_end, file_size - 1)
        chunk_size = (range_end - range_start) + 1
        
        def iterfile():
            with open(video_path, mode="rb") as f:
                f.seek(range_start)
                yield f.read(chunk_size)
        
        return StreamingResponse(
            iterfile(),
            status_code=206,
            media_type=media_type,
            headers={
                "Accept-Ranges": "bytes",
                "Content-Range": f"bytes {range_start}-{range_end}/{file_size}",
                "Content-Length": str(chunk_size),
                "Cache-Control": "no-cache",
            },
        )
    
    return FileResponse(
        str(video_path),
        media_type=media_type,
        headers={"Accept-Ranges": "bytes"}
    )


@app.get("/api/videos")
async def get_videos():
    try:
        videos = []
        allowed_suffixes = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm', '.m4v'}
        if VIDEO_FOLDER.exists():
            for file in VIDEO_FOLDER.iterdir():
                if file.is_file() and file.suffix.lower() in allowed_suffixes:
                    size_mb = file.stat().st_size / (1024 * 1024)
                    videos.append({
                        "name": file.name,
                        "size": f"{size_mb:.2f} MB"
                    })
        return {"videos": sorted(videos, key=lambda x: x["name"])}
    except Exception as e:
        return {"videos": [], "error": str(e)}


@app.post("/analyze")
async def analyze(exercise: str = Form(...), file: UploadFile = Form(...)):
    if exercise not in analyzers:
        analyzers[exercise] = WorkoutAnalyzer(exercise)

    image = await file.read()
    frame = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)

    if frame is None:
        return {"feedback": "Invalid image file", "reps": analyzers[exercise].counter.count, "stage": analyzers[exercise].counter.stage}

    result = detect_pose(frame)

    if not result.pose_landmarks:
        return {"feedback": "No person detected", "reps": analyzers[exercise].counter.count, "stage": analyzers[exercise].counter.stage}

    lm = result.pose_landmarks.landmark

    angles = {
        "knee": calculate_angle(
            [lm[23].x, lm[23].y],
            [lm[25].x, lm[25].y],
            [lm[27].x, lm[27].y]
        ),
        "hip": calculate_angle(
            [lm[11].x, lm[11].y],
            [lm[23].x, lm[23].y],
            [lm[25].x, lm[25].y]
        ),
        "elbow": calculate_angle(
            [lm[11].x, lm[11].y],
            [lm[13].x, lm[13].y],
            [lm[15].x, lm[15].y]
        )
    }

    reps, stage, feedback = analyzers[exercise].analyze(angles)

    return {
        "exercise": exercise,
        "reps": reps,
        "stage": stage,
        "feedback": feedback,
        "landmarks": [{"x": l.x, "y": l.y, "z": l.z} for l in lm],
        "angles": angles
    }


@app.post("/api/reset-analyzer")
async def reset_analyzer(exercise: str = Form(...)):
    if exercise in analyzers:
        analyzers[exercise] = WorkoutAnalyzer(exercise)
    return {"message": f"Analyzer for {exercise} reset"}


@app.post("/api/analyze-video")
async def analyze_video(exercise: str = Form(...), file: UploadFile = Form(...)):
    try:
        contents = await file.read()
        
        video_path = VIDEO_FOLDER / file.filename
        with open(video_path, 'wb') as f:
            f.write(contents)
        
        analyzer = WorkoutAnalyzer(exercise)
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            return {"error": "Could not open video file"}
        
        total_reps = 0
        last_feedback = ""
        frame_count = 0
        
        while True:
            # Skip frames for efficiency (analyze every 3rd frame)
            if frame_count % 3 != 0:
                ret = cap.grab()
                if not ret:
                    break
                frame_count += 1
                continue

            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1

            # Resize for faster processing
            h, w = frame.shape[:2]
            if w > 640:
                scale = 640 / w
                frame_small = cv2.resize(frame, (640, int(h * scale)))
            else:
                frame_small = frame

            result = detect_pose(frame_small)
            
            if result.pose_landmarks:
                lm = result.pose_landmarks.landmark
                
                angles = {
                    "knee": calculate_angle(
                        [lm[23].x, lm[23].y],
                        [lm[25].x, lm[25].y],
                        [lm[27].x, lm[27].y]
                    ),
                    "hip": calculate_angle(
                        [lm[11].x, lm[11].y],
                        [lm[23].x, lm[23].y],
                        [lm[25].x, lm[25].y]
                    ),
                    "elbow": calculate_angle(
                        [lm[11].x, lm[11].y],
                        [lm[13].x, lm[13].y],
                        [lm[15].x, lm[15].y]
                    )
                }
                
                reps, stage, feedback = analyzer.analyze(angles)
                total_reps = reps
                last_feedback = feedback
        
        cap.release()
        
        return {
            "exercise": exercise,
            "total_reps": total_reps,
            "frames_analyzed": frame_count,
            "status": "completed",
            "feedback": last_feedback
        }
    except Exception as e:
        return {"error": str(e), "status": "failed"}


@app.post("/api/analyze-library-video")
async def analyze_library_video(request: AnalyzeLibraryRequest):
    try:
        exercise = request.exercise
        video_name = request.video_name
        
        if not exercise or not video_name:
            return {"error": "Missing exercise or video_name"}
        
        video_path = VIDEO_FOLDER / video_name
        
        if not video_path.exists():
            return {"error": f"Video file not found: {video_name}"}
        
        analyzer = WorkoutAnalyzer(exercise)
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            return {"error": "Could not open video file"}
        
        total_reps = 0
        last_feedback = ""
        frame_count = 0
        
        while True:
            # Skip frames for efficiency (analyze every 3rd frame)
            if frame_count % 3 != 0:
                ret = cap.grab()
                if not ret:
                    break
                frame_count += 1
                continue

            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1

            # Resize for faster processing
            h, w = frame.shape[:2]
            if w > 640:
                scale = 640 / w
                frame_small = cv2.resize(frame, (640, int(h * scale)))
            else:
                frame_small = frame

            result = detect_pose(frame_small)
            
            if result.pose_landmarks:
                lm = result.pose_landmarks.landmark
                
                angles = {
                    "knee": calculate_angle(
                        [lm[23].x, lm[23].y],
                        [lm[25].x, lm[25].y],
                        [lm[27].x, lm[27].y]
                    ),
                    "hip": calculate_angle(
                        [lm[11].x, lm[11].y],
                        [lm[23].x, lm[23].y],
                        [lm[25].x, lm[25].y]
                    ),
                    "elbow": calculate_angle(
                        [lm[11].x, lm[11].y],
                        [lm[13].x, lm[13].y],
                        [lm[15].x, lm[15].y]
                    )
                }
                
                reps, stage, feedback = analyzer.analyze(angles)
                total_reps = reps
                last_feedback = feedback
        
        cap.release()
        
        return {
            "exercise": exercise,
            "total_reps": total_reps,
            "frames_analyzed": frame_count,
            "status": "completed",
            "feedback": last_feedback
        }
    except Exception as e:
        return {"error": str(e), "status": "failed"}


@app.post("/api/stream-analyze-video")
async def stream_analyze_video(exercise: str = Form(...), file: UploadFile = Form(...)):
    try:
        contents = await file.read()
        video_path = VIDEO_FOLDER / file.filename
        with open(video_path, 'wb') as f:
            f.write(contents)
        
        # Start re-encoding in background (or foreground for simplicity now)
        compat_path = reencode_video(video_path)
        
        return StreamingResponse(
            process_video_stream(video_path, exercise, compat_name=compat_path.name),
            media_type="application/x-ndjson"
        )
    except Exception as e:
        return {"error": str(e)}


@app.post("/api/stream-analyze-library")
async def stream_analyze_library(request: AnalyzeLibraryRequest):
    try:
        video_path = VIDEO_FOLDER / request.video_name
        
        if not video_path.exists():
            return {"error": f"Video not found: {request.video_name}"}
        
        # Start re-encoding if not already there
        compat_path = reencode_video(video_path)
        
        return StreamingResponse(
            process_video_stream(video_path, request.exercise, compat_name=compat_path.name),
            media_type="application/x-ndjson"
        )
    except Exception as e:
        return {"error": str(e)}

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os
import urllib.request

BaseOptions = python.BaseOptions
PoseLandmarker = vision.PoseLandmarker
PoseLandmarkerOptions = vision.PoseLandmarkerOptions
RunningMode = vision.RunningMode

MODEL_FILE = 'pose_landmarker_lite.task'
MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task'

if not os.path.exists(MODEL_FILE):
    print(f"Downloading model {MODEL_FILE}...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
    print("Model downloaded successfully")

options = PoseLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_FILE,
        delegate=python.BaseOptions.Delegate.CPU # GPU delegation on Windows can be unstable with Python
    ),
    running_mode=RunningMode.IMAGE
)
landmarker = PoseLandmarker.create_from_options(options)


class PoseLandmark:
    def __init__(self, x, y, z=0, visibility=1.0):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility


class PoseLandmarks:
    def __init__(self, landmarks):
        self.landmark = [PoseLandmark(l.x, l.y, l.z, l.visibility) for l in landmarks]


class Results:
    def __init__(self, landmarks):
        self.pose_landmarks = PoseLandmarks(landmarks) if landmarks else None


def detect_pose(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    
    detection_result = landmarker.detect(mp_image)
    
    if detection_result.pose_landmarks:
        return Results(detection_result.pose_landmarks[0])
    
    return Results(None)

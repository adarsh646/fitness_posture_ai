import cv2
import mediapipe as mp
from core.pose_detector import detect_pose
from core.angle_calculator import calculate_angle
from core.workout_analyzer import WorkoutAnalyzer

# Initialize analyzer for squats
exercise_type = "squat"
analyzer = WorkoutAnalyzer(exercise_type)

# Define pose connections (standard MediaPipe pose skeleton)
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), # Upper body
    (11, 23), (12, 24), (23, 24),                     # Torso
    (23, 25), (25, 27), (24, 26), (26, 28)           # Legs
]

cap = cv2.VideoCapture(0)

frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    # Process every 2nd frame for real-time performance on CPU
    if frame_count % 2 != 0:
        cv2.imshow("Fitness Posture AI - Webcam", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
        continue

    # Resize for faster processing
    h_orig, w_orig = frame.shape[:2]
    w_proc = 640
    scale = w_proc / w_orig
    h_proc = int(h_orig * scale)
    frame_small = cv2.resize(frame, (w_proc, h_proc))

    result = detect_pose(frame_small)

    if result.pose_landmarks:
        lm = result.pose_landmarks.landmark

        # Draw connections (Green lines)
        for connection in POSE_CONNECTIONS:
            start_idx, end_idx = connection
            if start_idx < len(lm) and end_idx < len(lm):
                start_pt = (int(lm[start_idx].x * w_orig), int(lm[start_idx].y * h_orig))
                end_pt = (int(lm[end_idx].x * w_orig), int(lm[end_idx].y * h_orig))
                cv2.line(frame, start_pt, end_pt, (0, 255, 0), 2)

        # Draw landmarks (Red dots)
        for i, landmark in enumerate(lm):
            # Only draw main body landmarks (11-28) to keep it clean
            if 11 <= i <= 28:
                pt = (int(landmark.x * w_orig), int(landmark.y * h_orig))
                cv2.circle(frame, pt, 5, (0, 0, 255), -1)

        # Calculate angles for analysis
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

        # Get feedback from analyzer
        reps, stage, feedback = analyzer.analyze(angles)

        # Display Stats
        cv2.putText(frame, f"Exercise: {exercise_type.replace('_', ' ').title()}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Reps: {reps}", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Stage: {stage}", (10, 90), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        # Display Feedback at the bottom
        color = (0, 255, 0) if "Good" in feedback else (0, 0, 255)
        cv2.putText(frame, f"Feedback: {feedback}", (10, h_orig - 20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Fitness Posture AI - Webcam", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

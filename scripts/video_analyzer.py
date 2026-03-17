import cv2
import sys
import os
from pathlib import Path

from core.pose_detector import detect_pose
from core.angle_calculator import calculate_angle
from core.workout_analyzer import WorkoutAnalyzer


def process_video(video_path, exercise, output_path=None):
    if not os.path.exists(video_path):
        print(f"Error: Video file '{video_path}' not found")
        return
    
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file '{video_path}'")
        return
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Processing video: {video_path}")
    print(f"Resolution: {width}x{height}, FPS: {fps}, Total frames: {total_frames}")
    print(f"Exercise: {exercise}")
    print("-" * 60)
    
    output_video = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        output_video = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    analyzer = WorkoutAnalyzer(exercise)
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        result = detect_pose(frame)
        
        feedback_text = "No person detected"
        reps = 0
        stage = "N/A"
        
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
            
            reps, stage, feedback_text = analyzer.analyze(angles)
        
        y_offset = 30
        cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        y_offset += 30
        
        cv2.putText(frame, f"Exercise: {exercise}", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        y_offset += 30
        
        cv2.putText(frame, f"Reps: {reps}", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        y_offset += 30
        
        cv2.putText(frame, f"Stage: {stage}", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        y_offset += 30
        
        text_color = (0, 255, 0) if "good" in feedback_text.lower() or "correct" in feedback_text.lower() else (0, 165, 255)
        cv2.putText(frame, f"Feedback: {feedback_text}", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
        
        cv2.imshow("Workout Analysis", frame)
        
        if output_video:
            output_video.write(frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            print("\nVideo processing stopped by user")
            break
    
    cap.release()
    if output_video:
        output_video.release()
    cv2.destroyAllWindows()
    
    print(f"\nProcessing complete. Total frames analyzed: {frame_count}")
    if output_path and output_video:
        print(f"Output video saved to: {output_path}")


def main():
    if len(sys.argv) < 3:
        print("Usage: python video_analyzer.py <video_path> <exercise> [output_video_path]")
        print("\nSupported exercises:")
        print("  - squat")
        print("  - bicep_curl")
        print("  - bench_press")
        print("\nExample:")
        print("  python video_analyzer.py ./videos/squat.mp4 squat ./output.mp4")
        print("  python video_analyzer.py C:\\Videos\\bicep.mov bicep_curl")
        sys.exit(1)
    
    video_path = sys.argv[1]
    exercise = sys.argv[2].lower()
    output_path = sys.argv[3] if len(sys.argv) > 3 else None
    
    supported_exercises = ["squat", "bicep_curl", "bench_press"]
    if exercise not in supported_exercises:
        print(f"Error: Unsupported exercise '{exercise}'")
        print(f"Supported exercises: {', '.join(supported_exercises)}")
        sys.exit(1)
    
    process_video(video_path, exercise, output_path)


if __name__ == "__main__":
    main()

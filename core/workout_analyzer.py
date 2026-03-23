from core.rep_counter import RepCounter
from exercises.config import EXERCISES
from exercises import squat, bicep_curl, bench_press
from collections import deque


class WorkoutAnalyzer:
    def __init__(self, exercise):
        config = EXERCISES[exercise]
        self.exercise = exercise
        self.counter = RepCounter(
            config["rep"]["up"],
            config["rep"]["down"]
        )
        self.angle_history = {
            "knee": deque(maxlen=5),
            "hip": deque(maxlen=5),
            "elbow": deque(maxlen=5)
        }

    def _get_smooth_angle(self, joint, angle):
        self.angle_history[joint].append(angle)
        return sum(self.angle_history[joint]) / len(self.angle_history[joint])

    def analyze(self, angles):
        # Apply smoothing to each angle
        smooth_angles = {
            joint: self._get_smooth_angle(joint, angle)
            for joint, angle in angles.items()
        }

        if self.exercise == "squat":
            reps, stage = self.counter.update(smooth_angles["knee"])
            msg = squat.feedback(smooth_angles["knee"], smooth_angles["hip"])

        elif self.exercise == "bicep_curl":
            reps, stage = self.counter.update(smooth_angles["elbow"])
            msg = bicep_curl.feedback(smooth_angles["elbow"])

        elif self.exercise == "bench_press":
            reps, stage = self.counter.update(smooth_angles["elbow"])
            msg = bench_press.feedback(smooth_angles["elbow"])

        return reps, stage, msg

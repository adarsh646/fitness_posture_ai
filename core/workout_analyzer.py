from core.rep_counter import RepCounter
from exercises.config import EXERCISES
from exercises import squat, bicep_curl, bench_press


class WorkoutAnalyzer:
    def __init__(self, exercise):
        config = EXERCISES[exercise]
        self.exercise = exercise
        self.counter = RepCounter(
            config["rep"]["up"],
            config["rep"]["down"]
        )

    def analyze(self, angles):
        if self.exercise == "squat":
            reps, stage = self.counter.update(angles["knee"])
            msg = squat.feedback(angles["knee"], angles["hip"])

        elif self.exercise == "bicep_curl":
            reps, stage = self.counter.update(angles["elbow"])
            msg = bicep_curl.feedback(angles["elbow"])

        elif self.exercise == "bench_press":
            reps, stage = self.counter.update(angles["elbow"])
            msg = bench_press.feedback(angles["elbow"])

        return reps, stage, msg

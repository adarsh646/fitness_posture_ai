class RepCounter:
    def __init__(self, up, down):
        self.up = up
        self.down = down
        self.count = 0
        self.stage = None

    def update(self, angle):
        if angle > self.up:
            self.stage = "up"

        if angle < self.down and self.stage == "up":
            self.stage = "down"
            self.count += 1

        return self.count, self.stage

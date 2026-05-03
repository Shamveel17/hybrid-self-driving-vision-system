import time

class FPSCounter:
    def __init__(self, averaging_window=10):
        self.prev_time = time.time()
        self.fps_history = []
        self.averaging_window = averaging_window

    def update(self):
        current_time = time.time()
        time_diff = current_time - self.prev_time
        self.prev_time = current_time

        if time_diff > 0:
            fps = 1.0 / time_diff
        else:
            fps = 0.0

        self.fps_history.append(fps)

        if len(self.fps_history) > self.averaging_window:
            self.fps_history.pop(0)

        smoothed_fps = sum(self.fps_history) / len(self.fps_history)
        return round(smoothed_fps, 2)
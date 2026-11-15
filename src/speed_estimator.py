from collections import defaultdict, deque
import math


class SpeedEstimator:

    def __init__(self, pixels_per_meter=None, history_size=5):

        self.pixels_per_meter = pixels_per_meter

        self.history = defaultdict(

            lambda: deque(maxlen=history_size)

        )

    def update(self, objects, timestamp):

        speeds = {}

        if not self.pixels_per_meter or self.pixels_per_meter <= 0:
            return speeds

        for obj in objects:

            if obj["class_name"].lower() not in {

                "car",
                "motorcycle",
                "bus",
                "truck"

            }:
                continue

            track_id = obj["track_id"]

            if track_id is None:
                continue

            x, y = obj["bottom_center"]

            points = self.history[track_id]

            points.append((timestamp, x, y))

            if len(points) < 2:
                continue

            t0, x0, y0 = points[0]

            t1, x1, y1 = points[-1]

            elapsed = t1 - t0

            if elapsed <= 0:
                continue

            distance = math.hypot(

                x1 - x0,

                y1 - y0

            ) / self.pixels_per_meter

            speed = (distance / elapsed) * 3.6

            speeds[track_id] = speed

        return speeds
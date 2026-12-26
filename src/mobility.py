"""Motion cues for fixed cameras. Alerts require human review."""
from collections import defaultdict, deque
from itertools import combinations
from math import dist

import cv2
import numpy as np


class Mobility:
    def __init__(self, width, height, calibration=None):
        self.size = width, height
        self.grid = np.zeros((18, 32), dtype=int)
        self.paths = defaultdict(deque)
        self.still = {}
        self.alerts = []
        self.pending = {}
        self.speeds = []
        self.matrix = None
        self.calibration = calibration
        if calibration:
            w, h = calibration["width_m"], calibration["length_m"]
            self.zone = np.float32(calibration["points"])*np.float32(self.size)
            if not cv2.isContourConvex(self.zone) or cv2.contourArea(self.zone) < 16:
                raise ValueError("Invalid road rectangle")
            self.matrix = cv2.getPerspectiveTransform(
                self.zone, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))

    def observe(self, objects, t):
        speeds, current, moving = {}, {}, set()
        for obj in objects:
            key = obj["track_id"]
            if key is None:
                continue
            p = obj["bottom_center"]
            x, y = p
            w, h = self.size
            self.grid[min(17, max(0, int(18*y/h))), min(31, max(0, int(32*x/w)))] += 1
            path = self.paths[key]
            if path and t-path[-1][0] > .75:
                path.clear()
                self.still.pop(key, None)
            path.append((t, p))
            while t-path[0][0] > 1:
                path.popleft()
            start, prev = path[0]
            dt = t-start
            if dt < .45:
                continue
            velocity = dist(p, prev)/dt
            left, top, right, bottom = obj["bbox"]
            radius = max(3, (right-left)*.08)
            if velocity < radius:
                since, anchor, sent = self.still.setdefault(key, (start, p, False))
                if dist(p, anchor) > 2*radius:
                    self.still[key] = (t, p, False)
                elif not sent and t-since >= 5:
                    self.alerts.append(dict(kind="Long stop", seconds=round(t, 2), tracks=[key]))
                    self.still[key] = (since, anchor, True)
            else:
                self.still.pop(key, None)
            current[key] = (p, right-left, velocity, radius)
            if velocity > 4*radius:
                moving.add(key)
            if self.matrix is not None and all(
                    cv2.pointPolygonTest(self.zone, pt, False) >= 0 for pt in (prev, p)):
                a, b = cv2.perspectiveTransform(np.float32([[prev, p]]), self.matrix)[0]
                speed = dist(a, b)*3.6/dt
                if 0 <= speed <= 250:
                    speeds[key] = speed
                    self.speeds.append(speed)

        for pair in combinations(sorted(current), 2):
            a, b = pair
            p, u, _, _ = current[a]
            q, v, _, _ = current[b]
            if moving.intersection(pair) and dist(p, q) < .55*(u+v):
                self.pending.setdefault(pair, t)
        for pair, start in list(self.pending.items()):
            if t-start > 3 or not all(k in current for k in pair):
                del self.pending[pair]
            elif t-start >= 1 and all(current[k][2] < current[k][3] for k in pair):
                self.alerts.append(dict(kind="Possible collision", seconds=round(start, 2),
                                        tracks=list(pair)))
                del self.pending[pair]
        return speeds

    def summary(self):
        return dict(heatmap=self.grid.tolist(), alerts=self.alerts,
                    calibration=self.calibration, speed_samples=len(self.speeds),
                    median_kmh=round(float(np.median(self.speeds)), 1) if self.speeds else None)

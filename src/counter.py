from collections import Counter
from math import hypot, isfinite

from .geometry import signed_line_side


class TrafficCounter:
    """Count each track once across a finite, oriented segment."""

    def __init__(self, line, margin_px=0, max_gap_frames=None):
        self.line = tuple(line)
        x, y, u, v = self.line
        self.length = hypot(u - x, v - y)
        if not isfinite(self.length) or not self.length:
            raise ValueError("Counting line requires two distinct finite endpoints")
        if not isfinite(margin_px) or margin_px < 0:
            raise ValueError("margin_px must be finite and nonnegative")
        if max_gap_frames is not None and max_gap_frames < 1:
            raise ValueError("max_gap_frames must be positive")
        self.margin = self.length * margin_px
        self.max_gap = max_gap_frames
        self.anchors = {}
        self.last_seen = {}
        self.counted_ids = set()
        self.counts_by_class = Counter()
        self.directions = {"A_to_B": 0, "B_to_A": 0}
        self.total = 0
        self.events = []

    def _inside_segment(self, start, end, before, after):
        # Linear interpolation at the zero of the signed distance.
        t = before / (before - after)
        x, y, u, v = self.line
        dx = start[0] + t * (end[0] - start[0]) - x
        dy = start[1] + t * (end[1] - start[1]) - y
        projection = dx * (u - x) + dy * (v - y)
        return 0 <= projection <= (u - x)**2 + (v - y)**2

    def update(self, objects, frame_number, timestamp):
        new_events = []
        for obj in objects:
            name = obj["class_name"].lower()
            track = obj["track_id"]
            if name not in {"car", "motorcycle", "bus", "truck"}:
                continue
            if track is None or track in self.counted_ids:
                continue
            point = obj["bottom_center"]
            side = signed_line_side(point, self.line)
            last = self.last_seen.get(track)
            if self.max_gap and last is not None and frame_number - last > self.max_gap:
                self.anchors.pop(track, None)
            self.last_seen[track] = frame_number
            if abs(side) <= self.margin:
                continue
            previous = self.anchors.get(track)
            self.anchors[track] = (point, side)
            if previous is None:
                continue
            start, before = previous
            if before * side >= 0 or not self._inside_segment(start, point, before, side):
                continue
            direction = "A_to_B" if before < 0 else "B_to_A"
            event = dict(frame=frame_number, timestamp_seconds=round(timestamp, 3),
                         track_id=track, class_name=name, direction=direction)
            self.events.append(event)
            new_events.append(event)
            self.counted_ids.add(track)
            self.directions[direction] += 1
            self.counts_by_class[name] += 1
            self.total += 1
        return new_events

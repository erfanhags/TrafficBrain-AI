import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import yaml

from src.counter import TrafficCounter
from src.evaluate import evaluate, read_events
from src.video_processor import VideoProcessor


class CrossingTests(unittest.TestCase):
    def replay(self, points, **kw):
        counter = TrafficCounter((0, 10, 100, 10), **kw)
        for i, point in enumerate(points):
            counter.update([dict(track_id=1, class_name="Car", bottom_center=point)]
                           if point else [], i+1, i/25)
        return counter

    def test_extension(self):
        self.assertEqual(self.replay([(120, 0), (120, 20)]).total, 0)
        self.assertEqual(self.replay([(80, 0), (120, 20)]).total, 1)

    def test_jitter(self):
        points = [(40, 4), (40, 11), (40, 9)]
        self.assertEqual(self.replay(points, margin_px=2).total, 0)
        result = self.replay(points+[(40, 15)], margin_px=2)
        self.assertEqual(result.directions["A_to_B"], 1)

    def test_missing_track(self):
        self.assertEqual(self.replay([(5, 0), None, (5, 20)], max_gap_frames=1).total, 0)

    def test_invalid_line(self):
        with self.assertRaises(ValueError):
            TrafficCounter((1, 1, 1, 1))

    def test_matching(self):
        key = ("car", "A_to_B")
        report = evaluate({key: [30, 10]}, {key: [15, 15, 36]}, 5)["overall"]
        self.assertEqual((report["tp"], report["fp"], report["fn"]), (1, 2, 1))
        self.assertEqual(report["f1"], .4)

    def test_wrong_direction_and_empty(self):
        report = evaluate({("bus", "A_to_B"): [1]}, {("bus", "B_to_A"): [1]}, 0)
        self.assertEqual(report["overall"]["f1"], 0)
        self.assertIsNone(evaluate({}, {}, 0)["overall"]["f1"])

    def test_video_stride_and_export(self):
        # Exercise real decoding and reporting with deterministic detector outputs.
        with tempfile.TemporaryDirectory() as tmp, patch("src.video_processor.VehicleDetector"):
            root = Path(tmp)
            path = root / "clip.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (640, 480))
            self.assertTrue(writer.isOpened())
            for _ in range(5):
                writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
            writer.release()
            processor = VideoProcessor(yaml.safe_load(Path("config.yaml").read_text(encoding="utf8")))
            frames = [[dict(track_id=7, class_name="car", confidence=.9, center=(100, y-10),
                            bbox=(90, y-20, 110, y), bottom_center=(100, y))]
                      for y in (220, 240, 260)]
            with patch.object(processor.parser, "parse", side_effect=frames):
                summary = processor.run(path, root/"out.mp4", root/"events.csv",
                                        root/"summary.json", save_video=False, frame_stride=2)
            self.assertEqual(summary["frames_analyzed"], 3)
            self.assertEqual(summary["frames_processed"], 5)
            self.assertEqual(summary["counts_by_direction"]["A_to_B"], 1)
            self.assertEqual(read_events(root/"events.csv")[("car", "A_to_B")], [5])

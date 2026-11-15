import unittest

from src.counter import TrafficCounter


class TrafficCounterTests(unittest.TestCase):
    def count_path(self, positions):
        counter = TrafficCounter((0, 10, 100, 10))
        for frame, y in enumerate(positions):
            counter.update([{
                "track_id": 1, "class_name": "car", "bottom_center": (50, y)
            }], frame, frame / 25)
        return counter

    def test_crossing_through_line_is_counted(self):
        for positions in ([5, 10, 15], [15, 10, 10, 5]):
            with self.subTest(positions=positions):
                counter = self.count_path(positions)
                self.assertEqual(counter.total, 1)
                self.assertEqual(counter.counts_by_class["car"], 1)
                self.assertEqual(len(counter.events), 1)

    def test_touching_line_and_returning_is_not_crossing(self):
        self.assertEqual(self.count_path([5, 10, 10, 5]).total, 0)

    def test_track_starting_on_line_needs_two_known_sides(self):
        self.assertEqual(self.count_path([10, 15]).total, 0)

    def test_each_track_is_counted_once(self):
        self.assertEqual(self.count_path([5, 15, 5, 15]).total, 1)

    def test_untracked_and_nonvehicle_objects_are_ignored(self):
        counter = TrafficCounter((0, 10, 100, 10))
        for frame, y in enumerate([5, 15]):
            counter.update([
                {"track_id": None, "class_name": "car", "bottom_center": (50, y)},
                {"track_id": 2, "class_name": "person", "bottom_center": (50, y)},
            ], frame, frame / 25)
        self.assertEqual(counter.total, 0)


if __name__ == "__main__":
    unittest.main()

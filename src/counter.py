from collections import defaultdict

from .geometry import signed_line_side


class TrafficCounter:

    def __init__(self, line):

        self.line = tuple(line)

        self.previous_side = {}

        self.counted_ids = set()

        self.counts_by_class = defaultdict(int)

        self.total = 0

        self.events = []

    def update(self, objects, frame_number, timestamp):

        new_events = []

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

            if track_id in self.counted_ids:
                continue

            side = signed_line_side(

                obj["bottom_center"],

                self.line

            )

            previous = self.previous_side.get(track_id)

            if previous is not None:

                if side != 0 and previous != 0:

                    if (side > 0) != (previous > 0):

                        self.counted_ids.add(track_id)

                        self.total += 1

                        self.counts_by_class[

                            obj["class_name"]

                        ] += 1

                        event = {

                            "frame": frame_number,

                            "timestamp_seconds": round(timestamp, 3),

                            "track_id": track_id,

                            "class_name": obj["class_name"],

                            "direction": (

                                "A_to_B"

                                if previous < 0

                                else "B_to_A"

                            )

                        }

                        self.events.append(event)

                        new_events.append(event)

            # Keep the last known side while the vehicle is on the line.
            if side != 0:
                self.previous_side[track_id] = side

        return new_events
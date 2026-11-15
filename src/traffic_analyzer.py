class TrafficAnalyzer:

    def __init__(self, low_max=5, medium_max=12):

        self.low_max = low_max

        self.medium_max = medium_max

    def analyze(self, objects):

        vehicle_names = {

            "car",
            "motorcycle",
            "bus",
            "truck"

        }

        active_vehicles = [

            obj for obj in objects

            if obj["class_name"].lower() in vehicle_names

            and obj["track_id"] is not None

        ]

        unique_ids = {

            obj["track_id"]

            for obj in active_vehicles

        }

        count = len(unique_ids)

        if count <= self.low_max:

            level = "LOW"

        elif count <= self.medium_max:

            level = "MEDIUM"

        else:

            level = "HIGH"

        by_class = {}

        for obj in active_vehicles:

            name = obj["class_name"]

            by_class[name] = by_class.get(name, 0) + 1

        return {

            "active_vehicles": count,

            "congestion_level": level,

            "active_by_class": by_class

        }
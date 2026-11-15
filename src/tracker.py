class TrackParser:

    def parse(self, result):

        records = []

        boxes = result.boxes

        if boxes is None or len(boxes) == 0:
            return records

        coordinates = boxes.xyxy.cpu().tolist()

        class_ids = boxes.cls.int().cpu().tolist()

        confidences = boxes.conf.cpu().tolist()

        if boxes.id is None:
            track_ids = [None] * len(coordinates)

        else:
            track_ids = boxes.id.int().cpu().tolist()

        names = result.names

        for box, class_id, confidence, track_id in zip(

            coordinates,
            class_ids,
            confidences,
            track_ids

        ):

            x1, y1, x2, y2 = map(int, box)

            records.append({

                "track_id": track_id,

                "class_id": int(class_id),

                "class_name": names[int(class_id)],

                "confidence": float(confidence),

                "bbox": (x1, y1, x2, y2),

                "center": (

                    (x1 + x2) // 2,

                    (y1 + y2) // 2

                ),

                "bottom_center": (

                    (x1 + x2) // 2,

                    y2

                )

            })

        return records
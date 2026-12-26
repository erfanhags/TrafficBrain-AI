

class VehicleDetector:

    def __init__(self, config):
        from ultralytics import YOLO

        model_config = config["model"]

        self.model = YOLO(model_config["weights"])

        self.confidence = model_config["confidence"]
        self.iou = model_config["iou"]
        self.image_size = model_config["image_size"]

        self.device = model_config.get("device") or None

        self.tracker = model_config["tracker"]

        self.classes = model_config["track_classes"]

    def track(self, frame):

        results = self.model.track(

            source=frame,

            persist=True,

            tracker=self.tracker,

            conf=self.confidence,

            iou=self.iou,

            imgsz=self.image_size,

            classes=self.classes,

            device=self.device,

            verbose=False

        )

        return results[0]
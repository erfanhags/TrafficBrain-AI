
import cv2
import numpy as np


class PlateDetector:
    """
    Iranian license plate candidate detector.
    Uses OpenCV image processing without an additional YOLO model.
    """

    def __init__(
        self,
        min_area=500,
        max_area_ratio=0.35,
        min_aspect_ratio=1.8,
        max_aspect_ratio=6.5,
        max_candidates=10
    ):
        self.min_area = int(min_area)
        self.max_area_ratio = float(max_area_ratio)
        self.min_aspect_ratio = float(min_aspect_ratio)
        self.max_aspect_ratio = float(max_aspect_ratio)
        self.max_candidates = int(max_candidates)

    # -----------------------------------------------------
    # Image Validation
    # -----------------------------------------------------

    @staticmethod
    def validate_image(image):
        if image is None:
            raise ValueError("Input image is empty.")

        if not isinstance(image, np.ndarray):
            raise TypeError("Input must be a NumPy array.")

        if image.size == 0:
            raise ValueError("Input image has no pixels.")

        if image.ndim not in (2, 3):
            raise ValueError("Unsupported image dimensions.")

        return image

    # -----------------------------------------------------
    # Preprocessing
    # -----------------------------------------------------

    @staticmethod
    def preprocess(image):
        image = PlateDetector.validate_image(image)

        if image.ndim == 3:
            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY
            )
        else:
            gray = image.copy()

        # Improve local contrast
        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        enhanced = clahe.apply(gray)

        # Reduce image noise
        blurred = cv2.bilateralFilter(
            enhanced,
            9,
            75,
            75
        )

        return gray, enhanced, blurred

    # -----------------------------------------------------
    # Candidate Detection
    # -----------------------------------------------------

    def detect_candidates(self, vehicle_image):
        """
        Find possible license plate regions.

        Returns:
            List of dictionaries containing:
                bbox: (x1, y1, x2, y2)
                confidence: heuristic score
                crop: cropped plate candidate
                area: contour area
                aspect_ratio: width / height
        """

        vehicle_image = self.validate_image(
            vehicle_image
        )

        height, width = vehicle_image.shape[:2]

        if height < 10 or width < 10:
            return []

        gray, enhanced, blurred = self.preprocess(
            vehicle_image
        )

        # Edge detection
        edges = cv2.Canny(
            blurred,
            50,
            150
        )

        # Connect nearby edges
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (5, 3)
        )

        closed = cv2.morphologyEx(
            edges,
            cv2.MORPH_CLOSE,
            kernel
        )

        contours, _ = cv2.findContours(
            closed,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        image_area = width * height
        candidates = []

        for contour in contours:

            area = cv2.contourArea(contour)

            if area < self.min_area:
                continue

            x, y, w, h = cv2.boundingRect(
                contour
            )

            if w <= 0 or h <= 0:
                continue

            aspect_ratio = w / float(h)

            if not (
                self.min_aspect_ratio
                <= aspect_ratio
                <= self.max_aspect_ratio
            ):
                continue

            if area > image_area * self.max_area_ratio:
                continue

            # Plate should not occupy nearly the whole vehicle crop
            if w > width * 0.95:
                continue

            if h > height * 0.65:
                continue

            # Crop with a small padding
            pad_x = max(2, int(w * 0.06))
            pad_y = max(2, int(h * 0.12))

            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)

            x2 = min(
                width,
                x + w + pad_x
            )

            y2 = min(
                height,
                y + h + pad_y
            )

            crop = vehicle_image[
                y1:y2,
                x1:x2
            ].copy()

            if crop.size == 0:
                continue

            # Heuristic score based on plate-like proportions
            ratio_score = max(
                0.0,
                1.0 - abs(aspect_ratio - 4.0) / 4.0
            )

            area_score = min(
                1.0,
                area / max(image_area * 0.015, 1)
            )

            confidence = (
                ratio_score * 0.65
                + area_score * 0.35
            )

            candidates.append({
                "bbox": (
                    x1,
                    y1,
                    x2,
                    y2
                ),
                "confidence": round(
                    confidence,
                    4
                ),
                "crop": crop,
                "area": float(area),
                "aspect_ratio": round(
                    aspect_ratio,
                    3
                )
            })

        candidates.sort(
            key=lambda item: item["confidence"],
            reverse=True
        )

        return candidates[:self.max_candidates]

    # -----------------------------------------------------
    # Best Candidate
    # -----------------------------------------------------

    def detect(self, vehicle_image):
        """
        Return the best plate candidate or None.
        """

        candidates = self.detect_candidates(
            vehicle_image
        )

        if not candidates:
            return None

        return candidates[0]

    # -----------------------------------------------------
    # Full Frame Detection
    # -----------------------------------------------------

    def detect_in_frame(
        self,
        frame,
        vehicle_bbox=None,
        track_id=None
    ):
        """
        Detect a plate inside a vehicle region.

        vehicle_bbox:
            (x1, y1, x2, y2) in full-frame coordinates.

        Returns:
            Candidate dictionary with full-frame bbox,
            vehicle Track ID and cropped plate.
        """

        frame = self.validate_image(frame)

        frame_height, frame_width = frame.shape[:2]

        if vehicle_bbox is None:
            vehicle_crop = frame
            offset_x = 0
            offset_y = 0

        else:
            vx1, vy1, vx2, vy2 = map(
                int,
                vehicle_bbox
            )

            vx1 = max(0, vx1)
            vy1 = max(0, vy1)

            vx2 = min(frame_width, vx2)
            vy2 = min(frame_height, vy2)

            if vx2 <= vx1 or vy2 <= vy1:
                return None

            vehicle_crop = frame[
                vy1:vy2,
                vx1:vx2
            ].copy()

            offset_x = vx1
            offset_y = vy1

        candidates = self.detect_candidates(
            vehicle_crop
        )

        if not candidates:
            return None

        best = candidates[0].copy()

        x1, y1, x2, y2 = best["bbox"]

        best["vehicle_bbox"] = (
            offset_x,
            offset_y,
            offset_x + vehicle_crop.shape[1],
            offset_y + vehicle_crop.shape[0]
        )

        best["bbox"] = (
            x1 + offset_x,
            y1 + offset_y,
            x2 + offset_x,
            y2 + offset_y
        )

        best["track_id"] = track_id

        return best

    # -----------------------------------------------------
    # Draw Detection
    # -----------------------------------------------------

    @staticmethod
    def draw_detection(
        frame,
        detection,
        color=(0, 255, 0)
    ):
        if detection is None:
            return frame

        x1, y1, x2, y2 = detection["bbox"]

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        track_id = detection.get("track_id")

        label = "LICENSE PLATE"

        if track_id is not None:
            label += f" | ID: {track_id}"

        confidence = detection.get(
            "confidence",
            0
        )

        label += f" | {confidence:.2f}"

        cv2.putText(
            frame,
            label,
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

        return frame

    # -----------------------------------------------------
    # Detect Multiple Vehicles
    # -----------------------------------------------------

    def detect_for_vehicles(
        self,
        frame,
        vehicle_records
    ):
        """
        Process vehicle records returned by video_tools.

        Each record should contain:
            track_id
            bbox
            class_name

        Returns a list of plate detections.
        """

        results = []

        for vehicle in vehicle_records:

            bbox = vehicle.get("bbox")
            track_id = vehicle.get("track_id")

            if bbox is None:
                continue

            detection = self.detect_in_frame(
                frame=frame,
                vehicle_bbox=bbox,
                track_id=track_id
            )

            if detection is not None:
                detection["class_name"] = vehicle.get(
                    "class_name",
                    "vehicle"
                )

                results.append(detection)

        return results

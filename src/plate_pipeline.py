from __future__ import annotations

import csv
import json
import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2

try:
    from .plate_detector import PlateDetector
    from .plate_enhancer.plate_ocr import read_iranian_plate
except ImportError:
    from src.plate_detector import PlateDetector
    from src.plate_enhancer.plate_ocr import read_iranian_plate


class PlatePipeline:
    """
    Connects vehicle tracking IDs to detected Iranian license plates.

    Input:
        A frame and an Ultralytics YOLO tracking result.

    Output:
        A list of plate records linked to vehicle track IDs.

    OCR is not run on every frame. Results are collected over time and
    the most frequent valid reading is used as the stable plate text.
    """

    VEHICLE_NAMES = {
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck",
    }

    def __init__(
        self,
        output_dir="output/plates",
        ocr_interval=12,
        min_ocr_confidence=0,
        history_size=12,
    ):
        self.detector = PlateDetector()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.ocr_interval = max(1, int(ocr_interval))
        self.min_ocr_confidence = float(min_ocr_confidence)
        self.history_size = max(3, int(history_size))

        self.frame_number = 0
        self.last_ocr_frame = {}
        self.reading_history = defaultdict(list)
        self.latest_records = {}
        self.events = []

    @staticmethod
    def _normalize_plate(text):
        if not text:
            return ""

        text = str(text).strip()

        digit_map = str.maketrans(
            "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩",
            "01234567890123456789",
        )
        text = text.translate(digit_map)

        replacements = {
            "ي": "ی",
            "ك": "ک",
            "ى": "ی",
            "ئ": "ی",
            "ؤ": "و",
        }

        for old, new in replacements.items():
            text = text.replace(old, new)

        text = re.sub(r"[\s\-_:|]+", "", text)
        text = re.sub(r"[^\wآ-ی]", "", text)

        return text

    @staticmethod
    def _get_vehicle_records(result):
        records = []

        if result is None or getattr(result, "boxes", None) is None:
            return records

        boxes = result.boxes

        if boxes.id is None:
            return records

        xyxy = boxes.xyxy.cpu().tolist()
        ids = boxes.id.int().cpu().tolist()
        classes = boxes.cls.int().cpu().tolist()
        confidences = boxes.conf.cpu().tolist()

        names = getattr(result, "names", {})

        for bbox, track_id, class_id, confidence in zip(
            xyxy, ids, classes, confidences
        ):
            if class_id not in PlatePipeline.VEHICLE_NAMES:
                continue

            class_name = (
                names.get(class_id, PlatePipeline.VEHICLE_NAMES[class_id])
                if isinstance(names, dict)
                else PlatePipeline.VEHICLE_NAMES[class_id]
            )

            records.append({
                "track_id": int(track_id),
                "class_id": int(class_id),
                "class_name": str(class_name),
                "confidence": float(confidence),
                "bbox": [int(value) for value in bbox],
            })

        return records

    @staticmethod
    def _extract_best_ocr(ocr_results):
        if not ocr_results:
            return None

        if isinstance(ocr_results, dict):
            ocr_results = [ocr_results]

        valid = []

        for item in ocr_results:
            if not isinstance(item, dict):
                continue

            text = PlatePipeline._normalize_plate(item.get("text", ""))

            if len(text) < 4:
                continue

            try:
                confidence = float(item.get("confidence", 0))
            except (TypeError, ValueError):
                confidence = 0.0

            valid.append({
                "text": text,
                "confidence": confidence,
                "method": item.get("method", "unknown"),
                "raw_text": item.get("raw_text", ""),
            })

        if not valid:
            return None

        return max(valid, key=lambda item: item["confidence"])

    def _stable_reading(self, track_id):
        history = self.reading_history[track_id]

        if not history:
            return "", 0.0

        counts = Counter(item["text"] for item in history)
        best_text, occurrences = counts.most_common(1)[0]

        matching = [
            item["confidence"]
            for item in history
            if item["text"] == best_text
        ]

        average_confidence = (
            sum(matching) / len(matching) if matching else 0.0
        )

        return best_text, average_confidence

    def process(self, frame, tracking_result):
        """
        Process one video frame.

        Call this after YOLO model.track(...).
        Returns all current plate records known to this pipeline.
        """
        self.frame_number += 1

        if frame is None:
            return []

        vehicle_records = self._get_vehicle_records(tracking_result)

        for vehicle in vehicle_records:
            track_id = vehicle["track_id"]

            previous_frame = self.last_ocr_frame.get(track_id, -self.ocr_interval)

            if self.frame_number - previous_frame < self.ocr_interval:
                continue

            self.last_ocr_frame[track_id] = self.frame_number

            try:
                detection = self.detector.detect_in_frame(
                    frame,
                    vehicle_bbox=vehicle["bbox"],
                    track_id=track_id,
                )
            except Exception as error:
                print(f"[PlateDetector] Track {track_id}: {error}")
                continue

            if not detection:
                continue

            if not isinstance(detection, dict):
                continue

            plate_image = detection.get("image")
            if plate_image is None:
                plate_image = detection.get("crop")

            if plate_image is None:
                continue

            try:
                ocr_results = read_iranian_plate(plate_image)
                best = self._extract_best_ocr(ocr_results)
            except Exception as error:
                print(f"[PlateOCR] Track {track_id}: {error}")
                continue

            if best is None:
                continue

            if best["confidence"] < self.min_ocr_confidence:
                continue

            history = self.reading_history[track_id]
            history.append(best)

            if len(history) > self.history_size:
                del history[:-self.history_size]

            stable_text, stable_confidence = self._stable_reading(track_id)

            record = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "frame": self.frame_number,
                "track_id": track_id,
                "vehicle": vehicle["class_name"],
                "vehicle_confidence": round(vehicle["confidence"], 4),
                "plate_text": stable_text,
                "ocr_text": best["text"],
                "ocr_confidence": round(best["confidence"], 4),
                "stable_confidence": round(stable_confidence, 4),
                "plate_bbox": detection.get("bbox"),
            }

            old_record = self.latest_records.get(track_id)

            self.latest_records[track_id] = record

            if old_record is None or old_record.get("plate_text") != stable_text:
                self.events.append(record.copy())

            self._save_plate_crop(plate_image, track_id)

        return list(self.latest_records.values())

    def _save_plate_crop(self, image, track_id):
        if image is None:
            return

        folder = self.output_dir / "crops"
        folder.mkdir(parents=True, exist_ok=True)

        filename = folder / f"track_{track_id}_latest.jpg"
        cv2.imwrite(str(filename), image)

    def draw(self, frame, tracking_result):
        """Draw vehicle IDs and recognized plate texts on a frame."""
        if frame is None:
            return frame

        records = self.process(frame, tracking_result)

        for vehicle in self._get_vehicle_records(tracking_result):
            x1, y1, x2, y2 = vehicle["bbox"]
            track_id = vehicle["track_id"]

            record = self.latest_records.get(track_id)
            plate_text = record["plate_text"] if record else "Reading..."

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 220, 0),
                2,
            )

            label = f"ID {track_id} | {plate_text}"

            cv2.putText(
                frame,
                label,
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 220, 0),
                2,
                cv2.LINE_AA,
            )

        return frame

    def export(self):
        """Export latest records and OCR events to CSV and JSON."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

        latest = list(self.latest_records.values())

        json_path = self.output_dir / "plate_records.json"
        csv_path = self.output_dir / "plate_records.csv"
        events_path = self.output_dir / "plate_events.json"

        with json_path.open("w", encoding="utf-8") as file:
            json.dump(latest, file, ensure_ascii=False, indent=2)

        with events_path.open("w", encoding="utf-8") as file:
            json.dump(self.events, file, ensure_ascii=False, indent=2)

        fieldnames = [
            "timestamp",
            "frame",
            "track_id",
            "vehicle",
            "vehicle_confidence",
            "plate_text",
            "ocr_text",
            "ocr_confidence",
            "stable_confidence",
            "plate_bbox",
        ]

        with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()

            for record in latest:
                writer.writerow(record)

        return {
            "json": str(json_path),
            "csv": str(csv_path),
            "events": str(events_path),
        }

    def get_records(self):
        return list(self.latest_records.values())

    def get_record(self, track_id):
        return self.latest_records.get(int(track_id))

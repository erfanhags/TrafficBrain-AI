import csv
import json
from pathlib import Path

import cv2

from .counter import TrafficCounter


ROOT = Path(__file__).resolve().parents[1]

VIDEO_PATH = ROOT / "data" / "traffic.mp4"
MODEL_PATH = ROOT / "yolo11n.pt"

OUTPUT_DIR = ROOT / "output"
OUTPUT_VIDEO = OUTPUT_DIR / "traffic_line_count.mp4"
OUTPUT_CSV = OUTPUT_DIR / "traffic_events.csv"
OUTPUT_JSON = OUTPUT_DIR / "traffic_summary.json"

CONFIDENCE = 0.30
IMAGE_SIZE = 640
TRACKER = "bytetrack.yaml"
VEHICLE_CLASSES = [2, 3, 5, 7]

SHOW_WINDOW = True


def draw_dashboard(frame, counter, frame_number):
    height, width = frame.shape[:2]

    line_y = int(height * 0.60)

    # Draw the counting line.
    cv2.line(
        frame,
        (0, line_y),
        (width, line_y),
        (0, 0, 255),
        3,
    )

    cv2.putText(
        frame,
        "COUNTING LINE",
        (20, max(25, line_y - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
    )

    # Dashboard background.
    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (10, 10),
        (310, 230),
        (20, 20, 20),
        -1,
    )

    cv2.addWeighted(
        overlay,
        0.78,
        frame,
        0.22,
        0,
        frame,
    )

    cv2.putText(
        frame,
        "TRAFFICBRAIN AI",
        (25, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
    )

    cv2.putText(
        frame,
        f"TOTAL CROSSED: {counter.total}",
        (25, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (0, 255, 0),
        2,
    )

    y = 112

    for name, count in counter.counts_by_class.items():
        cv2.putText(
            frame,
            f"{name}: {count}",
            (25, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )
        y += 25

    cv2.putText(
        frame,
        f"FRAME: {frame_number}",
        (25, 205),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (200, 200, 200),
        1,
    )

    return frame


def export_reports(counter, frame_count, fps):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        fieldnames = [
            "frame",
            "timestamp_seconds",
            "track_id",
            "class_name",
            "direction",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(counter.events)

    summary = {
        "project": "TrafficBrain-AI",
        "processed_frames": frame_count,
        "fps": fps,
        "total_crossings": counter.total,
        "counts_by_direction": counter.directions,
        "counts_by_class": dict(counter.counts_by_class),
        "events": counter.events,
    }

    with OUTPUT_JSON.open("w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )


def track_vehicles():
    from ultralytics import YOLO
    if not VIDEO_PATH.exists():
        raise FileNotFoundError(
            f"Video not found: {VIDEO_PATH}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"YOLO model not found: {MODEL_PATH}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading YOLO model...")
    model = YOLO(str(MODEL_PATH))

    print("Opening video...")
    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video: {VIDEO_PATH}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Horizontal counting line at 60% of video height.
    line_y = int(height * 0.60)
    counting_line = (0, line_y, width, line_y)

    counter = TrafficCounter(counting_line)

    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(
            "Could not create output video."
        )

    frame_number = 0

    print("Traffic analysis started...")
    print(f"Input: {VIDEO_PATH}")
    print(f"Resolution: {width}x{height}")
    print(f"FPS: {fps:.2f}")
    print(f"Total frames: {total_frames}")
    print("Press Q to stop processing.")

    try:
        while True:
            success, frame = cap.read()

            if not success:
                break

            results = model.track(
                source=frame,
                persist=True,
                tracker=TRACKER,
                classes=VEHICLE_CLASSES,
                conf=CONFIDENCE,
                imgsz=IMAGE_SIZE,
                verbose=False,
            )

            result = results[0]

            objects = []

            boxes = result.boxes

            if boxes is not None and boxes.id is not None:
                coordinates = boxes.xyxy.cpu().tolist()
                track_ids = boxes.id.int().cpu().tolist()
                class_ids = boxes.cls.int().cpu().tolist()

                names = result.names

                for bbox, track_id, class_id in zip(
                    coordinates,
                    track_ids,
                    class_ids,
                ):
                    x1, y1, x2, y2 = bbox

                    class_name = names.get(
                        int(class_id),
                        str(class_id),
                    )

                    objects.append({
                        "track_id": int(track_id),
                        "class_name": str(class_name),
                        "bottom_center": (
                            (x1 + x2) / 2,
                            y2,
                        ),
                    })

            # Update the counter using its actual interface.
            timestamp = frame_number / fps

            new_events = counter.update(
                objects,
                frame_number + 1,
                timestamp,
            )

            for event in new_events:
                print(
                    f"CROSSING | ID: {event['track_id']} | "
                    f"Vehicle: {event['class_name']} | "
                    f"Direction: {event['direction']}"
                )

            # Draw YOLO boxes and tracking IDs.
            annotated = result.plot()

            # Draw counting line and dashboard.
            annotated = draw_dashboard(
                annotated,
                counter,
                frame_number,
            )

            writer.write(annotated)

            frame_number += 1

            if frame_number % 30 == 0:
                print(
                    f"Processed {frame_number}/{total_frames} "
                    f"| Crossings: {counter.total}"
                )

            if SHOW_WINDOW:
                cv2.imshow(
                    "TrafficBrain AI - Traffic Analysis",
                    annotated,
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Processing stopped by user.")
                    break

    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

        export_reports(
            counter,
            frame_number,
            fps,
        )

    print("\n========== TRAFFIC REPORT ==========")
    print(f"Processed frames: {frame_number}")
    print(f"Total crossings: {counter.total}")

    print("\nVehicle counts:")

    for name, count in counter.counts_by_class.items():
        print(f"{name}: {count}")

    print("\nOutput files:")
    print(OUTPUT_VIDEO)
    print(OUTPUT_CSV)
    print(OUTPUT_JSON)


if __name__ == "__main__":
    track_vehicles()

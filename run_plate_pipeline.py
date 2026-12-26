from pathlib import Path

import cv2

from src.plate_pipeline import PlatePipeline


def load_model(path):
    from ultralytics import YOLO
    return YOLO(path)


ROOT = Path(__file__).resolve().parent

VIDEO_PATH = ROOT / "traffic_input.mp4"
MODEL_PATH = ROOT / "yolo11n.pt"
OUTPUT_DIR = ROOT / "output"

CONFIDENCE = 0.30
IMAGE_SIZE = 640
TRACKER = "bytetrack.yaml"
VEHICLE_CLASSES = [2, 3, 5, 7]


def main():
    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Input video not found: {VIDEO_PATH}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"YOLO model not found: {MODEL_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading YOLO model...")
    model = load_model(str(MODEL_PATH))

    print("Initializing plate pipeline...")
    pipeline = PlatePipeline(
        output_dir=OUTPUT_DIR / "plates",
        ocr_interval=12,
        history_size=12,
    )

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_video = OUTPUT_DIR / "traffic_with_plates.mp4"

    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create output video.")

    frame_number = 0

    print("Processing started...")
    print("Press Q in the preview window to stop.")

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

            # Read raw pixels before drawing labels; draw() processes once.
            annotated = pipeline.draw(frame.copy(), result)

            writer.write(annotated)

            frame_number += 1

            if frame_number % 30 == 0:
                print(
                    f"Frames: {frame_number} | "
                    f"Vehicles with plate records: {len(pipeline.get_records())}"
                )

            cv2.imshow("TrafficBrain AI - Plate Recognition", annotated)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Stopped by user.")
                break

    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

        report_paths = pipeline.export()

        print("\n========== PLATE RECOGNITION REPORT ==========")
        print(f"Processed frames: {frame_number}")
        print(f"Recognized vehicle records: {len(pipeline.get_records())}")
        print(f"Output video: {output_video}")

        for name, path in report_paths.items():
            print(f"{name.upper()}: {path}")

        print("===============================================")


if __name__ == "__main__":
    main()


from pathlib import Path

import cv2


# ---------------------------------------------------------
# Video Metadata
# ---------------------------------------------------------

def video_metadata(video_path):
    video_path = Path(video_path)

    if not video_path.exists():
        raise FileNotFoundError(
            f"Video file not found: {video_path}"
        )

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open video: {video_path}"
        )

    try:
        frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        fps = float(
            cap.get(cv2.CAP_PROP_FPS)
        )

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        if fps <= 0:
            fps = 25.0

        duration = (
            frames / fps
            if fps > 0 else 0
        )

        return {
            "frames": frames,
            "fps": fps,
            "width": width,
            "height": height,
            "duration": duration,
        }

    finally:
        cap.release()


# ---------------------------------------------------------
# Vehicle Detection At Selected Frame
# ---------------------------------------------------------

def detect_vehicles_at_frame(
    video_path,
    frame_index,
    model,
    config
):
    """
    Replay frames through persistent ByteTrack
    to preserve tracking order and IDs.
    """

    video_path = Path(video_path)

    if not video_path.exists():
        raise FileNotFoundError(
            f"Video file not found: {video_path}"
        )

    frame_index = int(frame_index)

    if frame_index < 0:
        raise ValueError(
            "Frame index cannot be negative."
        )

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open video: {video_path}"
        )

    model_cfg = config.get("model", {})

    confidence = float(
        model_cfg.get("confidence", 0.30)
    )

    iou = float(
        model_cfg.get("iou", 0.50)
    )

    imgsz = int(
        model_cfg.get("image_size", 640)
    )

    tracker = model_cfg.get(
        "tracker",
        "bytetrack.yaml"
    )

    classes = model_cfg.get(
        "track_classes",
        [2, 3, 5, 7]
    )

    device = model_cfg.get("device") or None

    result_frame = None
    records = []

    index = -1

    try:
        while index < frame_index:

            ok, frame = cap.read()

            if not ok:
                break

            index += 1

            predictions = model.track(
                source=frame,
                persist=True,
                tracker=tracker,
                conf=confidence,
                iou=iou,
                imgsz=imgsz,
                classes=classes,
                device=device,
                verbose=False,
            )

            if not predictions:
                continue

            result = predictions[0]

            if index != frame_index:
                continue

            result_frame = frame.copy()

            boxes = result.boxes

            if boxes is None or len(boxes) == 0:
                break

            xyxy = (
                boxes.xyxy
                .cpu()
                .numpy()
                .astype(int)
            )

            class_ids = (
                boxes.cls
                .int()
                .cpu()
                .tolist()
            )

            confidences = (
                boxes.conf
                .cpu()
                .tolist()
            )

            if boxes.id is not None:
                track_ids = (
                    boxes.id
                    .int()
                    .cpu()
                    .tolist()
                )
            else:
                track_ids = [
                    None
                ] * len(xyxy)

            for box, cls_id, conf, track_id in zip(
                xyxy,
                class_ids,
                confidences,
                track_ids
            ):

                x1, y1, x2, y2 = map(
                    int,
                    box
                )

                name = result.names.get(
                    int(cls_id),
                    str(cls_id)
                )

                records.append({
                    "track_id": (
                        int(track_id)
                        if track_id is not None
                        else None
                    ),
                    "class_name": name,
                    "confidence": float(conf),
                    "bbox": (
                        x1,
                        y1,
                        x2,
                        y2
                    ),
                })

            break

    finally:
        cap.release()

    if result_frame is None:
        raise ValueError(
            f"Could not read frame {frame_index} from video."
        )

    return result_frame, records


# ---------------------------------------------------------
# Vehicle Crop
# ---------------------------------------------------------

def crop_with_padding(
    frame,
    bbox,
    padding_ratio=0.04
):
    if frame is None:
        raise ValueError(
            "Input frame is empty."
        )

    if frame.size == 0:
        raise ValueError(
            "Input frame has no pixels."
        )

    if padding_ratio < 0:
        raise ValueError(
            "Padding ratio cannot be negative."
        )

    height, width = frame.shape[:2]

    x1, y1, x2, y2 = map(
        int,
        bbox
    )

    pad_x = int(
        max(0, x2 - x1) * padding_ratio
    )

    pad_y = int(
        max(0, y2 - y1) * padding_ratio
    )

    x1 = max(
        0,
        x1 - pad_x
    )

    y1 = max(
        0,
        y1 - pad_y
    )

    x2 = min(
        width,
        x2 + pad_x
    )

    y2 = min(
        height,
        y2 + pad_y
    )

    if x2 <= x1 or y2 <= y1:
        raise ValueError(
            "Selected vehicle bounding box is invalid."
        )

    return frame[
        y1:y2,
        x1:x2
    ].copy()

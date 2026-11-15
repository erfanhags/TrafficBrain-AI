from pathlib import Path
import tempfile
import json
import csv

import cv2
import pandas as pd
import streamlit as st
from ultralytics import YOLO

from src.plate_pipeline import PlatePipeline


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO = ROOT / "traffic_input.mp4"
DEFAULT_MODEL = ROOT / "yolo11n.pt"
OUTPUT_DIR = ROOT / "output"
PLATE_OUTPUT_DIR = OUTPUT_DIR / "plates"


st.set_page_config(
    page_title="TrafficBrain AI - Plate Recognition",
    page_icon="🚘",
    layout="wide",
)

st.title("🚘 TrafficBrain AI | Plate Recognition")
st.caption(
    "Vehicle tracking + Iranian license plate detection + Persian OCR"
)

st.info(
    "این صفحه به‌عنوان بخش مکمل داشبورد اصلی اجرا می‌شود. "
    "فایل dashboard.py و امکانات قبلی آن تغییر نمی‌کنند."
)

with st.sidebar:
    st.header("تنظیمات پردازش")

    confidence = st.slider(
        "YOLO confidence",
        min_value=0.10,
        max_value=0.90,
        value=0.30,
        step=0.05,
    )

    image_size = st.select_slider(
        "Image size",
        options=[320, 416, 512, 640, 768, 960],
        value=640,
    )

    ocr_interval = st.slider(
        "فاصله اجرای OCR بر حسب فریم",
        min_value=1,
        max_value=60,
        value=12,
    )

    show_preview = st.checkbox(
        "نمایش پیش‌نمایش حین پردازش",
        value=False,
    )

st.subheader("۱. انتخاب ویدئو")

video_source = st.radio(
    "منبع ویدئو",
    ["ویدئوی پیش‌فرض پروژه", "آپلود ویدئو"],
    horizontal=True,
)

uploaded_video = None

if video_source == "آپلود ویدئو":
    uploaded_video = st.file_uploader(
        "فایل ویدئویی را انتخاب کن",
        type=["mp4", "avi", "mov", "mkv"],
    )

    if uploaded_video is None:
        st.warning("ابتدا یک ویدئو آپلود کن.")
        st.stop()

    video_bytes = uploaded_video.getvalue()
    video_name = uploaded_video.name

else:
    if not DEFAULT_VIDEO.exists():
        st.error(f"ویدئوی پیش‌فرض پیدا نشد: {DEFAULT_VIDEO}")
        st.stop()

    video_bytes = None
    video_name = DEFAULT_VIDEO.name

st.subheader("۲. اجرای موتور تشخیص")

if not DEFAULT_MODEL.exists():
    st.error(f"مدل YOLO پیدا نشد: {DEFAULT_MODEL}")
    st.stop()

if st.button(
    "شروع پردازش و تشخیص پلاک",
    type="primary",
    use_container_width=True,
):
    temporary_video = None

    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        PLATE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        if video_bytes is not None:
            suffix = Path(video_name).suffix or ".mp4"

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix,
            ) as temp_file:
                temp_file.write(video_bytes)
                video_path = Path(temp_file.name)

            temporary_video = video_path

        else:
            video_path = DEFAULT_VIDEO

        output_video = OUTPUT_DIR / "traffic_with_plates.mp4"

        status = st.empty()
        progress = st.progress(0)
        preview_area = st.empty()

        status.info("در حال بارگذاری مدل YOLO...")
        model = YOLO(str(DEFAULT_MODEL))

        status.info("در حال آماده‌سازی موتور پلاک‌خوان...")
        pipeline = PlatePipeline(
            output_dir=PLATE_OUTPUT_DIR,
            ocr_interval=ocr_interval,
            history_size=12,
        )

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError("امکان باز کردن ویدئو وجود ندارد.")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        if fps <= 0:
            fps = 25.0

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer = cv2.VideoWriter(
            str(output_video),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

        if not writer.isOpened():
            cap.release()
            raise RuntimeError("ساخت فایل ویدئوی خروجی ناموفق بود.")

        frame_number = 0
        vehicle_classes = [2, 3, 5, 7]

        try:
            while True:
                success, frame = cap.read()

                if not success:
                    break

                results = model.track(
                    source=frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=vehicle_classes,
                    conf=confidence,
                    imgsz=image_size,
                    verbose=False,
                )

                result = results[0]

                # Run OCR on the original frame, before drawing overlays.
                records = pipeline.process(frame, result)

                annotated = result.plot()

                # Draw the recognized plate text beside its vehicle ID.
                if result.boxes is not None and result.boxes.id is not None:
                    ids = result.boxes.id.int().cpu().tolist()
                    boxes = result.boxes.xyxy.cpu().tolist()

                    record_map = {
                        int(item["track_id"]): item
                        for item in records
                    }

                    for track_id, box in zip(ids, boxes):
                        x1, y1, x2, y2 = [
                            int(value) for value in box
                        ]

                        record = record_map.get(int(track_id))
                        plate_text = (
                            record.get("plate_text", "")
                            if record else ""
                        )

                        label = f"ID {track_id}"

                        if plate_text:
                            label += f" | {plate_text}"

                        cv2.rectangle(
                            annotated,
                            (x1, max(0, y1 - 28)),
                            (min(width - 1, x1 + 260), y1),
                            (20, 20, 20),
                            -1,
                        )

                        cv2.putText(
                            annotated,
                            label,
                            (x1 + 5, max(18, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )

                writer.write(annotated)
                frame_number += 1

                if total_frames > 0:
                    progress.progress(
                        min(frame_number / total_frames, 1.0)
                    )

                if frame_number % 30 == 0:
                    status.info(
                        f"در حال پردازش فریم {frame_number} "
                        f"از {total_frames or '?'}"
                    )

                if show_preview and frame_number % 10 == 0:
                    preview_rgb = cv2.cvtColor(
                        annotated,
                        cv2.COLOR_BGR2RGB,
                    )
                    preview_area.image(
                        preview_rgb,
                        channels="RGB",
                        caption=f"Frame {frame_number}",
                        use_container_width=True,
                    )

        finally:
            cap.release()
            writer.release()

        report_paths = pipeline.export()

        st.session_state["plate_output_video"] = str(output_video)
        st.session_state["plate_records"] = pipeline.get_records()
        st.session_state["plate_report_paths"] = report_paths
        st.session_state["plate_frame_count"] = frame_number

        status.success("پردازش و ذخیره گزارش‌ها کامل شد.")
        progress.progress(1.0)

    except Exception as error:
        st.exception(error)

    finally:
        if temporary_video is not None:
            try:
                temporary_video.unlink(missing_ok=True)
            except OSError:
                pass


st.divider()
st.subheader("۳. نتایج تشخیص")

records = st.session_state.get("plate_records", [])

if records:
    df = pd.DataFrame(records)

    col1, col2, col3 = st.columns(3)

    col1.metric("خودروهای دارای سابقه پلاک", len(df))
    col2.metric(
        "پلاک‌های خوانده‌شده",
        int((df["plate_text"].fillna("") != "").sum()),
    )
    col3.metric(
        "تعداد فریم پردازش‌شده",
        st.session_state.get("plate_frame_count", 0),
    )

    display_columns = [
        column
        for column in [
            "track_id",
            "vehicle",
            "plate_text",
            "ocr_text",
            "ocr_confidence",
            "stable_confidence",
            "frame",
            "timestamp",
        ]
        if column in df.columns
    ]

    st.dataframe(
        df[display_columns],
        use_container_width=True,
        hide_index=True,
    )

    csv_data = df.to_csv(
        index=False,
        encoding="utf-8-sig",
    )

    st.download_button(
        "دانلود گزارش CSV",
        data=csv_data,
        file_name="plate_records.csv",
        mime="text/csv",
    )

    json_data = json.dumps(
        records,
        ensure_ascii=False,
        indent=2,
    )

    st.download_button(
        "دانلود گزارش JSON",
        data=json_data,
        file_name="plate_records.json",
        mime="application/json",
    )

else:
    st.caption(
        "هنوز گزارشی ساخته نشده است. ابتدا پردازش ویدئو را اجرا کن."
    )

output_video = st.session_state.get("plate_output_video")

if output_video and Path(output_video).exists():
    st.divider()
    st.subheader("۴. ویدئوی پردازش‌شده")

    st.video(output_video)

    with open(output_video, "rb") as video_file:
        st.download_button(
            "دانلود ویدئوی پردازش‌شده",
            data=video_file.read(),
            file_name="traffic_with_plates.mp4",
            mime="video/mp4",
        )

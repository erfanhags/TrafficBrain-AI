
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.plate_enhancer import PlateEnhancer
from src.plate_enhancer.video_tools import (
    video_metadata,
    detect_vehicles_at_frame,
    crop_with_padding,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="TrafficBrain-AI",
    page_icon="🚦",
    layout="wide",
)

st.title("🚦 TrafficBrain-AI")
st.caption("AI Traffic Monitoring and License Plate Recognition")

config = load_config(ROOT / "config.yaml")

dashboard_tab, lab_tab = st.tabs([
    "📊 Traffic Dashboard",
    "🔬 Vehicle / Plate Lab"
])

OUTPUT = ROOT / "output"


# ============================================================
# VIDEO CONVERSION
# ============================================================

def make_browser_compatible_video(source_path):

    import imageio_ffmpeg

    source_path = Path(source_path)

    if not source_path.exists():
        raise FileNotFoundError(source_path)

    output_path = source_path.with_name(
        source_path.stem + "_browser.mp4"
    )

    if (
        output_path.exists()
        and output_path.stat().st_mtime >= source_path.stat().st_mtime
        and output_path.stat().st_size > 0
    ):
        return output_path

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    command = [
        ffmpeg,
        "-y",
        "-i", str(source_path),
        "-map", "0:v:0",
        "-an",
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(output_path),
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        errors="replace",
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr[-2000:])

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError("Video conversion produced an empty file.")

    return output_path


# ============================================================
# YOLO MODEL
# ============================================================

@st.cache_resource(show_spinner="Loading YOLO model...")
def get_model(weights_path):

    from ultralytics import YOLO

    return YOLO(str(weights_path))


# ============================================================
# DASHBOARD TAB
# ============================================================

with dashboard_tab:

    summary_path = OUTPUT / "traffic_summary.json"
    csv_path = OUTPUT / "traffic_events.csv"

    st.subheader("Traffic Overview")

    summary = {}

    if summary_path.exists():

        try:
            with summary_path.open("r", encoding="utf-8") as file:
                summary = json.load(file)

        except Exception as exc:
            st.error(f"Summary error: {exc}")

    if summary:

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Vehicles Crossed",
            summary.get("total_crossings", 0)
        )

        col2.metric(
            "Frames Processed",
            summary.get("frames_processed", 0)
        )

        col3.metric(
            "Video Duration",
            f'{summary.get("duration_seconds", 0)} s'
        )

        snapshot = summary.get("last_traffic_snapshot", {})

        col4.metric(
            "Current Traffic",
            snapshot.get("congestion_level", "N/A")
        )

        st.divider()

        st.subheader("Vehicle Statistics")

        counts = summary.get("counts_by_class", {})

        if counts:

            df = pd.DataFrame([
                {
                    "Vehicle Type": key,
                    "Count": value
                }
                for key, value in counts.items()
            ])

            fig = px.bar(
                df,
                x="Vehicle Type",
                y="Count",
                title="Vehicle Crossing Count"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.info("No vehicle statistics available.")

    else:
        st.info("Run traffic analysis to generate statistics.")

    # VIDEO PLAYER

    st.divider()

    st.subheader("🎬 Processed Video")

    video_files = sorted(
        [
            path for path in OUTPUT.glob("*.mp4")
            if not path.stem.endswith("_browser")
        ],
        key=lambda path: path.stat().st_mtime,
        reverse=True
    ) if OUTPUT.exists() else []

    if video_files:

        preferred = OUTPUT / "traffic_analyzed.mp4"

        default_index = (
            video_files.index(preferred)
            if preferred in video_files
            else 0
        )

        selected_video = st.selectbox(
            "Select video",
            video_files,
            index=default_index,
            format_func=lambda path: path.name,
            key="dashboard_video"
        )

        try:

            with st.spinner("Preparing video for playback..."):

                browser_video = make_browser_compatible_video(
                    selected_video
                )

            st.video(str(browser_video))

            st.caption(
                f"Playing: {browser_video.name}"
            )

        except Exception as exc:

            st.error(f"Video conversion failed: {exc}")

            st.warning(
                "Trying the original video. "
                "Playback depends on browser codec support."
            )

            st.video(str(selected_video))

        with selected_video.open("rb") as file:

            st.download_button(
                "Download Original Video",
                data=file.read(),
                file_name=selected_video.name,
                mime="video/mp4"
            )

    else:

        st.warning("No processed MP4 video found.")

    # EVENTS TABLE

    st.divider()

    st.subheader("Vehicle Crossing Events")

    if csv_path.exists():

        try:

            events = pd.read_csv(csv_path)

            if not events.empty:

                st.dataframe(
                    events,
                    use_container_width=True
                )

                st.download_button(
                    "Download CSV Report",
                    data=events.to_csv(
                        index=False
                    ).encode("utf-8-sig"),
                    file_name="traffic_events.csv",
                    mime="text/csv"
                )

            else:
                st.info("No crossing events recorded.")

        except Exception as exc:
            st.error(f"CSV error: {exc}")

    else:
        st.info("Traffic events file not found.")


# ============================================================
# VEHICLE / PLATE LAB
# ============================================================

with lab_tab:

    st.subheader("Vehicle Selection and Plate Recognition")

    st.write(
        "Select a frame, detect vehicles and choose a Track ID."
    )

    configured_video = resolve_path(
        config.get("video", {}).get(
            "input",
            "data/traffic.mp4"
        )
    )

    uploaded_video = st.file_uploader(
        "Upload source video",
        type=["mp4", "avi", "mov", "mkv"],
        key="source_video"
    )

    source_path = configured_video

    if uploaded_video is not None:

        temp_dir = OUTPUT / "temporary"
        temp_dir.mkdir(parents=True, exist_ok=True)

        video_bytes = uploaded_video.getvalue()

        video_hash = hashlib.sha256(
            video_bytes
        ).hexdigest()[:16]

        temp_path = temp_dir / (
            f"uploaded_{video_hash}_{Path(uploaded_video.name).name}"
        )

        if (
            not temp_path.exists()
            or temp_path.stat().st_size != len(video_bytes)
        ):
            temp_path.write_bytes(video_bytes)

        source_path = temp_path

    # --------------------------------------------------------
    # FRAME SELECTION
    # --------------------------------------------------------

    st.markdown("### 1. Detect Vehicles")

    if source_path.exists():

        try:

            meta = video_metadata(source_path)

            max_frame = max(
                0,
                int(meta["frames"]) - 1
            )

            st.caption(
                f"Video: {source_path.name} | "
                f'{meta["width"]}x{meta["height"]} | '
                f'{meta["fps"]:.2f} FPS | '
                f'{meta["duration"]:.1f} sec'
            )

            frame_number = st.number_input(
                "Frame Number",
                min_value=0,
                max_value=max_frame,
                value=0,
                step=1,
                key="plate_frame_number"
            )

            weights = resolve_path(
                config.get("model", {}).get(
                    "weights",
                    "yolo11n.pt"
                )
            )

            if not weights.exists():
                weights = Path(
                    config.get("model", {}).get(
                        "weights",
                        "yolo11n.pt"
                    )
                )

            if st.button(
                "🔍 Detect Vehicles",
                type="primary"
            ):

                model = get_model(str(weights))

                with st.spinner(
                    "Detecting vehicles and tracking IDs..."
                ):

                    frame, records = detect_vehicles_at_frame(
                        source_path,
                        int(frame_number),
                        model,
                        config
                    )

                st.session_state["plate_frame"] = frame
                st.session_state["plate_records"] = records
                st.session_state["plate_frame_index"] = int(frame_number)

                for key in [
                    "vehicle_crop",
                    "vehicle_label",
                    "plate_ocr_results",
                    "plate_ocr_signature",
                    "enhanced_variants",
                    "enhancement_signature"
                ]:
                    st.session_state.pop(key, None)

            if "plate_frame" in st.session_state:

                frame = st.session_state["plate_frame"]

                records = st.session_state.get(
                    "plate_records",
                    []
                )

                annotated = frame.copy()

                for record in records:

                    x1, y1, x2, y2 = record["bbox"]

                    track_id = record["track_id"]

                    label = (
                        f'{record["class_name"]} | '
                        f'ID: {track_id}'
                    )

                    cv2.rectangle(
                        annotated,
                        (x1, y1),
                        (x2, y2),
                        (40, 220, 70),
                        2
                    )

                    cv2.putText(
                        annotated,
                        label,
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (40, 220, 70),
                        2
                    )

                st.image(
                    cv2.cvtColor(
                        annotated,
                        cv2.COLOR_BGR2RGB
                    ),
                    caption="Detected Vehicles",
                    use_container_width=True
                )

                choices = {
                    (
                        f'ID {record["track_id"]} | '
                        f'{record["class_name"]} | '
                        f'{record["confidence"]:.0%}'
                    ): index

                    for index, record in enumerate(records)

                    if record["track_id"] is not None
                }

                if choices:

                    selected_label = st.selectbox(
                        "Select Vehicle Track ID",
                        list(choices.keys()),
                        key="selected_vehicle_track"
                    )

                    selected_record = records[
                        choices[selected_label]
                    ]

                    vehicle_crop = crop_with_padding(
                        frame,
                        selected_record["bbox"]
                    )

                    st.session_state["vehicle_crop"] = vehicle_crop

                    st.session_state["vehicle_label"] = (
                        selected_label
                    )

                else:

                    st.warning(
                        "No tracked vehicles found in this frame."
                    )

        except Exception as exc:

            st.error(f"Video / YOLO Error: {exc}")

    else:

        st.warning(
            f"Source video not found: {configured_video}"
        )

    # --------------------------------------------------------
    # MANUAL IMAGE UPLOAD
    # --------------------------------------------------------

    st.divider()

    st.markdown("### 2. Manual Image Upload")

    uploaded_image = st.file_uploader(
        "Upload vehicle or plate image",
        type=["jpg", "jpeg", "png", "bmp"],
        key="manual_crop_upload"
    )

    if uploaded_image is not None:

        image_bytes = uploaded_image.getvalue()

        image_hash = hashlib.sha256(
            image_bytes
        ).hexdigest()[:16]

        if st.session_state.get("manual_image_hash") != image_hash:

            pil_image = Image.open(
                uploaded_image
            ).convert("RGB")

            manual_image = cv2.cvtColor(
                np.array(pil_image),
                cv2.COLOR_RGB2BGR
            )

            st.session_state["vehicle_crop"] = manual_image

            st.session_state["vehicle_label"] = (
                f"Uploaded - {uploaded_image.name}"
            )

            st.session_state["manual_image_hash"] = image_hash

            for key in [
                "plate_ocr_results",
                "plate_ocr_signature",
                "enhanced_variants",
                "enhancement_signature"
            ]:
                st.session_state.pop(key, None)

    # --------------------------------------------------------
    # ROI SELECTION
    # --------------------------------------------------------

    if "vehicle_crop" in st.session_state:

        vehicle_crop = st.session_state["vehicle_crop"]

        if vehicle_crop is not None and vehicle_crop.size > 0:

            st.divider()

            st.markdown("### 3. Select Plate Region")

            height, width = vehicle_crop.shape[:2]

            st.caption(
                f'Source: {st.session_state.get("vehicle_label", "Image")} '
                f"| {width}x{height} px"
            )

            st.image(
                cv2.cvtColor(
                    vehicle_crop,
                    cv2.COLOR_BGR2RGB
                ),
                caption="Selected Vehicle",
                use_container_width=True
            )

            use_roi = st.checkbox(
                "Select a smaller region around the plate",
                value=True,
                key="use_manual_plate_roi"
            )

            if use_roi:

                col1, col2 = st.columns(2)

                with col1:

                    x = st.slider(
                        "Left (X)",
                        0,
                        max(0, width - 1),
                        0,
                        key="plate_roi_x"
                    )

                    y = st.slider(
                        "Top (Y)",
                        0,
                        max(0, height - 1),
                        0,
                        key="plate_roi_y"
                    )

                with col2:

                    roi_width = st.slider(
                        "Width",
                        1,
                        max(1, width - x),
                        max(1, width - x),
                        key="plate_roi_width"
                    )

                    roi_height = st.slider(
                        "Height",
                        1,
                        max(1, height - y),
                        max(1, height - y),
                        key="plate_roi_height"
                    )

                inspection_crop = vehicle_crop[
                    y:y + roi_height,
                    x:x + roi_width
                ].copy()

                roi_signature = (
                    f"{x}_{y}_{roi_width}_{roi_height}"
                )

            else:

                inspection_crop = vehicle_crop.copy()

                roi_signature = "full"

            st.image(
                cv2.cvtColor(
                    inspection_crop,
                    cv2.COLOR_BGR2RGB
                ),
                caption="Selected Plate Region",
                use_container_width=True
            )

            source_signature = (
                f'{st.session_state.get("vehicle_label", "Image")}_'
                f'{st.session_state.get("plate_frame_index", "manual")}_'
                f'{roi_signature}_'
                f'{inspection_crop.shape}'
            )

            if (
                st.session_state.get("plate_ocr_signature")
                and st.session_state["plate_ocr_signature"] != source_signature
            ):
                st.session_state.pop("plate_ocr_results", None)
                st.session_state.pop("plate_ocr_signature", None)

            # ------------------------------------------------
            # OCR
            # ------------------------------------------------

            st.divider()

            st.markdown("### 4. Automatic License Plate Recognition")

            st.write(
                "Read the selected Iranian plate region using Persian OCR."
            )

            if st.button(
                "🔎 Read License Plate",
                type="primary",
                use_container_width=True,
                key="read_plate_button"
            ):

                try:

                    from src.plate_enhancer.plate_ocr import (
                        read_iranian_plate
                    )

                    with st.spinner(
                        "Processing image and reading plate..."
                    ):

                        results = read_iranian_plate(
                            inspection_crop
                        )

                    st.session_state["plate_ocr_results"] = results

                    st.session_state["plate_ocr_signature"] = (
                        source_signature
                    )

                except Exception as exc:

                    st.error(
                        f"License plate recognition failed: {exc}"
                    )

            if (
                "plate_ocr_results" in st.session_state
                and st.session_state.get("plate_ocr_signature") == source_signature
            ):

                results = st.session_state["plate_ocr_results"]

                if results:

                    best = results[0]

                    st.success("OCR processing completed.")

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "OCR Confidence",
                        f'{best["confidence"]:.1f}%'
                    )

                    col2.metric(
                        "Preprocessing Variants",
                        len(results)
                    )

                    st.markdown("**Detected Plate Text**")

                    st.code(best["text"])

                    st.caption(
                        f'Best method: {best["method"]}'
                    )

                    st.image(
                        best["image"],
                        caption="Best OCR Input",
                        use_container_width=True
                    )

                    with st.expander("Compare OCR attempts"):

                        for result in results:

                            st.write(
                                f'**{result["method"]}** '
                                f'— {result["confidence"]:.1f}%'
                            )

                            st.write(
                                f'Result: {result["text"]}'
                            )

                            st.write(
                                f'Raw OCR: {result["raw_text"]}'
                            )

                    st.caption(
                        "OCR confidence is not a guarantee of correctness. "
                        "Verify the recognized plate manually."
                    )

                else:

                    st.warning(
                        "No readable text found. Try a clearer or tighter crop."
                    )

            # ------------------------------------------------
            # IMAGE ENHANCEMENT
            # ------------------------------------------------

            st.divider()

            st.markdown("### 5. Image Enhancement")

            if st.button(
                "✨ Generate Enhancement Variants",
                key="enhance_plate_button"
            ):

                try:

                    enhancer = PlateEnhancer()

                    with st.spinner("Enhancing image..."):

                        variants = enhancer.process(
                            inspection_crop
                        )

                    st.session_state["enhanced_variants"] = variants

                    st.session_state["enhancement_signature"] = (
                        source_signature
                    )

                except Exception as exc:

                    st.error(
                        f"Enhancement failed: {exc}"
                    )

            if (
                "enhanced_variants" in st.session_state
                and st.session_state.get("enhancement_signature") == source_signature
            ):

                variants = st.session_state["enhanced_variants"]

                names = list(variants.keys())

                for start in range(0, len(names), 2):

                    columns = st.columns(2)

                    for column, name in zip(
                        columns,
                        names[start:start + 2]
                    ):

                        with column:

                            image = variants[name]

                            if image.ndim == 2:

                                display_image = cv2.cvtColor(
                                    image,
                                    cv2.COLOR_GRAY2RGB
                                )

                            else:

                                display_image = cv2.cvtColor(
                                    image,
                                    cv2.COLOR_BGR2RGB
                                )

                            st.image(
                                display_image,
                                caption=name,
                                use_container_width=True
                            )

                if names:

                    selected_name = st.selectbox(
                        "Select image to download",
                        names,
                        key="enhanced_output_selection"
                    )

                    selected_image = variants[selected_name]

                    ok, encoded = cv2.imencode(
                        ".png",
                        selected_image
                    )

                    if ok:

                        st.download_button(
                            "Download Enhanced Image",
                            data=encoded.tobytes(),
                            file_name=(
                                selected_name.lower().replace(" ", "_") + ".png"
                            ),
                            mime="image/png"
                        )

                    if st.button(
                        "Save All Enhancement Variants",
                        key="save_all_enhancements"
                    ):

                        try:

                            folder = f"inspection_{int(time.time())}"

                            saved = PlateEnhancer().save(
                                variants,
                                folder_name=folder
                            )

                            st.success(
                                f"Saved {len(saved)} images."
                            )

                            for label, path in saved.items():

                                st.write(
                                    f"{label}: {path.relative_to(ROOT)}"
                                )

                        except Exception as exc:

                            st.error(
                                f"Could not save images: {exc}"
                            )

        else:

            st.warning("Selected vehicle image is empty.")

    st.info(
        "Image enhancement cannot reconstruct missing plate details. "
        "OCR quality depends on image resolution, lighting, angle, "
        "and the installed Persian language data. Always verify results."
    )

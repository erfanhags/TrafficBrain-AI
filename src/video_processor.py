from time import perf_counter
import csv
import json
from pathlib import Path

import cv2

from .detector import VehicleDetector
from .tracker import TrackParser
from .mobility import Mobility
from .forecast import forecast
from .counter import TrafficCounter
from .speed_estimator import SpeedEstimator
from .traffic_analyzer import TrafficAnalyzer
from .geometry import draw_counting_line, point_in_polygon


VEHICLE_NAMES = {
    "car": "CAR",
    "motorcycle": "MOTORCYCLE",
    "bus": "BUS",
    "truck": "TRUCK",
}


class VideoProcessor:

    def __init__(self, config):

        self.config = config
        self.detector = VehicleDetector(config)
        self.parser = TrackParser()

        analytics = config.get("analytics", {})

        self.line_config = analytics.get(
            "counting_line",
            {"mode": "full_width", "y_ratio": 0.50}
        )

        self.counter = None

        self.speed_estimator = SpeedEstimator(
            analytics.get("pixels_per_meter")
            if analytics.get("speed_enabled", False)
            else None
        )

        congestion = analytics.get("congestion", {})

        self.traffic_analyzer = TrafficAnalyzer(
            congestion.get("low_max", 5),
            congestion.get("medium_max", 12)
        )

        self.lanes = analytics.get("lanes", {}) or {}

        self.window_name = "TrafficBrain-AI | Traffic Monitor"

        playback = config.get("video", {}).get("playback", {})

        self.playback_speed = float(
            playback.get("initial_speed", 1.0)
        )

        self.minimum_speed = float(
            playback.get("minimum_speed", 0.25)
        )

        self.maximum_speed = float(
            playback.get("maximum_speed", 4.0)
        )

        self.speed_step = float(
            playback.get("speed_step", 0.25)
        )

        self.paused = False
        self.quit_requested = False
        self.buttons = []

        # Zoom settings: preview only.
        self.zoom_level = 1.0
        self.minimum_zoom = 1.0
        self.maximum_zoom = 3.0
        self.zoom_step = 0.25

        # Zoom focus is stored as normalized coordinates.
        self.zoom_focus_x = 0.5
        self.zoom_focus_y = 0.5

        self.frame_width = None
        self.frame_height = None

    # --------------------------------------------------
    # COUNTING LINE
    # --------------------------------------------------

    def create_counting_line(self, width, height):

        config = self.line_config

        if isinstance(config, dict):

            ratio = float(config.get("y_ratio", 0.50))
            ratio = max(0.0, min(1.0, ratio))
            y = int(height * ratio)

            return (0, y, width - 1, y)

        return tuple(config)

    # --------------------------------------------------
    # OBJECT LABELS
    # --------------------------------------------------

    def draw_objects(self, frame, objects, speeds):

        for obj in objects:

            x1, y1, x2, y2 = obj["bbox"]

            track_id = obj["track_id"]
            class_name = obj["class_name"].lower()

            display_name = VEHICLE_NAMES.get(
                class_name,
                class_name.upper()
            )

            if track_id is None:
                label = display_name
            else:
                label = f"{display_name} | ID: {track_id}"

            if track_id is not None and track_id in speeds:
                label += f" | {speeds[track_id]:.1f} km/h"

            color = (50, 220, 50)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.75
            thickness = 2

            (text_width, text_height), baseline = cv2.getTextSize(
                label,
                font,
                font_scale,
                thickness
            )

            label_x = max(0, x1)
            label_y = max(text_height + 12, y1)

            cv2.rectangle(
                frame,
                (
                    label_x,
                    label_y - text_height - 10
                ),
                (
                    label_x + text_width + 12,
                    label_y + baseline
                ),
                color,
                -1
            )

            cv2.putText(
                frame,
                label,
                (
                    label_x + 6,
                    label_y - 5
                ),
                font,
                font_scale,
                (0, 0, 0),
                thickness,
                cv2.LINE_AA
            )

    # --------------------------------------------------
    # INFORMATION PANEL
    # --------------------------------------------------

    def draw_information(self, frame, traffic, timestamp):

        panel = [
            f"COUNTED: {self.counter.total}",
            f"ACTIVE VEHICLES: {traffic['active_vehicles']}",
            f"TRAFFIC: {traffic['congestion_level']}",
            f"TIME: {timestamp:.1f}s",
        ]

        for index, text in enumerate(panel):

            y = 30 + index * 32

            cv2.putText(
                frame,
                text,
                (15, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

    # --------------------------------------------------
    # PLAYBACK SPEED
    # --------------------------------------------------

    def change_speed(self, direction):

        self.playback_speed += direction * self.speed_step

        self.playback_speed = max(
            self.minimum_speed,
            min(self.maximum_speed, self.playback_speed)
        )

    # --------------------------------------------------
    # ZOOM SYSTEM
    # --------------------------------------------------

    def change_zoom(self, direction):

        self.zoom_level += direction * self.zoom_step

        self.zoom_level = max(
            self.minimum_zoom,
            min(self.maximum_zoom, self.zoom_level)
        )

    def reset_zoom(self):

        self.zoom_level = 1.0
        self.center_zoom()

    def center_zoom(self):

        self.zoom_focus_x = 0.5
        self.zoom_focus_y = 0.5

    def set_zoom_focus(self, x, y):

        if not self.frame_width or not self.frame_height:
            return

        self.zoom_focus_x = max(
            0.0,
            min(1.0, float(x) / self.frame_width)
        )

        self.zoom_focus_y = max(
            0.0,
            min(1.0, float(y) / self.frame_height)
        )

    def move_zoom_focus(self, dx, dy):

        step = 0.05

        self.zoom_focus_x = max(
            0.0,
            min(1.0, self.zoom_focus_x + dx * step)
        )

        self.zoom_focus_y = max(
            0.0,
            min(1.0, self.zoom_focus_y + dy * step)
        )

    def get_zoom_crop(self):

        width = self.frame_width
        height = self.frame_height

        if not width or not height:
            return 0, 0, width, height

        crop_width = max(1, int(width / self.zoom_level))
        crop_height = max(1, int(height / self.zoom_level))

        focus_x = int(self.zoom_focus_x * width)
        focus_y = int(self.zoom_focus_y * height)

        x1 = focus_x - crop_width // 2
        y1 = focus_y - crop_height // 2

        x1 = max(0, min(width - crop_width, x1))
        y1 = max(0, min(height - crop_height, y1))

        return x1, y1, crop_width, crop_height

    def apply_zoom(self, frame):

        height, width = frame.shape[:2]

        self.frame_width = width
        self.frame_height = height

        if self.zoom_level <= 1.0:
            return frame

        x1, y1, crop_width, crop_height = self.get_zoom_crop()

        cropped = frame[
            y1:y1 + crop_height,
            x1:x1 + crop_width
        ]

        return cv2.resize(
            cropped,
            (width, height),
            interpolation=cv2.INTER_LINEAR
        )

    # --------------------------------------------------
    # VIDEO CONTROL BUTTONS
    # --------------------------------------------------

    def create_buttons(self, width, height):

        labels = [
            "PAUSE",
            "SLOWER",
            "FASTER",
            "ZOOM +",
            "ZOOM -",
            "CENTER",
            "RESET",
            "QUIT"
        ]

        button_height = 42
        gap = 5
        start_x = 8

        button_width = (
            width - 2 * start_x - gap * (len(labels) - 1)
        ) // len(labels)

        button_width = max(45, button_width)

        y1 = max(5, height - button_height - 10)

        self.buttons = []

        for index, label in enumerate(labels):

            x1 = start_x + index * (button_width + gap)
            x2 = x1 + button_width
            y2 = y1 + button_height

            self.buttons.append({
                "label": label,
                "rect": (x1, y1, x2, y2)
            })

    def mouse_callback(self, event, x, y, flags, userdata):

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        # First, check whether a control button was clicked.
        for button in self.buttons:

            x1, y1, x2, y2 = button["rect"]

            if x1 <= x <= x2 and y1 <= y <= y2:

                label = button["label"]

                if label == "PAUSE":
                    self.paused = not self.paused

                elif label == "SLOWER":
                    self.change_speed(-1)

                elif label == "FASTER":
                    self.change_speed(1)

                elif label == "ZOOM +":
                    self.change_zoom(1)

                elif label == "ZOOM -":
                    self.change_zoom(-1)

                elif label == "CENTER":
                    self.center_zoom()

                elif label == "RESET":
                    self.reset_zoom()

                elif label == "QUIT":
                    self.quit_requested = True

                return

        # Convert the click on the zoomed preview
        # back to coordinates in the original frame.
        if not self.frame_width or not self.frame_height:
            return

        x1, y1, crop_width, crop_height = self.get_zoom_crop()

        original_x = x1 + (
            x / max(1, self.frame_width)
        ) * crop_width

        original_y = y1 + (
            y / max(1, self.frame_height)
        ) * crop_height

        self.set_zoom_focus(original_x, original_y)

    def draw_controls(self, frame):

        self.create_buttons(
            frame.shape[1],
            frame.shape[0]
        )

        for button in self.buttons:

            label = button["label"]

            if label == "PAUSE" and self.paused:
                label = "RESUME"

            x1, y1, x2, y2 = button["rect"]

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (45, 45, 45),
                -1
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (220, 220, 220),
                1
            )

            text_size = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                1
            )[0]

            text_x = x1 + (x2 - x1 - text_size[0]) // 2
            text_y = y1 + (y2 - y1 + text_size[1]) // 2

            cv2.putText(
                frame,
                label,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

        speed_text = f"PLAYBACK: {self.playback_speed:.2f}x"
        zoom_text = f"ZOOM: {self.zoom_level:.2f}x"

        cv2.putText(
            frame,
            speed_text,
            (10, max(25, frame.shape[0] - 75)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 220, 255),
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            zoom_text,
            (10, max(25, frame.shape[0] - 48)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 220, 255),
            2,
            cv2.LINE_AA
        )

        return frame

    # --------------------------------------------------
    # KEYBOARD CONTROLS
    # --------------------------------------------------

    def handle_key(self, key):

        if key == ord("q"):
            self.quit_requested = True

        elif key == ord(" "):
            self.paused = not self.paused

        elif key in (ord("+"), ord("=")):
            self.change_speed(1)

        elif key in (ord("-"), ord("_")):
            self.change_speed(-1)

        elif key in (ord("z"), ord("Z"), ord("]")):
            self.change_zoom(1)

        elif key in (ord("x"), ord("X"), ord("[")):
            self.change_zoom(-1)

        elif key == ord("0"):
            self.reset_zoom()

        elif key in (ord("w"), ord("W")):
            self.move_zoom_focus(0, -1)

        elif key in (ord("s"), ord("S")):
            self.move_zoom_focus(0, 1)

        elif key in (ord("a"), ord("A")):
            self.move_zoom_focus(-1, 0)

        elif key in (ord("d"), ord("D")):
            self.move_zoom_focus(1, 0)

    # --------------------------------------------------
    # MAIN ANNOTATION
    # --------------------------------------------------

    def annotate(self, frame, objects, speeds, traffic, timestamp):

        draw_counting_line(
            frame,
            self.counting_line
        )

        self.draw_objects(
            frame,
            objects,
            speeds
        )

        self.draw_information(
            frame,
            traffic,
            timestamp
        )

        return frame

    # --------------------------------------------------
    # VIDEO PROCESSING ENGINE
    # --------------------------------------------------

    def run(
        self,
        input_path,
        output_path,
        csv_path,
        summary_path,
        save_video=True,
        show_window=False,
        frame_stride=1
    ):

        input_path = Path(input_path)
        output_path = Path(output_path)
        csv_path = Path(csv_path)
        summary_path = Path(summary_path)

        if not input_path.exists():
            raise FileNotFoundError(
                f"Video not found: {input_path}"
            )

        for path in (output_path, csv_path, summary_path):
            path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

        capture = cv2.VideoCapture(str(input_path))

        if not capture.isOpened():
            raise RuntimeError(
                f"Could not open video: {input_path}"
            )

        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        self.frame_width = width
        self.frame_height = height

        self.counting_line = self.create_counting_line(
            width,
            height
        )

        analytics = self.config.get("analytics", {})
        motion = Mobility(width, height, analytics.get("calibration"))
        self.counter = TrafficCounter(
            self.counting_line,
            margin_px=analytics.get("crossing_margin_px", 0),
            max_gap_frames=analytics.get("crossing_max_gap_frames"),
        )

        writer = None

        if save_video:

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            writer = cv2.VideoWriter(
                str(output_path),
                fourcc,
                fps,
                (width, height)
            )

            if not writer.isOpened():
                capture.release()
                raise RuntimeError(
                    "Could not create output video."
                )

        if show_window:

            cv2.namedWindow(
                self.window_name,
                cv2.WINDOW_NORMAL
            )

            cv2.resizeWindow(
                self.window_name,
                min(width, 1280),
                min(height, 800)
            )

            cv2.setMouseCallback(
                self.window_name,
                self.mouse_callback
            )

        frame_number = 0

        last_traffic = {
            "active_vehicles": 0,
            "congestion_level": "LOW",
            "active_by_class": {}
        }

        last_display = None
        stopped_early = False
        frame_stride = max(1, int(frame_stride))
        analyzed = 0
        started = perf_counter()

        try:

            while True:

                # Keep showing the last frame while paused.
                if show_window and self.paused:

                    if last_display is not None:

                        zoomed_frame = self.apply_zoom(
                            last_display.copy()
                        )

                        display_frame = self.draw_controls(
                            zoomed_frame
                        )

                        cv2.imshow(
                            self.window_name,
                            display_frame
                        )

                    key = cv2.waitKey(30) & 0xFF
                    self.handle_key(key)

                    if self.quit_requested:
                        stopped_early = True
                        break

                    continue

                success, frame = capture.read()

                if not success:
                    break

                frame_number += 1

                if (frame_number - 1) % frame_stride != 0:

                    if writer:
                        writer.write(frame)

                    continue

                timestamp = (frame_number - 1) / fps

                # Run YOLO detection and ByteTrack.
                result = self.detector.track(frame)
                analyzed += 1
                objects = self.parser.parse(result)

                # Assign lane information.
                for obj in objects:

                    obj["lane"] = None

                    for lane_name, polygon in self.lanes.items():

                        if point_in_polygon(
                            obj["bottom_center"],
                            polygon
                        ):

                            obj["lane"] = lane_name
                            break

                # Update traffic analytics.
                self.counter.update(
                    objects,
                    frame_number,
                    timestamp
                )

                speeds = self.speed_estimator.update(
                    objects,
                    timestamp
                )

                calibrated = motion.observe(objects, timestamp)
                if motion.matrix is not None:
                    speeds = calibrated

                last_traffic = self.traffic_analyzer.analyze(
                    objects
                )

                annotated = self.annotate(
                    frame.copy(),
                    objects,
                    speeds,
                    last_traffic,
                    timestamp
                )

                # Save the original full-frame output.
                if writer:
                    writer.write(annotated)

                last_display = annotated

                if show_window:

                    zoomed_frame = self.apply_zoom(
                        annotated.copy()
                    )

                    display_frame = self.draw_controls(
                        zoomed_frame
                    )

                    cv2.imshow(
                        self.window_name,
                        display_frame
                    )

                    delay = max(
                        1,
                        int(1000 / (fps * self.playback_speed))
                    )

                    key = cv2.waitKey(delay) & 0xFF
                    self.handle_key(key)

                    if self.quit_requested:
                        stopped_early = True
                        break

                if frame_number % 100 == 0:

                    print(
                        f"Processed: {frame_number}/{total_frames} "
                        f"| Counted: {self.counter.total} "
                        f"| Active: {last_traffic['active_vehicles']} "
                        f"| Speed: {self.playback_speed:.2f}x "
                        f"| Zoom: {self.zoom_level:.2f}x"
                    )

        finally:

            capture.release()

            if writer:
                writer.release()

            if show_window:
                cv2.destroyAllWindows()

        elapsed = perf_counter() - started
        # Export crossing events.
        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            fields = [
                "frame",
                "timestamp_seconds",
                "track_id",
                "class_name",
                "direction"
            ]

            csv_writer = csv.DictWriter(
                file,
                fieldnames=fields
            )

            csv_writer.writeheader()
            csv_writer.writerows(self.counter.events)

        # Generate final analysis summary.
        summary = {
            "input_video": str(input_path),
            "frames_processed": frame_number,
            "mobility": motion.summary(),
            "forecast": forecast(self.counter.events, frame_number / fps),
            "frames_analyzed": analyzed,
            "frame_stride": frame_stride,
            "processing_seconds": round(elapsed, 4),
            "analysis_fps": round(analyzed / elapsed, 2) if elapsed else None,
            "counts_by_direction": self.counter.directions,
            "total_video_frames": total_frames,
            "completed": not stopped_early,
            "fps": fps,
            "duration_seconds": round(frame_number / fps, 2),
            "total_crossings": self.counter.total,
            "counts_by_class": dict(
                self.counter.counts_by_class
            ),
            "last_traffic_snapshot": last_traffic,
            "speed_estimation_enabled": motion.matrix is not None or bool(
                self.config.get(
                    "analytics", {}
                ).get("speed_enabled", False)
            ),
            "counting_line": list(self.counting_line)
        }

        with summary_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                summary,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("\nTrafficBrain-AI finished.")
        print("Frames processed:", frame_number)
        print("Total crossings:", self.counter.total)
        print("CSV report:", csv_path)
        print("Summary:", summary_path)

        if save_video:
            print("Output video:", output_path)

        return summary
import csv
import asyncio
import sys
import json
import logging
import subprocess
import threading
import uuid
from datetime import datetime
from pathlib import Path

import yaml
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
UPLOAD_DIR = ROOT / "backend" / "uploads"
JOBS_DIR = ROOT / "backend" / "jobs"
CONFIG_PATH = ROOT / "config.yaml"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
JOBS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="TrafficBrain-AI API",
    version="2.0.0",
    description="Intelligent Traffic Analysis Platform"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from backend.history import history

jobs = history()
slots = threading.BoundedSemaphore(2)
uploaded_videos = {}
jobs_lock = threading.Lock()
logger = logging.getLogger(__name__)


class Calibration(BaseModel):
    points: list[tuple[float, float]] = Field(min_length=4, max_length=4)
    width_m: float = Field(gt=0, le=500)
    length_m: float = Field(gt=0, le=2000)

    @field_validator("points")
    @classmethod
    def validate_zone(cls, points):
        import cv2
        import numpy as np
        polygon = np.float32(points)
        if not (np.all((polygon >= 0) & (polygon <= 1))
                and cv2.isContourConvex(polygon) and cv2.contourArea(polygon) > .001):
            raise ValueError("Select four corners around a convex road rectangle")
        return points


class StartJobRequest(BaseModel):
    camera: str = Field(default="Camera 1", min_length=1, max_length=80)
    calibration: Calibration | None = None
    line_ratio: float = Field(default=.5, gt=0, lt=1)
    video_id: str


def load_config():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError("config.yaml was not found.")

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def update_job(job_id, **values):
    with jobs_lock:
        if job_id in jobs:
            jobs[job_id].update(values)
            jobs[job_id]["updated_at"] = datetime.now().isoformat()


def public_job(job):
    """Keep server filesystem paths out of HTTP and WebSocket responses."""
    result = {key: value for key, value in job.items()
              if key not in {"output_video", "output_csv", "input_path"}}
    if isinstance(result.get("summary"), dict):
        result["summary"] = dict(result["summary"])
        if result["summary"].get("input_video"):
            result["summary"]["input_video"] = Path(result["summary"]["input_video"]).name
    return result


def run_analysis(job_id, input_path):
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    output_video = job_dir / "analyzed.mp4"
    output_csv = job_dir / "traffic_events.csv"
    output_json = job_dir / "summary.json"

    try:
        update_job(
            job_id,
            status="processing",
            progress=0,
            message="Loading traffic analysis engine..."
        )

        from src.video_processor import VideoProcessor

        config = load_config()
        settings = jobs[job_id]
        config["analytics"]["calibration"] = settings.get("calibration")
        config["analytics"]["counting_line"] = {"y_ratio": settings.get("line_ratio", .5)}
        processor = VideoProcessor(config)

        update_job(
            job_id,
            message="Processing video with YOLO and ByteTrack..."
        )

        processor.run(
            input_path=input_path,
            output_path=output_video,
            csv_path=output_csv,
            summary_path=output_json,
            save_video=True,
            show_window=False,
            frame_stride=1
        )

        update_job(
            job_id,
            progress=95,
            message="Converting video to browser-compatible H.264..."
        )

        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        converted_video = output_video.with_name("analyzed_h264.mp4")

        conversion = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i", str(output_video),
                "-map", "0:v:0",
                "-map", "0:a?",
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "23",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-b:a", "128k",
                "-movflags", "+faststart",
                str(converted_video)
            ],
            capture_output=True,
            text=True
        )

        if conversion.returncode != 0:
            if converted_video.exists():
                converted_video.unlink()

            raise RuntimeError(
                "H.264 conversion failed: " + conversion.stderr[-2000:]
            )

        converted_video.replace(output_video)

        summary = {}
        if output_json.exists():
            with output_json.open("r", encoding="utf-8") as file:
                summary = json.load(file)

        update_job(
            job_id,
            status="completed",
            progress=100,
            message="Analysis completed successfully.",
            summary=summary,
            output_video=str(output_video),
            output_csv=str(output_csv),
            completed_at=datetime.now().isoformat()
        )

    except Exception as error:
        logger.exception("Video analysis failed for job %s", job_id)
        update_job(
            job_id,
            status="failed",
            message="Video processing failed. Check the local API console for details.",
            error_type=type(error).__name__
        )


def process_camera(job_id, path):
    with slots:
        run_analysis(job_id, path)
        try:
            history(jobs[job_id])
        except Exception:
            logger.exception("Could not save job history")
            update_job(job_id, message="History unavailable. Download this report before restart.")


@app.get("/api/benchmark")
def benchmark():
    return json.loads((ROOT / "benchmarks/metro.json").read_text())


@app.get("/api/jobs/{job_id}/csv")
def download_events(job_id: str):
    job = jobs.get(job_id)
    if not job or not job.get("output_csv") or not Path(job["output_csv"]).is_file():
        raise HTTPException(404, "Crossings unavailable")
    return FileResponse(job["output_csv"], filename="crossings.csv", media_type="text/csv")


@app.get("/")
def root():
    return {
        "name": "TrafficBrain-AI",
        "version": "2.0.0",
        "status": "online"
    }


@app.get("/api/health")
def health():
    return {
        "api": "online",
        "engine": "available",
        "timestamp": datetime.now().isoformat()
    }


@app.post("/api/videos/upload")
async def upload_video(file: UploadFile = File(...)):
    allowed_extensions = {".mp4", ".avi", ".mov", ".mkv"}

    original_name = Path(file.filename or "video.mp4").name
    extension = Path(original_name).suffix.lower()

    if extension not in allowed_extensions:
        await file.close()
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format."
        )

    video_id = str(uuid.uuid4())
    destination = UPLOAD_DIR / f"{video_id}{extension}"

    try:
        with destination.open("wb") as output:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
        if destination.stat().st_size == 0:
            raise HTTPException(status_code=400, detail="Video file is empty.")
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    uploaded_videos[video_id] = {
        "id": video_id,
        "name": original_name,
        "path": str(destination),
        "size": destination.stat().st_size,
        "uploaded_at": datetime.now().isoformat()
    }

    return {key: value for key, value in uploaded_videos[video_id].items() if key != "path"}


@app.get("/api/videos")
def list_videos():
    return [{key: value for key, value in video.items() if key != "path"}
            for video in uploaded_videos.values()]


@app.post("/api/jobs")
def start_job(request: StartJobRequest):
    video = uploaded_videos.get(request.video_id)

    if not video:
        raise HTTPException(status_code=404, detail="Video not found.")

    input_path = Path(video["path"])

    if not input_path.exists():
        raise HTTPException(status_code=404, detail="Video file is missing.")

    job_id = str(uuid.uuid4())

    job = {
        "id": job_id,
        "camera": request.camera,
        "line_ratio": request.line_ratio,
        "calibration": request.calibration.model_dump() if request.calibration else None,
        "video_id": request.video_id,
        "video_name": video["name"],
        "status": "queued",
        "progress": 0,
        "message": "Job queued.",
        "created_at": datetime.now().isoformat(),
        "summary": None
    }

    with jobs_lock:
        jobs[job_id] = job

    worker = threading.Thread(
        target=process_camera,
        args=(job_id, input_path),
        daemon=True
    )
    worker.start()

    return public_job(job)


@app.get("/api/jobs")
def list_jobs():
    with jobs_lock:
        return [public_job(job) for job in jobs.values()]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)

        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")

        return public_job(job)


@app.get("/api/jobs/{job_id}/summary")
def get_job_summary(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)

    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="Analysis is not complete.")

    return public_job(job).get("summary") or {}


@app.get("/api/jobs/{job_id}/video")
def get_processed_video(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)

    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="Video is not ready.")

    path = Path(job["output_video"])

    if not path.exists():
        raise HTTPException(status_code=404, detail="Output video not found.")

    return FileResponse(
        path,
        media_type="video/mp4",
        filename="traffic_analyzed.mp4",
        content_disposition_type="inline"
    )


@app.get("/api/jobs/{job_id}/events")
def get_job_events(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)

    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    if job["status"] != "completed":
        return []

    path = Path(job["output_csv"])

    if not path.exists():
        return []

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


@app.websocket("/ws/jobs/{job_id}")
async def job_updates(websocket: WebSocket, job_id: str):
    await websocket.accept()

    try:
        while True:
            with jobs_lock:
                job = jobs.get(job_id)
                payload = public_job(job) if job else None

            if payload is None:
                await websocket.send_json({
                    "status": "not_found",
                    "message": "Job not found."
                })
                break

            await websocket.send_json(payload)

            if payload["status"] in {"completed", "failed"}:
                break

            await asyncio.sleep(1)

    except WebSocketDisconnect:
        pass




from backend.plates import router as plate_router

app.include_router(plate_router)


@app.post("/api/jobs/{job_id}/evaluate")
def score_crossings(job_id: str, file: UploadFile = File(...), tolerance: int = 5):
    from tempfile import TemporaryDirectory
    from src.evaluate import evaluate, read_events

    job = jobs.get(job_id)
    if not job or not job.get("output_csv") or not Path(job["output_csv"]).is_file():
        raise HTTPException(404, "Crossings unavailable")
    if not 0 <= tolerance <= 300:
        raise HTTPException(422, "Tolerance must be between 0 and 300 frames")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "labels.csv"
        data = file.file.read(2_000_001)
        if len(data) > 2_000_000:
            raise HTTPException(413, "Labels exceed 2 MB")
        path.write_bytes(data)
        try:
            return evaluate(read_events(path), read_events(Path(job["output_csv"])), tolerance)
        except (ValueError, KeyError, csv.Error) as error:
            raise HTTPException(422, "Check frame, class_name and direction columns") from error

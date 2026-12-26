# TrafficBrain-AI
[Camera dashboard, calibration, alerts, forecasts and deployment](INTELLIGENCE.md)
[Counting evaluation and reproducible example / راهنمای ارزیابی شمارش](COUNTING.md)

**تحلیل ویدئوی ترافیک، ردیابی خودرو و پردازش پلاک با Python و React**

TrafficBrain-AI is a local video-analysis project using YOLO, ByteTrack, OpenCV, FastAPI, React and Streamlit. It tracks vehicles, counts line crossings, summarizes traffic conditions, and includes a separate Iranian license-plate detection/OCR workflow.

## Features

- Detect and track cars, motorcycles, buses and trucks with persistent IDs.
- Count crossings of a configurable line and export CSV events and JSON summaries.
- Estimate congestion from active vehicle counts; optionally estimate speed after pixel-to-meter calibration.
- Upload videos in React, monitor analysis jobs, and play H.264 output in the browser.
- Browse exported plate records, OCR confidence and cropped plate images in React.
- Use Streamlit for traffic analysis, image enhancement and plate recognition.
- Process locally after dependencies and model weights have been downloaded.

## Quick start — Windows

Checked with **Python 3.10.11** and **Node.js 24.11.1**. Use Node.js 24 for the TypeScript frontend tests.

```powershell
git clone https://github.com/erfanhags/TrafficBrain-AI.git
cd TrafficBrain-AI
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
```

Run the model-download command from the repository root. Model weights and video datasets are not stored in Git; the initial model download needs internet access.

### React dashboard and API

In the first terminal, from the repository root:

```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
cd frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Open `http://127.0.0.1:5173`. Select **Video Management**, upload an MP4/AVI/MOV/MKV file, and open its analysis result. Interactive API documentation is at `http://127.0.0.1:8000/docs`.

Both `backend.app.main:app` and the compatibility import `backend.api:app` expose the same API. Start **one** of them. To change the frontend's API address, configure `VITE_API_URL` using [frontend/.env.example](frontend/.env.example). A different frontend origin also needs to be added to the backend CORS allowlist.

`backend.api` preserves the import path, not its older HTTP contract. Clients should upload to `/api/videos/upload`, then post a JSON `video_id` to `/api/jobs`. Job lists and event responses are JSON arrays; the previous multipart job-creation endpoint and `/api/statistics` are superseded by the current dashboard/API schema.

### Streamlit and plate recognition

From the root, with the Python environment activated:

```powershell
python -m streamlit run dashboard.py
```

Use the plate-recognition page in the Streamlit sidebar to upload/process a video. This feature additionally requires the **Tesseract executable** and **Persian (`fas`) and English (`eng`) language data**. Installing the Python `pytesseract` package does not install the executable. The helper searches `PATH` and standard Windows Tesseract installation directories.

The React **Plate Recognition** page displays records exported to `output/plates/`; it does not launch OCR. Plate records are exported when processing ends. WebSocket updates reflect changes to those exported files, rather than streaming detections during the processing run.

### Standalone previews

Place a video at `data/traffic.mp4` and run `python main.py` for traffic counting. For plate recognition, place a video at `traffic_input.mp4` in the root and run `python run_plate_pipeline.py`. Both commands expect `yolo11n.pt` in the root. Press **Q** in a preview window to stop.

The API reads `config.yaml`; the standalone preview scripts retain constants near the top of each file.

## راهنمای فارسی

ابتدا محیط Python و وابستگی‌ها را نصب و مدل `yolo11n.pt` را دریافت کنید. سرور FastAPI و رابط React را طبق دستورات بالا در دو ترمینال جدا اجرا کنید. از بخش **Video Management** ویدئو را بارگذاری کنید؛ پس از پایان تحلیل، ویدئوی علامت‌گذاری‌شده و آمار عبور خودروها در دسترس است.

برای پردازش پلاک، داشبورد Streamlit را اجرا کنید و از صفحهٔ پلاک استفاده کنید. Tesseract و داده‌های زبان فارسی و انگلیسی باید جداگانه نصب شوند. صفحهٔ پلاک در React نتایج ذخیره‌شدهٔ این پردازش را نمایش می‌دهد.

ویدئوها، تصاویر پلاک، داده‌های ورودی و گزارش‌های تولیدشده در مخزن عمومی قرار نمی‌گیرند. پس از دریافت پروژه، ویدئوی ورودی خودتان را اضافه کنید.

## Configuration and limitations

- `config.yaml` controls the API detector, tracker, counting line, congestion thresholds and optional speed calibration. Speed estimation is disabled by default and requires meaningful camera calibration through `pixels_per_meter`.
- This is a local development application. It has no account authentication, persistent job database or distributed queue. Use one API worker. Restarting it clears job/upload indexes; output files remain on disk.
- Keep the API bound to localhost unless you add authentication and resource controls. Upload size and concurrent jobs are not production-limited.
- OCR and counts depend on blur, occlusion, camera angle and tracker ID changes. Software tests do not establish recognition accuracy.
- A synthetic smoke check covers YOLO inference, report export, H.264 conversion and output decoding. Real Persian-plate accuracy still requires suitable footage and Tesseract configuration.

## Tests and build

```powershell
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
cd frontend
npm ci
npm test
npm run build
npm run lint
```

Regression coverage includes exact-line crossings, one count per track, uploads/jobs, plate endpoints and WebSockets, filtering of filesystem paths, raw-frame OCR input and confidence summaries. Tests use synthetic fixtures; they do not download model weights or run Tesseract.

## Layout

```text
backend/app/main.py       FastAPI upload, analysis and output endpoints
backend/api.py            Compatibility import for the same API
backend/plates.py         Exported plate records, crops and WebSocket routes
frontend/                 React + TypeScript dashboard
src/                      Detection, tracking, counting and video processing
src/plate_enhancer/       Image enhancement and Tesseract helpers
dashboard.py              Streamlit traffic dashboard
pages/                    Streamlit plate-recognition page
main.py                   Standalone traffic-counting launcher
run_plate_pipeline.py     Standalone plate-processing launcher
tests/                    Python regression tests
```

## Components

The project integrates Ultralytics YOLO/ByteTrack, OpenCV, FastAPI, React, Streamlit, Tesseract and FFmpeg through `imageio-ffmpeg`. Third-party components, weights and assets retain their respective licenses. No blanket license is assigned to third-party material by this repository.

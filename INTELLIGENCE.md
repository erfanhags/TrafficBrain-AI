# Traffic intelligence dashboard

Use the React dashboard and FastAPI server from README. Use one API worker. The standalone OpenCV launcher and Streamlit pages do not offer the full dashboard.

1. Choose one or more recorded camera clips. Give each a camera name, position the yellow line and start analysis. The API processes two clips concurrently, with one tracker per job. Additional jobs wait. This is recorded-video ingestion, not live RTSP. Browser preview depends on codec support. Use H.264 MP4 for calibration.
2. Optional speed measurement requires a stationary camera and a planar rectangle with known dimensions. Click far left, far right, near right, near left. Enter width across the road and length along it. Only positions inside this polygon are measured. Check against reference speeds before use. Median speed is per valid track observation, not per unique vehicle. The estimate uses the bottom center over 0.45–1 seconds. Speeds above 250 km/h are discarded.
3. Open View Details. Heatmap cells represent tracked positions, including repeated stationary observations. The alert queue seeks to two seconds before each cue. Review every alert. Stops require five seconds of limited displacement. Possible collisions are proximity followed by low motion of both tracks, not verified crashes. Queues, occlusions, camera motion and ID switches can trigger errors.
4. The chart uses complete ten-second intervals only. After twelve intervals, a ridge model uses three previous counts to forecast the next window. MAE uses a chronological holdout before refitting. Compare with persistence. Short clips provide little statistical evidence.
5. Export the summary JSON and crossings CSV. Use Validate crossings with independent labels from the same video. See [evaluation](COUNTING.md). The browser uses a five-frame tolerance.

## Reproduce the separate hourly experiment

Source: Hogue, J. (2019), [Metro Interstate Traffic Volume](https://doi.org/10.24432/C5X60B), UCI Machine Learning Repository, CC BY 4.0. Use the full Python requirements.

    curl -fL https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip -o metro.zip
    unzip -p metro.zip > metro.csv.gz
    OMP_NUM_THREADS=2 python -m src.forecast metro.csv.gz > benchmarks/metro.json

The overview reads the checked-in evaluation. Average duplicate timestamps, align hourly, skip targets missing any required lag. Use hour, weekday and observed volumes at lags 1, 2, 24 and 168. Train once on the earliest 80%, score one hour ahead with observed past values on the latest 20%. The historical model does not transfer directly to individual camera clips. See [model scores](benchmarks/metro.json).

## Local deployment

    export DB_PASSWORD="$(openssl rand -hex 24)"
    docker compose up --build

Keep the same password when reusing the database volume. Visit http://127.0.0.1:5173. Initial YOLO weight download requires network access. The Compose services target local use only. The API is unauthenticated. Do not expose it directly to the internet. Jobs and uploads contain potentially sensitive video. Plan retention and disk capacity. PostgreSQL persists finished job metadata and summary JSON, while mounted volumes store uploaded and analyzed media. In-flight jobs are not resumed after a restart. Outside Compose, DATABASE_URL is optional. Without it metadata is in memory. The Docker API does not include standalone Streamlit/plate OCR workflows.

## Verification notes

Local CPU run on ImageAI data-videos/traffic.mp4, YOLO11n at 640, confidence 0.30, ByteTrack, horizontal midline, stride 1. 2,115 frames at 25 source fps. The processing loop reported 32.5 analyzed fps, excluding model initialization and H.264 conversion. Output: 75 crossings (49 cars, 7 motorcycles, 8 trucks, 11 buses). No reference labels or physical calibration were available. This run measures throughput, not accuracy. The test video is not redistributed.

Direct Python processing, H.264 conversion, PostgreSQL persistence, dashboard rendering and alert seeking were exercised. Compose config validated. Full Docker builds exhausted available local disk and remain unverified.

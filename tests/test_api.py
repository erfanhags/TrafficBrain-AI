import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from backend.app import main as api
from backend import plates


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.addCleanup(patch.stopall)
        patch.object(api, "UPLOAD_DIR", root).start()
        patch.object(plates, "ROOT_DIR", root).start()
        api.jobs.clear()
        api.uploaded_videos.clear()
        self.client = TestClient(api.app)
        self.addCleanup(self.client.close)

    def test_upload_rejects_empty_video(self):
        response = self.client.post("/api/videos/upload", files={"file": ("empty.mp4", b"", "video/mp4")})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(list(Path(self.temp.name).iterdir()), [])
        self.assertEqual(api.uploaded_videos, {})

    def test_upload_and_start_match_frontend_contract(self):
        with patch.object(api, "threading"):
            uploaded = self.client.post("/api/videos/upload", files={"file": ("test.mp4", b"test fixture", "video/mp4")})
            self.assertEqual(uploaded.status_code, 200)
            self.assertNotIn("path", uploaded.json())
            self.assertNotIn("path", self.client.get("/api/videos").json()[0])
            job = self.client.post("/api/jobs", json={"video_id": uploaded.json()["id"]})
        self.assertEqual(job.status_code, 200)
        self.assertEqual(job.json()["status"], "queued")
        job_id = job.json()["id"]
        self.assertEqual(self.client.get(f"/api/jobs/{job_id}").json()["id"], job_id)
        self.assertEqual(self.client.get(f"/api/jobs/{job_id}/video").status_code, 409)

    def test_unknown_video_and_job_return_404(self):
        self.assertEqual(self.client.post("/api/jobs", json={"video_id": "missing"}).status_code, 404)
        self.assertEqual(self.client.get("/api/jobs/missing").status_code, 404)

    def test_failed_job_does_not_reveal_local_paths(self):
        api.jobs["failed"] = {"id": "failed", "status": "queued"}
        path = Path(self.temp.name) / "private-input.mp4"
        with self.assertLogs(api.logger, level="ERROR"), patch.object(api, "JOBS_DIR", Path(self.temp.name)), patch.object(api, "load_config", side_effect=RuntimeError(f"Could not open {path}")):
            api.run_analysis("failed", path)
        response = self.client.get("/api/jobs/failed")
        self.assertEqual(response.json()["status"], "failed")
        self.assertNotIn(str(path), response.text)
        self.assertNotIn("private-input.mp4", response.text)

    def test_unsupported_upload_is_rejected(self):
        response = self.client.post("/api/videos/upload", files={"file": ("test.exe", b"x")})
        self.assertEqual(response.status_code, 400)

    def test_plate_list_statistics_crop_and_websocket(self):
        folder = Path(self.temp.name) / "output" / "plates"
        (folder / "crops").mkdir(parents=True)
        record = {"track_id": 7, "plate_text": "TEST123", "ocr_confidence": 80, "vehicle": "car"}
        (folder / "plate_records.json").write_text(json.dumps([record]), encoding="utf-8")
        (folder / "crops" / "track_7_latest.jpg").write_bytes(b"synthetic image fixture")
        response = self.client.get("/api/plates").json()
        self.assertEqual(response["total"], 1)
        self.assertTrue(response["records"][0]["crop_available"])
        self.assertEqual(self.client.get("/api/plates?search=nomatch").json()["total"], 0)
        self.assertEqual(self.client.get("/api/plates/statistics").json()["recognized_plates"], 1)
        self.assertEqual(self.client.get("/api/plates/7/crop").status_code, 200)
        self.assertEqual(self.client.get("/api/plates/not-an-id/crop").status_code, 400)
        with self.client.websocket_connect("/ws/plates") as ws:
            snapshot = ws.receive_json()
            self.assertEqual(snapshot["count"], 1)
            self.assertEqual(snapshot["records"][0]["track_id"], 7)

    def test_completed_job_serves_outputs_without_local_paths(self):
        folder = Path(self.temp.name)
        video = folder / "result.mp4"
        events = folder / "events.csv"
        video.write_bytes(b"synthetic output fixture")
        events.write_text("track_id,class_name\n7,car\n", encoding="utf-8")
        api.jobs["done"] = {"id": "done", "status": "completed", "output_video": str(video), "output_csv": str(events), "summary": {"input_video": str(folder / "input.mp4"), "total_crossings": 1}}
        job = self.client.get("/api/jobs/done").json()
        self.assertNotIn("output_video", job)
        self.assertNotIn("output_csv", job)
        self.assertEqual(job["summary"]["input_video"], "input.mp4")
        self.assertEqual(self.client.get("/api/jobs/done/video").content, video.read_bytes())
        self.assertEqual(self.client.get("/api/jobs/done/events").json()[0]["track_id"], "7")
        with self.client.websocket_connect("/ws/jobs/done") as ws:
            self.assertNotIn("output_video", ws.receive_json())


if __name__ == "__main__":
    unittest.main()

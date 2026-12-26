import unittest

from fastapi.testclient import TestClient

from backend.app.main import app
from src.forecast import forecast
from src.mobility import Mobility


def car(key, x, y=50):
    return {"track_id": key, "bottom_center": (x, y), "bbox": (x-10, y-20, x+10, y)}


class MobilityTests(unittest.TestCase):
    def test_metric_projection(self):
        road = Mobility(100, 100, dict(points=[[0,0],[1,0],[1,1],[0,1]], width_m=10, length_m=20))
        road.observe([car(1, 10)], 0)
        self.assertAlmostEqual(road.observe([car(1, 60)], .5)[1], 36)
        self.assertEqual(road.observe([car(1, 110)], 1), {})
        self.assertEqual(road.grid.sum(), 3)

    def test_stop_once_and_missing_track(self):
        road = Mobility(100, 100)
        for i in range(80):
            road.observe([car(1, 20)], i/10)
        self.assertEqual(len(road.alerts), 1)
        self.assertEqual(road.alerts[0]["kind"], "Long stop")
        self.assertIsNone(road.summary()["median_kmh"])

    def test_contact_and_stop(self):
        road = Mobility(100, 100)
        for i in range(30):
            road.observe([car(1, min(48, 10+4*i)), car(2, 55)], i/10)
        self.assertEqual([a["kind"] for a in road.alerts], ["Possible collision"])

    def test_flyby(self):
        road = Mobility(100, 100)
        for i in range(30):
            road.observe([car(1, 4*i), car(2, 55)], i/10)
        self.assertFalse(road.alerts)

    def test_forecast(self):
        self.assertIsNone(forecast([], 119)["next"])
        events = [{"timestamp_seconds": i*10+1} for i in range(13)]
        f = forecast(events, 122)
        self.assertEqual(len(f["counts"]), 12)
        self.assertEqual(f["next"], 1.)
        self.assertEqual(f["ridge_mae"], 0)

    def test_dashboard_contract(self):
        client = TestClient(app)
        self.assertEqual(client.get("/api/benchmark").json()["test"], 6783)
        response = client.post("/api/jobs", json={"video_id":"x", "calibration":{
            "points":[[0,0],[1,1],[0,1],[1,0]],"width_m":5,"length_m":10}})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(client.get("/api/jobs/missing/csv").status_code, 404)

    def test_scoring_upload(self):
        from unittest.mock import patch
        from backend.app.main import jobs
        with patch.dict(jobs, {"test":{"output_csv":"examples/counting/predictions.csv"}}):
            with open("examples/counting/truth.csv","rb") as labels:
                response = TestClient(app).post("/api/jobs/test/evaluate", files={"file":labels})
            self.assertEqual(response.json()["overall"]["f1"], .4)

import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class EntrypointTests(unittest.TestCase):
    def test_root_launcher_imports_without_starting_processing(self):
        spec = importlib.util.spec_from_file_location("trafficbrain_launcher", ROOT / "main.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertTrue(callable(module.track_vehicles))

    def test_backend_entrypoints_expose_one_application(self):
        from backend.app.main import app
        from backend.api import app as compatibility_app
        self.assertIs(app, compatibility_app)

    def test_active_api_has_both_traffic_and_plate_endpoints(self):
        from backend.app.main import app
        paths = set(app.openapi()["paths"])
        self.assertTrue({
            "/api/videos/upload", "/api/jobs", "/api/plates",
            "/api/plates/statistics", "/api/plates/{track_id}/crop",
        }.issubset(paths))


if __name__ == "__main__":
    unittest.main()

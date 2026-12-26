from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import run_plate_pipeline as cli


class PlateCliTests(unittest.TestCase):
    def test_ocr_receives_raw_frame_once_before_annotations(self):
        raw = np.zeros((32, 64, 3), dtype=np.uint8)
        captured = []
        capture = MagicMock()
        capture.isOpened.return_value = True
        capture.get.side_effect = lambda key: {
            cli.cv2.CAP_PROP_FPS: 25, cli.cv2.CAP_PROP_FRAME_WIDTH: 64,
            cli.cv2.CAP_PROP_FRAME_HEIGHT: 32,
        }.get(key, 0)
        capture.read.side_effect = [(True, raw.copy()), (False, None)]
        result = MagicMock()
        result.plot.return_value = np.full_like(raw, 255)
        pipeline = MagicMock()
        pipeline.get_records.return_value = []
        pipeline.export.return_value = {}
        def draw(frame, tracking_result):
            captured.append(frame.copy())
            return frame
        pipeline.draw.side_effect = draw
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.mp4"
            weights = Path(directory) / "weights.pt"
            source.touch()
            weights.touch()
            with patch.object(cli, "VIDEO_PATH", source), patch.object(cli, "MODEL_PATH", weights), patch.object(cli, "OUTPUT_DIR", Path(directory)), patch.object(cli, "load_model") as yolo, patch.object(cli, "PlatePipeline", return_value=pipeline), patch.object(cli.cv2, "VideoCapture", return_value=capture), patch.object(cli.cv2, "VideoWriter") as writer, patch.object(cli.cv2, "imshow"), patch.object(cli.cv2, "waitKey", return_value=-1), patch.object(cli.cv2, "destroyAllWindows"):
                writer.return_value.isOpened.return_value = True
                yolo.return_value.track.return_value = [result]
                cli.main()
        self.assertEqual(len(captured), 1)
        np.testing.assert_array_equal(captured[0], raw)
        capture.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()

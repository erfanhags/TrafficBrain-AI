
import cv2
import numpy as np
from pathlib import Path
import re


class PlateEnhancer:
    """
    Image enhancement tools for Iranian vehicle license plates.
    Supports preprocessing, enhancement variants and saving results.
    """

    def __init__(self, output_dir="output/plate_enhancements"):
        self.output_dir = Path(output_dir)

    # ---------------------------------------------------------
    # Validation
    # ---------------------------------------------------------

    @staticmethod
    def validate_image(image):
        if image is None:
            raise ValueError("Input image is empty.")

        if not isinstance(image, np.ndarray):
            raise TypeError("Input must be a NumPy image array.")

        if image.size == 0:
            raise ValueError("Input image has no pixels.")

        return image

    @staticmethod
    def grayscale(image):
        image = PlateEnhancer.validate_image(image)

        if len(image.shape) == 2:
            return image.copy()

        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # ---------------------------------------------------------
    # Basic Enhancement
    # ---------------------------------------------------------

    @staticmethod
    def clahe(image):
        gray = PlateEnhancer.grayscale(image)

        clahe = cv2.createCLAHE(
            clipLimit=3.0,
            tileGridSize=(8, 8)
        )

        return clahe.apply(gray)

    @staticmethod
    def otsu(image):
        gray = PlateEnhancer.grayscale(image)

        gray = cv2.GaussianBlur(
            gray,
            (3, 3),
            0
        )

        _, result = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        return result

    @staticmethod
    def adaptive(image):
        gray = PlateEnhancer.grayscale(image)

        height, width = gray.shape

        block_size = min(31, min(height, width))

        if block_size % 2 == 0:
            block_size -= 1

        if block_size < 3:
            return gray

        return cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            11
        )

    @staticmethod
    def sharpen(image):
        image = PlateEnhancer.validate_image(image)

        kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ], dtype=np.float32)

        return cv2.filter2D(
            image,
            -1,
            kernel
        )

    @staticmethod
    def denoise(image):
        image = PlateEnhancer.validate_image(image)

        if len(image.shape) == 2:
            return cv2.fastNlMeansDenoising(
                image,
                None,
                10,
                7,
                21
            )

        return cv2.fastNlMeansDenoisingColored(
            image,
            None,
            10,
            10,
            7,
            21
        )

    # ---------------------------------------------------------
    # Contrast and Brightness
    # ---------------------------------------------------------

    @staticmethod
    def contrast(image):
        image = PlateEnhancer.validate_image(image)

        if len(image.shape) == 2:
            clahe = cv2.createCLAHE(
                clipLimit=2.5,
                tileGridSize=(8, 8)
            )

            return clahe.apply(image)

        lab = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2LAB
        )

        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=2.5,
            tileGridSize=(8, 8)
        )

        l = clahe.apply(l)

        result = cv2.merge((l, a, b))

        return cv2.cvtColor(
            result,
            cv2.COLOR_LAB2BGR
        )

    @staticmethod
    def brightness_contrast(
        image,
        brightness=0,
        contrast=1.0
    ):
        image = PlateEnhancer.validate_image(image)

        return cv2.convertScaleAbs(
            image,
            alpha=float(contrast),
            beta=int(brightness)
        )

    # ---------------------------------------------------------
    # Upscaling
    # ---------------------------------------------------------

    @staticmethod
    def upscale(image, scale=2):
        image = PlateEnhancer.validate_image(image)

        scale = float(scale)

        if scale <= 0:
            raise ValueError("Scale must be greater than zero.")

        return cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC
        )

    # ---------------------------------------------------------
    # Additional Processing
    # ---------------------------------------------------------

    @staticmethod
    def bilateral(image):
        image = PlateEnhancer.validate_image(image)

        return cv2.bilateralFilter(
            image,
            9,
            75,
            75
        )

    @staticmethod
    def gaussian_blur(image):
        image = PlateEnhancer.validate_image(image)

        return cv2.GaussianBlur(
            image,
            (3, 3),
            0
        )

    @staticmethod
    def sharpen_strong(image):
        image = PlateEnhancer.validate_image(image)

        blurred = cv2.GaussianBlur(
            image,
            (0, 0),
            3
        )

        return cv2.addWeighted(
            image,
            1.8,
            blurred,
            -0.8,
            0
        )

    # ---------------------------------------------------------
    # Complete Enhancement Pipeline
    # ---------------------------------------------------------

    @staticmethod
    def process_all(image):
        image = PlateEnhancer.validate_image(image)

        return {
            "Original": image.copy(),
            "Grayscale": PlateEnhancer.grayscale(image),
            "CLAHE": PlateEnhancer.clahe(image),
            "Otsu": PlateEnhancer.otsu(image),
            "Adaptive Threshold": PlateEnhancer.adaptive(image),
            "Sharpen": PlateEnhancer.sharpen(image),
            "Denoise": PlateEnhancer.denoise(image),
            "Contrast": PlateEnhancer.contrast(image),
            "Bilateral": PlateEnhancer.bilateral(image),
            "Gaussian Blur": PlateEnhancer.gaussian_blur(image),
            "Strong Sharpen": PlateEnhancer.sharpen_strong(image),
            "Upscaled 2x": PlateEnhancer.upscale(image, 2),
        }

    def process(self, image):
        """
        Main interface used by dashboard.py.
        Returns a dictionary of enhanced images.
        """
        return self.process_all(image)

    # ---------------------------------------------------------
    # Save Enhanced Images
    # ---------------------------------------------------------

    def save(self, variants, folder_name="plate"):
        """
        Save all image variants to:
        output/plate_enhancements/<folder_name>/

        Returns a list of saved file paths.
        """

        if not isinstance(variants, dict):
            raise TypeError("Variants must be a dictionary.")

        safe_folder = re.sub(
            r"[^a-zA-Z0-9_-]+",
            "_",
            str(folder_name)
        ).strip("_")

        if not safe_folder:
            safe_folder = "plate"

        save_dir = self.output_dir / safe_folder
        save_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        saved_files = []

        for name, image in variants.items():
            if image is None:
                continue

            if not isinstance(image, np.ndarray):
                continue

            safe_name = re.sub(
                r"[^a-zA-Z0-9_-]+",
                "_",
                str(name)
            ).strip("_")

            if not safe_name:
                safe_name = "image"

            file_path = save_dir / f"{safe_name}.png"

            success = cv2.imwrite(
                str(file_path),
                image
            )

            if success:
                saved_files.append(str(file_path))

        return saved_files

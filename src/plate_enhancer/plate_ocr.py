
from __future__ import annotations

import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from pytesseract import Output


# ---------------------------------------------------------
# Tesseract Configuration
# ---------------------------------------------------------

def configure_tesseract():
    candidates = [
        shutil.which("tesseract"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]

    for candidate in candidates:
        if candidate and Path(candidate).exists():
            pytesseract.pytesseract.tesseract_cmd = str(candidate)
            return candidate

    raise RuntimeError(
        "Tesseract OCR was not found. "
        "Install Tesseract OCR first."
    )


# ---------------------------------------------------------
# Text Normalization
# ---------------------------------------------------------

def normalize_persian_text(text):
    replacements = {
        "ي": "ی",
        "ك": "ک",
        "ى": "ی",
        "ئ": "ی",
        "ة": "ه",
        "ۀ": "ه",
    }

    digit_map = {
        "۰": "0",
        "۱": "1",
        "۲": "2",
        "۳": "3",
        "۴": "4",
        "۵": "5",
        "۶": "6",
        "۷": "7",
        "۸": "8",
        "۹": "9",
        "٠": "0",
        "١": "1",
        "٢": "2",
        "٣": "3",
        "٤": "4",
        "٥": "5",
        "٦": "6",
        "٧": "7",
        "٨": "8",
        "٩": "9",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    for old, new in digit_map.items():
        text = text.replace(old, new)

    return text


# ---------------------------------------------------------
# Image Validation
# ---------------------------------------------------------

def validate_plate_image(image):
    if image is None:
        raise ValueError("Empty plate image.")

    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array.")

    if image.size == 0:
        raise ValueError("Plate image has no pixels.")

    return image


# ---------------------------------------------------------
# Image Preprocessing
# ---------------------------------------------------------

def preprocess_plate(image):
    image = validate_plate_image(image)

    if image.ndim == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGRA2BGR
            )

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )
    elif image.ndim == 2:
        gray = image.copy()
    else:
        raise ValueError("Unsupported image format.")

    height, width = gray.shape

    if width < 500:
        scale = 500 / max(width, 1)

        gray = cv2.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC
        )

    clahe = cv2.createCLAHE(
        clipLimit=2.5,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    blurred = cv2.GaussianBlur(
        enhanced,
        (3, 3),
        0
    )

    _, otsu = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    adaptive = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11
    )

    inverted = cv2.bitwise_not(otsu)

    sharpened = cv2.addWeighted(
        enhanced,
        1.5,
        cv2.GaussianBlur(enhanced, (0, 0), 2),
        -0.5,
        0
    )

    return {
        "Original grayscale": gray,
        "CLAHE": enhanced,
        "Otsu": otsu,
        "Adaptive threshold": adaptive,
        "Inverted Otsu": inverted,
        "Sharpened": sharpened,
    }


# ---------------------------------------------------------
# OCR Helpers
# ---------------------------------------------------------

def get_ocr_languages():
    available = pytesseract.get_languages(config="")

    if "fas" not in available:
        raise RuntimeError(
            "Persian OCR language data (fas) is missing."
        )

    if "eng" in available:
        return "fas+eng"

    return "fas"


def extract_ocr_result(image, language, psm):
    config = (
        f"--oem 3 --psm {psm} "
        "-c preserve_interword_spaces=1"
    )

    data = pytesseract.image_to_data(
        image,
        lang=language,
        config=config,
        output_type=Output.DICT
    )

    words = []
    confidences = []

    for word, confidence in zip(
        data["text"],
        data["conf"]
    ):
        word = word.strip()

        try:
            confidence = float(confidence)
        except (ValueError, TypeError):
            continue

        if word and confidence >= 0:
            words.append(word)
            confidences.append(confidence)

    raw_text = " ".join(words)

    normalized = normalize_persian_text(
        raw_text
    )

    cleaned = re.sub(
        r"[^\w]",
        "",
        normalized,
        flags=re.UNICODE
    )

    average_confidence = (
        sum(confidences) / len(confidences)
        if confidences else 0
    )

    return {
        "text": cleaned,
        "raw_text": raw_text,
        "confidence": round(
            average_confidence,
            1
        )
    }


# ---------------------------------------------------------
# Iranian License Plate OCR
# ---------------------------------------------------------

def read_iranian_plate(image):
    """
    Read an Iranian vehicle plate.

    Returns a sorted list of OCR results.
    Each result contains:
        method
        text
        raw_text
        confidence
        image
    """

    configure_tesseract()

    language = get_ocr_languages()

    variants = preprocess_plate(image)

    results = []

    psm_modes = [7, 6, 11]

    for variant_name, processed in variants.items():

        for psm in psm_modes:

            try:
                result = extract_ocr_result(
                    processed,
                    language,
                    psm
                )

                if not result["text"]:
                    continue

                results.append({
                    "method": f"{variant_name} / PSM {psm}",
                    "text": result["text"],
                    "raw_text": result["raw_text"],
                    "confidence": result["confidence"],
                    "image": processed
                })

            except pytesseract.TesseractError:
                continue

    results.sort(
        key=lambda item: item["confidence"],
        reverse=True
    )

    return results

"""OpenCV preprocessing before OCR: grayscale, denoise, simple threshold."""

from __future__ import annotations

from pathlib import Path
import numpy as np

import cv2


def preprocess_for_ocr(input_path: Path, output_path: Path) -> None:
    """
    Read a raster image, convert to grayscale, denoise, apply Otsu threshold,
    and write a BGR image compatible with PaddleOCR's image reader.
    """
    img = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if img is None:
        msg = f"Could not decode image as raster: {input_path.name}"
        raise ValueError(msg)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Denoise the grayscale image
    denoised = cv2.fastNlMeansDenoising(
        gray,
        None,
        h=10,
        templateWindowSize=7,
        searchWindowSize=21,
    )
    # Upscale image 2x to improve OCR on low‑resolution scans
    resized = cv2.resize(denoised, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LINEAR)
    # Sharpen the upscaled image
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened = cv2.filter2D(resized, -1, kernel)
    # Adaptive threshold for better contrast on uneven lighting
    adaptive = cv2.adaptiveThreshold(
        sharpened,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=31,
        C=2,
    )
    # Convert back to BGR for PaddleOCR compatibility
    bgr = cv2.cvtColor(adaptive, cv2.COLOR_GRAY2BGR)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), bgr):
        msg = f"Failed to write preprocessed image: {output_path}"
        raise ValueError(msg)

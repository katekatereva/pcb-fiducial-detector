from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import PreprocessConfig


@dataclass
class PreprocessResult:
    original: np.ndarray
    working: np.ndarray
    gray: np.ndarray
    enhanced: np.ndarray
    binary: np.ndarray
    scale: float


def _ensure_odd(value: int, minimum: int = 1) -> int:
    value = max(minimum, int(value))
    return value if value % 2 == 1 else value + 1


def resize_keep_aspect(image: np.ndarray, max_side: int | None) -> tuple[np.ndarray, float]:
    if max_side is None or max_side <= 0:
        return image.copy(), 1.0

    height, width = image.shape[:2]
    current_max = max(height, width)
    if current_max <= max_side:
        return image.copy(), 1.0

    scale = max_side / float(current_max)
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    resized = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
    return resized, scale


def _threshold_type(config: PreprocessConfig) -> int:
    if config.target_polarity not in {"bright", "dark"}:
        raise ValueError("target_polarity must be 'bright' or 'dark'")
    return cv2.THRESH_BINARY_INV if config.target_polarity == "dark" else cv2.THRESH_BINARY


def _make_binary(enhanced: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    method = config.threshold_method.lower()
    threshold_type = _threshold_type(config)

    if method == "adaptive":
        block_size = _ensure_odd(config.adaptive_block_size, minimum=3)
        return cv2.adaptiveThreshold(
            enhanced,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            threshold_type,
            block_size,
            config.adaptive_c,
        )

    if method == "otsu":
        _, binary = cv2.threshold(enhanced, 0, 255, threshold_type | cv2.THRESH_OTSU)
        return binary

    if method == "fixed":
        threshold = min(max(int(config.fixed_threshold), 0), 255)
        _, binary = cv2.threshold(enhanced, threshold, 255, threshold_type)
        return binary

    if method == "canny":
        return cv2.Canny(enhanced, config.canny_threshold1, config.canny_threshold2)

    raise ValueError("threshold_method must be one of: adaptive, otsu, fixed, canny")


def preprocess_image(image: np.ndarray, config: PreprocessConfig | None = None) -> PreprocessResult:
    config = config or PreprocessConfig()
    working, scale = resize_keep_aspect(image, config.resize_max_side)

    if working.ndim == 2:
        gray = working.copy()
    else:
        gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)

    blur_kernel = _ensure_odd(config.blur_kernel_size, minimum=1)
    blurred = cv2.GaussianBlur(gray, (blur_kernel, blur_kernel), 0)

    clahe_grid = max(1, int(config.clahe_grid_size))
    clahe = cv2.createCLAHE(
        clipLimit=max(0.1, float(config.clahe_clip_limit)),
        tileGridSize=(clahe_grid, clahe_grid),
    )
    enhanced = clahe.apply(blurred)

    binary = _make_binary(enhanced, config)

    kernel_size = max(1, int(config.morph_kernel_size))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    if config.morph_open_iterations > 0:
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=config.morph_open_iterations)
    if config.morph_close_iterations > 0:
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=config.morph_close_iterations)

    return PreprocessResult(
        original=image,
        working=working,
        gray=gray,
        enhanced=enhanced,
        binary=binary,
        scale=scale,
    )

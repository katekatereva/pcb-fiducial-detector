from __future__ import annotations

import cv2
import numpy as np

from .models import SearchArea


def _ensure_odd(value: int) -> int:
    value = max(1, int(value))
    return value if value % 2 == 1 else value + 1


def _largest_area_from_mask(
    mask: np.ndarray,
    image_size: tuple[int, int],
    margin: int,
    min_area_ratio: float,
) -> SearchArea | None:
    working_width, working_height = image_size
    kernel_size = _ensure_odd(min(max(min(working_width, working_height) // 85, 7), 25))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < min_area_ratio * float(working_width * working_height):
        return None

    x, y, width, height = cv2.boundingRect(largest)
    left = max(0, x - margin)
    top = max(0, y - margin)
    right = min(working_width, x + width + margin)
    bottom = min(working_height, y + height + margin)
    return SearchArea(x=left, y=top, width=max(0, right - left), height=max(0, bottom - top))


def estimate_board_search_area(
    working_image: np.ndarray,
    original_shape: tuple[int, int],
    scale: float,
    margin: int,
) -> SearchArea | None:
    if working_image.ndim != 3:
        return None

    original_height, original_width = original_shape[:2]
    working_height, working_width = working_image.shape[:2]
    hsv = cv2.cvtColor(working_image, cv2.COLOR_BGR2HSV)

    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    green_mask = np.where((hue >= 32) & (hue <= 95) & (saturation > 35) & (value > 35), 255, 0).astype(np.uint8)
    saturated_mask = np.where((saturation > 45) & (value > 45), 255, 0).astype(np.uint8)

    area = _largest_area_from_mask(
        green_mask,
        image_size=(working_width, working_height),
        margin=margin,
        min_area_ratio=0.015,
    )
    if area is None:
        area = _largest_area_from_mask(
            saturated_mask,
            image_size=(working_width, working_height),
            margin=margin,
            min_area_ratio=0.02,
        )
    if area is None:
        return None

    inv_scale = 1.0 / scale if abs(scale - 1.0) > 1e-12 else 1.0
    original_area = SearchArea(
        x=int(round(area.x * inv_scale)),
        y=int(round(area.y * inv_scale)),
        width=int(round(area.width * inv_scale)),
        height=int(round(area.height * inv_scale)),
    )
    return original_area.clamp(original_width, original_height)


def build_search_mask(
    original_shape: tuple[int, int],
    working_shape: tuple[int, int],
    scale: float,
    area: SearchArea | None,
    working_image: np.ndarray | None = None,
    auto_enabled: bool = True,
    margin: int = 16,
) -> tuple[np.ndarray, SearchArea, SearchArea]:
    original_height, original_width = original_shape[:2]
    working_height, working_width = working_shape[:2]

    original_area = area
    if original_area is None and auto_enabled and working_image is not None:
        original_area = estimate_board_search_area(
            working_image=working_image,
            original_shape=original_shape,
            scale=scale,
            margin=margin,
        )
    if original_area is None:
        original_area = SearchArea(0, 0, original_width, original_height)

    original_area = original_area.clamp(original_width, original_height)
    if original_area.width <= 0 or original_area.height <= 0:
        raise ValueError("Search area does not overlap the image")

    working_area = original_area.scaled(scale).clamp(working_width, working_height)
    if working_area.width <= 0 or working_area.height <= 0:
        raise ValueError("Scaled search area is empty")

    mask = np.zeros((working_height, working_width), dtype=np.uint8)
    cv2.rectangle(
        mask,
        (working_area.x, working_area.y),
        (working_area.x + working_area.width - 1, working_area.y + working_area.height - 1),
        255,
        thickness=-1,
    )
    return mask, original_area, working_area

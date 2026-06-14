from __future__ import annotations

import math

import cv2
import numpy as np

from .config import DetectorConfig
from .models import CandidateFeatures


def _safe_scale_value(value: float, scale: float) -> float:
    return float(value) / scale if abs(scale - 1.0) > 1e-12 else float(value)


def _candidate_score(candidate: CandidateFeatures, config: DetectorConfig) -> float:
    diameter_range = max(config.max_diameter - config.min_diameter, 1e-6)
    target_diameter = (config.min_diameter + config.max_diameter) / 2.0
    size_score = 1.0 - min(abs(candidate.diameter - target_diameter) / (diameter_range / 2.0), 1.0)

    circularity_score = min(max(candidate.circularity, 0.0), 1.0)
    if config.min_contrast > 0:
        contrast_score = min(candidate.contrast / (config.min_contrast * 2.0), 1.0)
    else:
        contrast_score = min(candidate.contrast / 32.0, 1.0)
    free_area_score = 1.0 - min(max(candidate.ring_foreground_ratio, 0.0), 1.0)

    return float(
        0.45 * circularity_score
        + 0.25 * contrast_score
        + 0.20 * size_score
        + 0.10 * free_area_score
    )


def _local_contrast_and_ring_fill(
    gray: np.ndarray,
    binary: np.ndarray,
    search_mask: np.ndarray,
    contour: np.ndarray,
    center: tuple[float, float],
    radius: float,
    ring_scale: float,
) -> tuple[float, float]:
    object_mask = np.zeros(gray.shape[:2], dtype=np.uint8)
    cv2.drawContours(object_mask, [contour], -1, 255, thickness=-1)

    ring_mask = np.zeros(gray.shape[:2], dtype=np.uint8)
    ring_radius = max(radius * ring_scale, radius + 3.0)
    center_px = (int(round(center[0])), int(round(center[1])))
    cv2.circle(ring_mask, center_px, int(round(ring_radius)), 255, thickness=-1)
    cv2.circle(ring_mask, center_px, int(round(radius + 1.0)), 0, thickness=-1)
    ring_mask = cv2.bitwise_and(ring_mask, search_mask)

    object_count = cv2.countNonZero(object_mask)
    ring_count = cv2.countNonZero(ring_mask)
    if object_count == 0 or ring_count == 0:
        return 0.0, 1.0

    object_mean = cv2.mean(gray, mask=object_mask)[0]
    ring_mean = cv2.mean(gray, mask=ring_mask)[0]
    contrast = abs(float(object_mean) - float(ring_mean))

    ring_foreground = cv2.countNonZero(cv2.bitwise_and(binary, binary, mask=ring_mask))
    ring_foreground_ratio = float(ring_foreground) / float(ring_count)
    return contrast, ring_foreground_ratio


def _circle_contrast_and_ring_fill(
    gray: np.ndarray,
    binary: np.ndarray,
    search_mask: np.ndarray,
    center: tuple[float, float],
    radius: float,
    ring_scale: float,
) -> tuple[float, float]:
    height, width = gray.shape[:2]
    center_x = int(round(center[0]))
    center_y = int(round(center[1]))
    object_radius = max(1.0, float(radius))
    ring_radius = max(radius * ring_scale, radius + 3.0)
    crop_radius = max(3, int(math.ceil(ring_radius)))

    left = max(0, center_x - crop_radius)
    top = max(0, center_y - crop_radius)
    right = min(width, center_x + crop_radius + 1)
    bottom = min(height, center_y + crop_radius + 1)
    if left >= right or top >= bottom:
        return 0.0, 1.0

    local_gray = gray[top:bottom, left:right]
    local_binary = binary[top:bottom, left:right]
    local_search_mask = search_mask[top:bottom, left:right]

    yy, xx = np.ogrid[top - center_y : bottom - center_y, left - center_x : right - center_x]
    distance_sq = xx * xx + yy * yy
    object_mask = distance_sq <= object_radius * object_radius
    ring_mask = (distance_sq <= ring_radius * ring_radius) & (distance_sq > (object_radius + 1.0) ** 2)
    ring_mask &= local_search_mask > 0

    object_count = int(np.count_nonzero(object_mask))
    ring_count = int(np.count_nonzero(ring_mask))
    if object_count == 0 or ring_count == 0:
        return 0.0, 1.0

    object_mean = float(local_gray[object_mask].mean())
    ring_mean = float(local_gray[ring_mask].mean())
    contrast = abs(object_mean - ring_mean)
    ring_foreground = int(np.count_nonzero(local_binary[ring_mask]))
    ring_foreground_ratio = float(ring_foreground) / float(ring_count)
    return contrast, ring_foreground_ratio


def _make_blob_detector(config: DetectorConfig, scale: float) -> cv2.SimpleBlobDetector:
    params = cv2.SimpleBlobDetector_Params()
    params.minThreshold = 10
    params.maxThreshold = 230
    params.thresholdStep = 20

    min_radius = max(1.0, config.min_diameter * scale / 2.0)
    max_radius = max(min_radius + 1.0, config.max_diameter * scale / 2.0)
    params.filterByArea = True
    params.minArea = max(2.0, math.pi * min_radius * min_radius * 0.25)
    params.maxArea = max(params.minArea + 1.0, math.pi * max_radius * max_radius * 1.8)

    params.filterByCircularity = True
    params.minCircularity = max(0.01, min(float(config.min_circularity), 0.99))
    params.filterByConvexity = False
    params.filterByInertia = False
    params.filterByColor = False
    return cv2.SimpleBlobDetector_create(params)


def extract_contour_candidates(
    binary: np.ndarray,
    gray: np.ndarray,
    search_mask: np.ndarray,
    scale: float,
    config: DetectorConfig,
) -> list[CandidateFeatures]:
    masked_binary = cv2.bitwise_and(binary, binary, mask=search_mask)
    contours, _ = cv2.findContours(masked_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates: list[CandidateFeatures] = []
    for contour in contours:
        area_working = cv2.contourArea(contour)
        if area_working <= 1.0:
            continue

        perimeter_working = cv2.arcLength(contour, closed=True)
        if perimeter_working <= 0.0:
            continue

        circularity = float((4.0 * math.pi * area_working) / (perimeter_working * perimeter_working))
        (center_x_working, center_y_working), radius_working = cv2.minEnclosingCircle(contour)

        moments = cv2.moments(contour)
        if abs(moments["m00"]) > 1e-12:
            center_x_working = float(moments["m10"] / moments["m00"])
            center_y_working = float(moments["m01"] / moments["m00"])

        contrast, ring_foreground_ratio = _local_contrast_and_ring_fill(
            gray=gray,
            binary=masked_binary,
            search_mask=search_mask,
            contour=contour,
            center=(center_x_working, center_y_working),
            radius=radius_working,
            ring_scale=config.contrast_ring_scale,
        )

        bbox_x, bbox_y, bbox_width, bbox_height = cv2.boundingRect(contour)
        radius = _safe_scale_value(radius_working, scale)
        area = area_working / (scale * scale)
        perimeter = _safe_scale_value(perimeter_working, scale)
        candidate = CandidateFeatures(
            x=_safe_scale_value(center_x_working, scale),
            y=_safe_scale_value(center_y_working, scale),
            radius=radius,
            diameter=2.0 * radius,
            area=float(area),
            perimeter=perimeter,
            circularity=circularity,
            contrast=float(contrast),
            ring_foreground_ratio=float(ring_foreground_ratio),
            score=0.0,
            bbox=(
                _safe_scale_value(bbox_x, scale),
                _safe_scale_value(bbox_y, scale),
                _safe_scale_value(bbox_width, scale),
                _safe_scale_value(bbox_height, scale),
            ),
        )
        candidate.score = _candidate_score(candidate, config)
        candidates.append(candidate)

    return candidates


def extract_blob_candidates(
    binary: np.ndarray,
    gray: np.ndarray,
    search_mask: np.ndarray,
    scale: float,
    config: DetectorConfig,
) -> list[CandidateFeatures]:
    detector = _make_blob_detector(config=config, scale=scale)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    keypoints = detector.detect(blurred)

    candidates: list[CandidateFeatures] = []
    height, width = gray.shape[:2]
    for keypoint in keypoints:
        center_x_working, center_y_working = keypoint.pt
        pixel_x = min(max(int(round(center_x_working)), 0), width - 1)
        pixel_y = min(max(int(round(center_y_working)), 0), height - 1)
        if search_mask[pixel_y, pixel_x] == 0:
            continue

        radius_working = max(1.0, float(keypoint.size) / 2.0)
        contrast, ring_foreground_ratio = _circle_contrast_and_ring_fill(
            gray=gray,
            binary=binary,
            search_mask=search_mask,
            center=(center_x_working, center_y_working),
            radius=radius_working,
            ring_scale=config.contrast_ring_scale,
        )

        radius = _safe_scale_value(radius_working, scale)
        diameter = 2.0 * radius
        area = math.pi * radius * radius
        perimeter = 2.0 * math.pi * radius
        bbox_size = diameter
        candidate = CandidateFeatures(
            x=_safe_scale_value(center_x_working, scale),
            y=_safe_scale_value(center_y_working, scale),
            radius=radius,
            diameter=diameter,
            area=float(area),
            perimeter=float(perimeter),
            circularity=1.0,
            contrast=float(contrast),
            ring_foreground_ratio=float(ring_foreground_ratio),
            score=0.0,
            bbox=(
                _safe_scale_value(center_x_working - radius_working, scale),
                _safe_scale_value(center_y_working - radius_working, scale),
                bbox_size,
                bbox_size,
            ),
            source="blob",
        )
        candidate.score = _candidate_score(candidate, config)
        candidates.append(candidate)

    return candidates


def extract_color_pad_candidates(
    image: np.ndarray,
    binary: np.ndarray,
    gray: np.ndarray,
    search_mask: np.ndarray,
    scale: float,
    config: DetectorConfig,
) -> list[CandidateFeatures]:
    if image.ndim != 3:
        return []

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    masks = [
        np.where((hue >= 15) & (hue <= 45) & (saturation >= 45) & (value >= 80), 255, 0).astype(np.uint8),
        np.where((saturation <= 60) & (value >= 150), 255, 0).astype(np.uint8),
    ]

    candidates: list[CandidateFeatures] = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for mask_index, mask in enumerate(masks):
        mask = cv2.bitwise_and(mask, search_mask)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area_working = cv2.contourArea(contour)
            if area_working <= 2.0:
                continue

            perimeter_working = cv2.arcLength(contour, closed=True)
            if perimeter_working <= 0.0:
                continue

            circularity = float((4.0 * math.pi * area_working) / (perimeter_working * perimeter_working))
            if circularity < 0.35:
                continue

            (center_x_working, center_y_working), radius_working = cv2.minEnclosingCircle(contour)
            radius = _safe_scale_value(radius_working, scale)
            diameter = 2.0 * radius
            if diameter < config.min_diameter or diameter > config.max_diameter:
                continue

            contrast, ring_foreground_ratio = _circle_contrast_and_ring_fill(
                gray=gray,
                binary=binary,
                search_mask=search_mask,
                center=(center_x_working, center_y_working),
                radius=radius_working,
                ring_scale=config.contrast_ring_scale,
            )

            bbox_x, bbox_y, bbox_width, bbox_height = cv2.boundingRect(contour)
            candidate = CandidateFeatures(
                x=_safe_scale_value(center_x_working, scale),
                y=_safe_scale_value(center_y_working, scale),
                radius=radius,
                diameter=diameter,
                area=float(area_working / (scale * scale)),
                perimeter=_safe_scale_value(perimeter_working, scale),
                circularity=circularity,
                contrast=float(contrast),
                ring_foreground_ratio=float(ring_foreground_ratio),
                score=0.0,
                bbox=(
                    _safe_scale_value(bbox_x, scale),
                    _safe_scale_value(bbox_y, scale),
                    _safe_scale_value(bbox_width, scale),
                    _safe_scale_value(bbox_height, scale),
                ),
                source="color_pad",
            )
            candidate.score = _candidate_score(candidate, config) + (0.15 if mask_index == 0 else 0.0)
            candidates.append(candidate)

    return candidates

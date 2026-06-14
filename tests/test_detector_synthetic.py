from __future__ import annotations

import cv2
import numpy as np

from fiducial_detector import DetectionStatus, DetectorConfig, FiducialDetector, PreprocessConfig, SearchArea


def make_synthetic_board() -> tuple[np.ndarray, list[tuple[float, float]]]:
    image = np.full((420, 640, 3), (22, 22, 22), dtype=np.uint8)

    cv2.rectangle(image, (80, 60), (580, 360), (35, 130, 45), thickness=-1)
    cv2.rectangle(image, (80, 60), (580, 360), (20, 80, 30), thickness=3)

    fiducials = [(130.0, 110.0), (530.0, 310.0)]
    for center in fiducials:
        cv2.circle(image, (int(center[0]), int(center[1])), 13, (245, 245, 245), thickness=-1)
        cv2.circle(image, (int(center[0]), int(center[1])), 15, (20, 90, 30), thickness=2)

    # Small bright objects verify that size filtering is active.
    for center in [(220, 120), (260, 260), (420, 190)]:
        cv2.circle(image, center, 3, (245, 245, 245), thickness=-1)

    return image, fiducials


def synthetic_config(**overrides) -> DetectorConfig:
    preprocessing = PreprocessConfig(
        resize_max_side=None,
        threshold_method="fixed",
        target_polarity="bright",
        fixed_threshold=180,
        blur_kernel_size=3,
        morph_kernel_size=3,
    )
    config = DetectorConfig(
        preprocessing=preprocessing,
        min_diameter=20,
        max_diameter=34,
        min_circularity=0.75,
        min_contrast=30,
        expected_count=2,
        max_candidates=10,
        nms_distance=20,
        search_area_margin=8,
    )
    for name, value in overrides.items():
        setattr(config, name, value)
    return config


def nearest_distance(point: tuple[float, float], expected: list[tuple[float, float]]) -> float:
    return min(float(np.hypot(point[0] - x, point[1] - y)) for x, y in expected)


def test_detector_finds_two_fiducials_on_synthetic_board() -> None:
    image, expected_points = make_synthetic_board()
    detector = FiducialDetector(synthetic_config())

    run = detector.detect_image(image, image_path="synthetic.png")
    result = run.result

    assert result.status == DetectionStatus.SUCCESS
    assert result.count == 2
    assert result.total_candidates >= 2
    assert result.filtered_candidates == 2
    assert result.search_area is not None
    assert result.search_area.x > 0
    assert result.search_area.contains(*expected_points[0])
    assert result.search_area.contains(*expected_points[1])

    detected_points = [(mark.x, mark.y) for mark in result.marks]
    assert all(nearest_distance(point, expected_points) <= 2.5 for point in detected_points)
    assert all(mark.circularity >= 0.75 for mark in result.marks)
    assert all(mark.contrast >= 30 for mark in result.marks)


def test_detector_reports_not_found_when_roi_excludes_fiducials() -> None:
    image, _ = make_synthetic_board()
    config = synthetic_config(search_area=SearchArea(300, 160, 120, 90), auto_search_area=False)
    detector = FiducialDetector(config)

    result = detector.detect_image(image).result

    assert result.status == DetectionStatus.NOT_FOUND
    assert result.count == 0


def test_detector_reports_insufficient_marks_when_expected_count_is_higher() -> None:
    image, _ = make_synthetic_board()
    config = synthetic_config(expected_count=3)
    detector = FiducialDetector(config)

    result = detector.detect_image(image).result

    assert result.status == DetectionStatus.INSUFFICIENT_MARKS
    assert result.count == 2


def test_detector_reports_processing_error_for_invalid_search_area() -> None:
    image, _ = make_synthetic_board()
    config = synthetic_config(search_area=SearchArea(900, 900, 50, 50), auto_search_area=False)
    detector = FiducialDetector(config)

    result = detector.detect_image(image).result

    assert result.status == DetectionStatus.PROCESSING_ERROR
    assert "Search area" in result.message

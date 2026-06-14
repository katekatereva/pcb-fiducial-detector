from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

try:
    from preprocess import PreprocessConfig, PreprocessResult, load_image, preprocess_image, save_image
except ImportError:
    from .preprocess import PreprocessConfig, PreprocessResult, load_image, preprocess_image, save_image


@dataclass
class DetectionConfig:
    min_radius: int = 4
    max_radius: int = 80
    hough_dp: float = 1.2
    hough_min_dist: int = 24
    hough_param1: int = 120
    hough_param2: int = 16
    contour_area_min: float = 35.0
    contour_circularity_min: float = 0.65
    nms_distance: float = 14.0
    max_candidates: int = 32


@dataclass
class Fiducial:
    x: float
    y: float
    radius: float
    score: float
    source: str


def _detect_hough(enhanced: np.ndarray, config: DetectionConfig) -> list[Fiducial]:
    circles = cv2.HoughCircles(
        enhanced,
        cv2.HOUGH_GRADIENT,
        dp=config.hough_dp,
        minDist=config.hough_min_dist,
        param1=config.hough_param1,
        param2=config.hough_param2,
        minRadius=config.min_radius,
        maxRadius=config.max_radius,
    )

    if circles is None:
        return []

    detections: list[Fiducial] = []
    for circle in np.squeeze(circles, axis=0):
        x, y, radius = circle.tolist()
        detections.append(Fiducial(x=float(x), y=float(y), radius=float(radius), score=1.0, source="hough"))
    return detections


def _detect_contours(binary: np.ndarray, config: DetectionConfig) -> list[Fiducial]:
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detections: list[Fiducial] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < config.contour_area_min:
            continue

        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue

        circularity = (4 * np.pi * area) / (perimeter * perimeter)
        if circularity < config.contour_circularity_min:
            continue

        (x, y), radius = cv2.minEnclosingCircle(contour)
        if radius < config.min_radius or radius > config.max_radius:
            continue

        detections.append(
            Fiducial(
                x=float(x),
                y=float(y),
                radius=float(radius),
                score=float(circularity),
                source="contour",
            )
        )

    return detections


def _nms_by_distance(candidates: list[Fiducial], min_distance: float, max_candidates: int) -> list[Fiducial]:
    if not candidates:
        return []

    ordered = sorted(candidates, key=lambda item: item.score, reverse=True)
    selected: list[Fiducial] = []

    for candidate in ordered:
        if all(np.hypot(candidate.x - kept.x, candidate.y - kept.y) >= min_distance for kept in selected):
            selected.append(candidate)
        if len(selected) >= max_candidates:
            break

    return selected


def _rescale_detections(detections: list[Fiducial], scale: float) -> list[Fiducial]:
    if abs(scale - 1.0) < 1e-12:
        return detections

    inv = 1.0 / scale
    rescaled = [
        Fiducial(
            x=item.x * inv,
            y=item.y * inv,
            radius=item.radius * inv,
            score=item.score,
            source=item.source,
        )
        for item in detections
    ]
    return rescaled


def detect_fiducials(
    image: np.ndarray,
    detection_config: DetectionConfig | None = None,
    preprocess_config: PreprocessConfig | None = None,
) -> tuple[list[Fiducial], PreprocessResult]:
    detection_config = detection_config or DetectionConfig()
    preprocess_config = preprocess_config or PreprocessConfig()

    prep = preprocess_image(image, preprocess_config)

    hough = _detect_hough(prep.enhanced, detection_config)
    contour = _detect_contours(prep.binary, detection_config)
    merged = _nms_by_distance(
        candidates=hough + contour,
        min_distance=detection_config.nms_distance,
        max_candidates=detection_config.max_candidates,
    )
    detections = _rescale_detections(merged, prep.scale)
    return detections, prep


def draw_detections(image: np.ndarray, detections: list[Fiducial]) -> np.ndarray:
    canvas = image.copy()
    for idx, det in enumerate(detections, start=1):
        center = (int(round(det.x)), int(round(det.y)))
        radius = max(1, int(round(det.radius)))
        cv2.circle(canvas, center, radius, (0, 255, 0), 2)
        cv2.circle(canvas, center, 2, (0, 0, 255), -1)
        label = f"{idx}:{det.score:.2f}"
        cv2.putText(
            canvas,
            label,
            (center[0] + 4, center[1] - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 120, 0),
            1,
            cv2.LINE_AA,
        )
    return canvas


def save_detections_json(path: str | Path, detections: list[Fiducial], image_path: str | Path | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "image": str(image_path) if image_path is not None else None,
        "count": len(detections),
        "detections": [asdict(item) for item in detections],
        "points": [[item.x, item.y] for item in detections],
    }

    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def show_debug_plot(prep: PreprocessResult, annotated: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(cv2.cvtColor(prep.original, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(prep.binary, cmap="gray")
    axes[1].set_title("Binary Mask")
    axes[1].axis("off")

    axes[2].imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    axes[2].set_title("Detected Fiducials")
    axes[2].axis("off")

    fig.tight_layout()
    plt.show()
    plt.close(fig)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Детекция реперных меток на изображении платы")
    parser.add_argument("--input", required=True, help="Путь к изображению платы")
    parser.add_argument(
        "--output-image",
        default="outputs/detections/annotated.png",
        help="Путь для сохранения картинки с детекциями",
    )
    parser.add_argument(
        "--output-json",
        default="outputs/detections/detections.json",
        help="Путь для сохранения json результатов",
    )
    parser.add_argument("--show", action="store_true", help="Показать окно визуализации")
    parser.add_argument("--min-radius", type=int, default=4, help="Минимальный радиус окружности")
    parser.add_argument("--max-radius", type=int, default=80, help="Максимальный радиус окружности")
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    image = load_image(args.input)
    detection_config = DetectionConfig(min_radius=args.min_radius, max_radius=args.max_radius)
    detections, prep = detect_fiducials(image, detection_config=detection_config)

    annotated = draw_detections(prep.original, detections)
    save_image(args.output_image, annotated)
    save_detections_json(args.output_json, detections, image_path=args.input)

    print(f"Найдено меток: {len(detections)}")
    print(f"Аннотированное изображение: {args.output_image}")
    print(f"JSON результатов: {args.output_json}")

    if args.show:
        show_debug_plot(prep, annotated)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

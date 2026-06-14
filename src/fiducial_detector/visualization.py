from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .models import DetectionResult, DetectionStatus
from .preprocessing import PreprocessResult


def _status_color(status: DetectionStatus) -> tuple[int, int, int]:
    if status == DetectionStatus.SUCCESS:
        return (0, 180, 0)
    if status == DetectionStatus.PROCESSING_ERROR:
        return (0, 0, 220)
    return (0, 165, 255)


def draw_detection_result(
    image: np.ndarray,
    result: DetectionResult,
    draw_candidates: bool = False,
) -> np.ndarray:
    canvas = image.copy()

    if result.search_area is not None:
        area = result.search_area
        cv2.rectangle(
            canvas,
            (area.x, area.y),
            (area.x + area.width - 1, area.y + area.height - 1),
            (255, 180, 0),
            2,
        )

    if draw_candidates:
        for candidate in result.candidates:
            center = (int(round(candidate.x)), int(round(candidate.y)))
            radius = max(1, int(round(candidate.radius)))
            color = (180, 180, 180) if candidate.rejection_reasons else (0, 220, 220)
            cv2.circle(canvas, center, radius, color, 1)

    for index, mark in enumerate(result.marks, start=1):
        center = (int(round(mark.x)), int(round(mark.y)))
        radius = max(2, int(round(mark.radius)))
        cv2.circle(canvas, center, radius, (0, 255, 0), 2)
        cv2.circle(canvas, center, 3, (0, 0, 255), thickness=-1)
        cv2.putText(
            canvas,
            f"F{index}",
            (center[0] + 6, center[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        canvas,
        f"{result.status.value}: {result.count}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        _status_color(result.status),
        2,
        cv2.LINE_AA,
    )
    return canvas


def save_debug_figure(
    path: str | Path,
    preprocess: PreprocessResult,
    annotated: np.ndarray,
    result: DetectionResult,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].imshow(cv2.cvtColor(preprocess.working, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("Input")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(preprocess.enhanced, cmap="gray")
    axes[0, 1].set_title("Enhanced grayscale")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(preprocess.binary, cmap="gray")
    axes[1, 0].set_title("Binary / edges")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    axes[1, 1].set_title(f"Result: {result.status.value}")
    axes[1, 1].axis("off")

    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def show_debug_figure(preprocess: PreprocessResult, annotated: np.ndarray, result: DetectionResult) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(cv2.cvtColor(preprocess.working, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Input")
    axes[0].axis("off")

    axes[1].imshow(preprocess.binary, cmap="gray")
    axes[1].set_title("Binary / edges")
    axes[1].axis("off")

    axes[2].imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    axes[2].set_title(f"Result: {result.status.value}")
    axes[2].axis("off")

    fig.tight_layout()
    plt.show()
    plt.close(fig)

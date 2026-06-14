from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class ImageMetrics:
    image: str
    true_positive: int
    false_positive: int
    false_negative: int
    precision: float
    recall: float
    f1: float
    mean_error: float | None


@dataclass
class EvaluationReport:
    images_evaluated: int
    true_positive: int
    false_positive: int
    false_negative: int
    precision: float
    recall: float
    f1: float
    mean_error: float | None
    max_distance: float
    per_image: list[ImageMetrics]

    def to_dict(self) -> dict[str, Any]:
        return {
            "images_evaluated": self.images_evaluated,
            "true_positive": self.true_positive,
            "false_positive": self.false_positive,
            "false_negative": self.false_negative,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "mean_error": self.mean_error,
            "max_distance": self.max_distance,
            "per_image": [asdict(item) for item in self.per_image],
        }


def points_array(raw_points: Any) -> np.ndarray:
    if raw_points is None:
        return np.empty((0, 2), dtype=np.float32)
    if isinstance(raw_points, np.ndarray):
        points = raw_points.astype(np.float32)
    else:
        parsed: list[list[float]] = []
        for item in raw_points:
            if isinstance(item, dict):
                if "x" in item and "y" in item:
                    parsed.append([float(item["x"]), float(item["y"])])
                elif "center" in item and len(item["center"]) == 2:
                    parsed.append([float(item["center"][0]), float(item["center"][1])])
                else:
                    raise ValueError("Point dictionaries must contain x/y or center")
            else:
                if len(item) != 2:
                    raise ValueError("Point must have format [x, y]")
                parsed.append([float(item[0]), float(item[1])])
        points = np.asarray(parsed, dtype=np.float32)

    if points.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Expected points array with shape (N, 2)")
    return points


def load_detection_points(path: str | Path) -> np.ndarray:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        if "points" in payload:
            return points_array(payload["points"])
        if "marks" in payload:
            return points_array(payload["marks"])
        if "detections" in payload:
            return points_array(payload["detections"])
    if isinstance(payload, list):
        return points_array(payload)
    return np.empty((0, 2), dtype=np.float32)


def load_reference_index(path: str | Path) -> dict[str, np.ndarray]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))

    if isinstance(payload, dict) and "images" in payload:
        entries = payload["images"]
    elif isinstance(payload, list):
        entries = payload
    elif isinstance(payload, dict):
        return {str(name): points_array(points) for name, points in payload.items()}
    else:
        raise ValueError("Unsupported reference annotation format")

    index: dict[str, np.ndarray] = {}
    for entry in entries:
        image = entry.get("image")
        if not image:
            continue
        raw_points = entry.get("fiducials", entry.get("points", []))
        index[str(image)] = points_array(raw_points)
    return index


def greedy_match(predicted: np.ndarray, target: np.ndarray, max_distance: float) -> list[tuple[int, int, float]]:
    predicted = points_array(predicted)
    target = points_array(target)
    if predicted.shape[0] == 0 or target.shape[0] == 0:
        return []

    distances = np.linalg.norm(predicted[:, None, :] - target[None, :, :], axis=2)
    rows, cols = np.where(distances <= max_distance)
    candidates = sorted(
        ((int(row), int(col), float(distances[row, col])) for row, col in zip(rows, cols)),
        key=lambda item: item[2],
    )

    used_predicted: set[int] = set()
    used_target: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for pred_idx, target_idx, distance in candidates:
        if pred_idx in used_predicted or target_idx in used_target:
            continue
        used_predicted.add(pred_idx)
        used_target.add(target_idx)
        matches.append((pred_idx, target_idx, distance))
    return matches


def evaluate_points(
    image: str,
    predicted: np.ndarray,
    target: np.ndarray,
    max_distance: float,
) -> ImageMetrics:
    predicted = points_array(predicted)
    target = points_array(target)
    matches = greedy_match(predicted, target, max_distance=max_distance)

    true_positive = len(matches)
    false_positive = max(0, predicted.shape[0] - true_positive)
    false_negative = max(0, target.shape[0] - true_positive)
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive > 0 else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    mean_error = float(np.mean([distance for _, _, distance in matches])) if matches else None

    return ImageMetrics(
        image=image,
        true_positive=true_positive,
        false_positive=false_positive,
        false_negative=false_negative,
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        mean_error=mean_error,
    )


def evaluate_detection_dir(
    reference_path: str | Path,
    detections_dir: str | Path,
    max_distance: float = 10.0,
) -> EvaluationReport:
    reference = load_reference_index(reference_path)
    detections_dir = Path(detections_dir)

    per_image: list[ImageMetrics] = []
    for image_name, target_points in reference.items():
        stem = Path(image_name).stem
        detection_path = detections_dir / f"{stem}.json"
        predicted_points = load_detection_points(detection_path) if detection_path.exists() else points_array([])
        per_image.append(
            evaluate_points(
                image=image_name,
                predicted=predicted_points,
                target=target_points,
                max_distance=max_distance,
            )
        )

    true_positive = sum(item.true_positive for item in per_image)
    false_positive = sum(item.false_positive for item in per_image)
    false_negative = sum(item.false_negative for item in per_image)
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive > 0 else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    errors = [item.mean_error for item in per_image if item.mean_error is not None]

    return EvaluationReport(
        images_evaluated=len(per_image),
        true_positive=true_positive,
        false_positive=false_positive,
        false_negative=false_negative,
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        mean_error=float(np.mean(errors)) if errors else None,
        max_distance=float(max_distance),
        per_image=per_image,
    )


def save_evaluation_report(path: str | Path, report: EvaluationReport) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path

    
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    from detect_fiducials import DetectionConfig, detect_fiducials, load_image, save_detections_json
except ImportError:
    from .detect_fiducials import DetectionConfig, detect_fiducials, load_image, save_detections_json


@dataclass
class ImageMetrics:
    image: str
    true_positive: int
    false_positive: int
    false_negative: int
    precision: float
    recall: float
    f1: float
    mean_localization_error: float | None


def _to_points_array(raw_points: list | np.ndarray) -> np.ndarray:
    if isinstance(raw_points, np.ndarray):
        points = raw_points.astype(np.float32)
    else:
        parsed: list[list[float]] = []
        for item in raw_points:
            if isinstance(item, dict):
                if "x" in item and "y" in item:
                    parsed.append([float(item["x"]), float(item["y"])])
                else:
                    raise ValueError("Точки-словари должны содержать x и y")
            else:
                if len(item) != 2:
                    raise ValueError("Точка должна иметь формат [x, y]")
                parsed.append([float(item[0]), float(item[1])])
        points = np.asarray(parsed, dtype=np.float32)

    if points.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Ожидается массив формы (N, 2)")
    return points


def load_points_json(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        return np.empty((0, 2), dtype=np.float32)

    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        if "points" in payload:
            raw = payload["points"]
        elif "fiducials" in payload:
            raw = payload["fiducials"]
        elif "detections" in payload:
            raw = payload["detections"]
        else:
            raw = []
    elif isinstance(payload, list):
        raw = payload
    else:
        raw = []
    return _to_points_array(raw)


def load_annotations_index(path: str | Path) -> dict[str, np.ndarray]:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))

    index: dict[str, np.ndarray] = {}
    if isinstance(payload, dict) and "images" in payload:
        entries = payload["images"]
    elif isinstance(payload, list):
        entries = payload
    else:
        raise ValueError("Ожидается список или словарь с ключом 'images'")

    for item in entries:
        image_name = item.get("image")
        if not image_name:
            continue
        fiducials = item.get("fiducials", [])
        index[image_name] = _to_points_array(fiducials)

    return index


def greedy_match_points(predicted: np.ndarray, target: np.ndarray, max_distance: float) -> list[tuple[int, int, float]]:
    predicted = _to_points_array(predicted)
    target = _to_points_array(target)

    if predicted.shape[0] == 0 or target.shape[0] == 0:
        return []

    dists = np.linalg.norm(predicted[:, None, :] - target[None, :, :], axis=2)
    candidates: list[tuple[int, int, float]] = []
    rows, cols = np.where(dists <= max_distance)
    for i, j in zip(rows.tolist(), cols.tolist()):
        candidates.append((i, j, float(dists[i, j])))
    candidates.sort(key=lambda pair: pair[2])

    used_pred: set[int] = set()
    used_tgt: set[int] = set()
    matches: list[tuple[int, int, float]] = []

    for pred_idx, tgt_idx, dist in candidates:
        if pred_idx in used_pred or tgt_idx in used_tgt:
            continue
        used_pred.add(pred_idx)
        used_tgt.add(tgt_idx)
        matches.append((pred_idx, tgt_idx, dist))

    return matches


def evaluate_image(image_name: str, predicted: np.ndarray, target: np.ndarray, max_distance: float) -> ImageMetrics:
    predicted = _to_points_array(predicted)
    target = _to_points_array(target)
    matches = greedy_match_points(predicted, target, max_distance=max_distance)

    tp = len(matches)
    fp = max(0, predicted.shape[0] - tp)
    fn = max(0, target.shape[0] - tp)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)

    if matches:
        mean_error: float | None = float(np.mean([dist for _, _, dist in matches]))
    else:
        mean_error = None

    return ImageMetrics(
        image=image_name,
        true_positive=tp,
        false_positive=fp,
        false_negative=fn,
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        mean_localization_error=mean_error,
    )


def evaluate_dataset(
    annotations_path: str | Path,
    detections_dir: str | Path,
    max_distance: float,
) -> tuple[dict, list[ImageMetrics]]:
    annotations = load_annotations_index(annotations_path)
    detections_dir = Path(detections_dir)

    per_image: list[ImageMetrics] = []
    for image_name, target_points in annotations.items():
        stem = Path(image_name).stem
        detection_file = detections_dir / f"{stem}.json"
        predicted_points = load_points_json(detection_file)
        metrics = evaluate_image(
            image_name=image_name,
            predicted=predicted_points,
            target=target_points,
            max_distance=max_distance,
        )
        per_image.append(metrics)

    tp_sum = sum(item.true_positive for item in per_image)
    fp_sum = sum(item.false_positive for item in per_image)
    fn_sum = sum(item.false_negative for item in per_image)

    precision = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) > 0 else 0.0
    recall = tp_sum / (tp_sum + fn_sum) if (tp_sum + fn_sum) > 0 else 0.0
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)

    errors = [item.mean_localization_error for item in per_image if item.mean_localization_error is not None]
    summary = {
        "images_evaluated": len(per_image),
        "true_positive": tp_sum,
        "false_positive": fp_sum,
        "false_negative": fn_sum,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "mean_localization_error": float(np.mean(errors)) if errors else None,
        "max_distance": float(max_distance),
    }
    return summary, per_image


def plot_summary_metrics(summary: dict, save_path: str | Path) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    names = ["precision", "recall", "f1"]
    values = [summary["precision"], summary["recall"], summary["f1"]]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(names, values)
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Detection Metrics")
    ax.set_ylabel("Score")

    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2.0, value + 0.02, f"{value:.3f}", ha="center", va="bottom")

    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_detection_batch(
    images_dir: str | Path,
    detections_dir: str | Path,
    detection_config: DetectionConfig | None = None,
) -> int:
    images_dir = Path(images_dir)
    detections_dir = Path(detections_dir)
    detections_dir.mkdir(parents=True, exist_ok=True)

    if not images_dir.exists():
        raise FileNotFoundError(f"Папка изображений не найдена: {images_dir}")

    image_paths = sorted(
        [
            path
            for path in images_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        ]
    )
    if not image_paths:
        return 0

    count = 0
    for image_path in image_paths:
        image = load_image(image_path)
        detections, _ = detect_fiducials(image, detection_config=detection_config)
        output_json = detections_dir / f"{image_path.stem}.json"
        save_detections_json(output_json, detections, image_path=image_path)
        count += 1

    return count


def save_report(path: str | Path, summary: dict, per_image: list[ImageMetrics]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": summary,
        "per_image": [asdict(item) for item in per_image],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Оценка качества детекции реперных меток")
    parser.add_argument("--annotations", required=True, help="JSON файл с эталонной разметкой")
    parser.add_argument(
        "--detections-dir",
        default="outputs/detections_json",
        help="Папка с JSON-детекциями (один файл на изображение)",
    )
    parser.add_argument("--max-distance", type=float, default=10.0, help="Порог совпадения точек в пикселях")
    parser.add_argument(
        "--run-detection",
        action="store_true",
        help="Перед оценкой запустить детекцию на всем images-dir",
    )
    parser.add_argument(
        "--images-dir",
        default="data/raw",
        help="Папка с изображениями для пакетной детекции (--run-detection)",
    )
    parser.add_argument(
        "--plot-path",
        default="outputs/evaluation/metrics.png",
        help="Путь сохранения графика метрик",
    )
    parser.add_argument(
        "--report-path",
        default="outputs/evaluation/report.json",
        help="Путь сохранения JSON-отчета",
    )
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    if args.run_detection:
        processed = run_detection_batch(args.images_dir, args.detections_dir)
        print(f"Пакетная детекция выполнена для изображений: {processed}")

    summary, per_image = evaluate_dataset(
        annotations_path=args.annotations,
        detections_dir=args.detections_dir,
        max_distance=args.max_distance,
    )

    save_report(args.report_path, summary, per_image)
    plot_summary_metrics(summary, args.plot_path)

    print("Сводка по метрикам:")
    for key, value in summary.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    print(f"JSON-отчет сохранен: {args.report_path}")
    print(f"График метрик сохранен: {args.plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

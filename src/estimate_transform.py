from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class TransformResult:
    matrix: np.ndarray
    inliers: np.ndarray
    method: str
    rms_error: float


def _as_points_array(points: np.ndarray | list[list[float]] | list[dict]) -> np.ndarray:
    if isinstance(points, np.ndarray):
        result = points.astype(np.float32)
    else:
        parsed: list[list[float]] = []
        for item in points:
            if isinstance(item, dict):
                if "x" in item and "y" in item:
                    parsed.append([float(item["x"]), float(item["y"])])
                elif "center" in item and len(item["center"]) == 2:
                    parsed.append([float(item["center"][0]), float(item["center"][1])])
                else:
                    raise ValueError("Не удалось извлечь точку из словаря")
            else:
                if len(item) != 2:
                    raise ValueError("Каждая точка должна иметь вид [x, y]")
                parsed.append([float(item[0]), float(item[1])])
        result = np.asarray(parsed, dtype=np.float32)

    if result.ndim != 2 or result.shape[1] != 2:
        raise ValueError("Ожидается массив формы (N, 2)")
    return result


def load_points_json(path: str | Path) -> np.ndarray:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))

    if isinstance(payload, dict):
        if "points" in payload:
            raw = payload["points"]
        elif "fiducials" in payload:
            raw = payload["fiducials"]
        elif "detections" in payload:
            raw = payload["detections"]
        else:
            raise ValueError(f"Формат файла не распознан: {path}")
    elif isinstance(payload, list):
        raw = payload
    else:
        raise ValueError(f"Формат файла не поддерживается: {path}")

    return _as_points_array(raw)


def apply_transform(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    points = _as_points_array(points)
    if matrix.shape == (2, 3):
        transformed = cv2.transform(points.reshape(-1, 1, 2), matrix).reshape(-1, 2)
        return transformed
    if matrix.shape == (3, 3):
        transformed = cv2.perspectiveTransform(points.reshape(-1, 1, 2), matrix).reshape(-1, 2)
        return transformed
    raise ValueError("Матрица должна иметь размер 2x3 или 3x3")


def _estimate_affine(
    src_points: np.ndarray,
    dst_points: np.ndarray,
    ransac_reproj_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    matrix, inliers = cv2.estimateAffinePartial2D(
        src_points,
        dst_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_reproj_threshold,
    )
    if matrix is None:
        raise RuntimeError("Не удалось оценить affine-преобразование")
    if inliers is None:
        inliers = np.ones((src_points.shape[0], 1), dtype=np.uint8)
    return matrix, inliers.reshape(-1).astype(bool)


def _estimate_homography(
    src_points: np.ndarray,
    dst_points: np.ndarray,
    ransac_reproj_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    matrix, inliers = cv2.findHomography(
        src_points,
        dst_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_reproj_threshold,
    )
    if matrix is None:
        raise RuntimeError("Не удалось оценить homography-преобразование")
    if inliers is None:
        inliers = np.ones((src_points.shape[0], 1), dtype=np.uint8)
    return matrix, inliers.reshape(-1).astype(bool)


def estimate_transform(
    src_points: np.ndarray | list[list[float]] | list[dict],
    dst_points: np.ndarray | list[list[float]] | list[dict],
    method: str = "affine",
    ransac_reproj_threshold: float = 3.0,
) -> TransformResult:
    src = _as_points_array(src_points)
    dst = _as_points_array(dst_points)

    if src.shape[0] != dst.shape[0]:
        raise ValueError("Количество исходных и целевых точек должно совпадать")
    if src.shape[0] < 2:
        raise ValueError("Для оценки преобразования нужно минимум 2 точки")

    normalized_method = method.lower()
    if normalized_method == "homography":
        if src.shape[0] < 4:
            raise ValueError("Для homography нужно минимум 4 точки")
        matrix, inliers = _estimate_homography(src, dst, ransac_reproj_threshold)
    elif normalized_method == "affine":
        matrix, inliers = _estimate_affine(src, dst, ransac_reproj_threshold)
    else:
        raise ValueError("method должен быть 'affine' или 'homography'")

    projected = apply_transform(src, matrix)
    errors = np.linalg.norm(projected - dst, axis=1)
    if np.any(inliers):
        rms = float(np.sqrt(np.mean(np.square(errors[inliers]))))
    else:
        rms = float(np.sqrt(np.mean(np.square(errors))))

    return TransformResult(matrix=matrix, inliers=inliers, method=normalized_method, rms_error=rms)


def save_matrix(path: str | Path, matrix: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, matrix)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Оценка геометрического преобразования между наборами меток")
    parser.add_argument("--detected", required=True, help="JSON с детектированными точками")
    parser.add_argument("--reference", required=True, help="JSON с эталонными точками")
    parser.add_argument(
        "--method",
        default="affine",
        choices=["affine", "homography"],
        help="Тип оцениваемого преобразования",
    )
    parser.add_argument(
        "--ransac-threshold",
        type=float,
        default=3.0,
        help="Порог RANSAC по репроекционной ошибке",
    )
    parser.add_argument(
        "--output-matrix",
        default="outputs/transform/matrix.npy",
        help="Куда сохранить матрицу преобразования (*.npy)",
    )
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    detected = load_points_json(args.detected)
    reference = load_points_json(args.reference)
    result = estimate_transform(
        src_points=detected,
        dst_points=reference,
        method=args.method,
        ransac_reproj_threshold=args.ransac_threshold,
    )
    save_matrix(args.output_matrix, result.matrix)

    print(f"Метод: {result.method}")
    print(f"RMS ошибка репроекции: {result.rms_error:.4f}")
    print(f"Inliers: {int(result.inliers.sum())} / {len(result.inliers)}")
    print(f"Матрица сохранена: {args.output_matrix}")
    print("Матрица:")
    print(result.matrix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

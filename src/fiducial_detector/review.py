from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import cv2

from .batch import BatchSummary
from .io import SUPPORTED_IMAGE_SUFFIXES, load_image, save_image


REVIEW_FIELDS = [
    "image",
    "image_path",
    "visualization_path",
    "result_json",
    "status",
    "detected_count",
    "detected_points",
    "accepted_points",
    "verified",
    "comment",
]


def _read_points(result_json: str) -> list[list[float]]:
    path = Path(result_json)
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("points", [])


def build_review_rows(summary: BatchSummary) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in summary.items:
        points = _read_points(item.json_path)
        points_text = json.dumps(points, ensure_ascii=False)
        rows.append(
            {
                "image": Path(item.image).name,
                "image_path": item.image,
                "visualization_path": item.visualization_path or "",
                "result_json": item.json_path,
                "status": item.status,
                "detected_count": item.count,
                "detected_points": points_text,
                "accepted_points": points_text,
                "verified": False,
                "comment": "",
            }
        )
    return rows


def save_review_csv(path: str | Path, summary: BatchSummary) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = build_review_rows(summary)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def save_review_json(path: str | Path, summary: BatchSummary) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = build_review_rows(summary)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_review_table(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError("Review JSON must contain a list of rows")
        return [dict(row) for row in payload]

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        return [dict(row) for row in reader]


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "да"}


def _parse_points(value: Any) -> list[list[float]]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        raw_points = value
    else:
        raw_points = json.loads(str(value))

    points: list[list[float]] = []
    for point in raw_points:
        if isinstance(point, dict):
            points.append([float(point["x"]), float(point["y"])])
        else:
            points.append([float(point[0]), float(point[1])])
    return points


def review_rows_to_annotations(
    rows: list[dict[str, Any]],
    require_verified: bool = False,
) -> list[dict[str, Any]]:
    annotations: list[dict[str, Any]] = []
    for row in rows:
        verified = _as_bool(row.get("verified", False))
        if require_verified and not verified:
            continue

        accepted_points = row.get("accepted_points") or row.get("detected_points") or "[]"
        annotations.append(
            {
                "image": Path(str(row.get("image") or row.get("image_path"))).name,
                "fiducials": _parse_points(accepted_points),
                "verified": verified,
                "comment": row.get("comment", ""),
            }
        )
    return annotations


def save_annotations_from_review(
    review_path: str | Path,
    output_path: str | Path,
    require_verified: bool = False,
) -> Path:
    rows = load_review_table(review_path)
    annotations = review_rows_to_annotations(rows, require_verified=require_verified)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(annotations, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def _image_index(images_dir: str | Path) -> dict[str, Path]:
    root = Path(images_dir)
    return {
        path.name: path
        for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    }


def _draw_reference_points(image, points: list[list[float]]):
    canvas = image.copy()
    for index, point in enumerate(points, start=1):
        x = int(round(point[0]))
        y = int(round(point[1]))
        cv2.circle(canvas, (x, y), 20, (255, 0, 255), 3, cv2.LINE_AA)
        cv2.circle(canvas, (x, y), 4, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.line(canvas, (x - 18, y), (x + 18, y), (0, 0, 255), 2, cv2.LINE_AA)
        cv2.line(canvas, (x, y - 18), (x, y + 18), (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"GT{index}",
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 0, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas


def _crop_reference_point(image, point: list[float], crop_size: int):
    height, width = image.shape[:2]
    crop_size = max(120, int(crop_size))
    half = crop_size // 2
    x = int(round(point[0]))
    y = int(round(point[1]))
    left = max(0, x - half)
    top = max(0, y - half)
    right = min(width, x + half)
    bottom = min(height, y + half)

    crop = 255 * (image[:1, :1, :].copy())
    crop = cv2.resize(crop, (crop_size, crop_size), interpolation=cv2.INTER_NEAREST)
    crop[:, :, :] = 245
    src = image[top:bottom, left:right]
    dst_left = max(0, half - x)
    dst_top = max(0, half - y)
    crop[dst_top : dst_top + src.shape[0], dst_left : dst_left + src.shape[1], :] = src
    cx = x - left + dst_left
    cy = y - top + dst_top
    cv2.circle(crop, (cx, cy), 22, (255, 0, 255), 2, cv2.LINE_AA)
    cv2.line(crop, (cx - 18, cy), (cx + 18, cy), (0, 0, 255), 2, cv2.LINE_AA)
    cv2.line(crop, (cx, cy - 18), (cx, cy + 18), (0, 0, 255), 2, cv2.LINE_AA)
    return crop


def create_reference_review_files(
    annotations_path: str | Path,
    images_dir: str | Path,
    output_dir: str | Path,
    crop_size: int = 320,
) -> list[Path]:
    annotations = json.loads(Path(annotations_path).read_text(encoding="utf-8"))
    index = _image_index(images_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    for entry in annotations:
        image_name = entry["image"]
        image_path = index.get(image_name)
        if image_path is None:
            continue

        image = load_image(image_path)
        points = entry.get("fiducials", [])
        image_output_dir = output_dir / Path(image_name).stem
        image_output_dir.mkdir(parents=True, exist_ok=True)

        original_path = image_output_dir / "01_original.jpg"
        reference_path = image_output_dir / "02_reference.jpg"
        save_image(original_path, image)
        save_image(reference_path, _draw_reference_points(image, points))
        created.extend([original_path, reference_path])

        for index_number, point in enumerate(points, start=1):
            crop = _crop_reference_point(image, point, crop_size=crop_size)
            crop_path = image_output_dir / f"{index_number + 2:02d}_GT{index_number}_x{point[0]:.0f}_y{point[1]:.0f}.jpg"
            cv2.putText(
                crop,
                f"GT{index_number} ({point[0]:.0f}, {point[1]:.0f})",
                (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 0, 255),
                2,
                cv2.LINE_AA,
            )
            save_image(crop_path, crop)
            created.append(crop_path)

    return created

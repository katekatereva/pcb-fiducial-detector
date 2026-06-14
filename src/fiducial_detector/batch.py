from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import DetectorConfig
from .detector import FiducialDetector
from .io import SUPPORTED_IMAGE_SUFFIXES, load_image, save_image, save_result_json
from .models import DetectionStatus
from .visualization import draw_detection_result


@dataclass
class BatchItem:
    image: str
    status: str
    count: int
    json_path: str
    visualization_path: str | None
    message: str


@dataclass
class BatchSummary:
    images_dir: str
    total_images: int
    processed_images: int
    status_counts: dict[str, int]
    items: list[BatchItem]

    def to_dict(self) -> dict:
        return {
            "images_dir": self.images_dir,
            "total_images": self.total_images,
            "processed_images": self.processed_images,
            "status_counts": self.status_counts,
            "items": [asdict(item) for item in self.items],
        }


def iter_image_paths(images_dir: str | Path, recursive: bool = False, limit: int | None = None) -> list[Path]:
    root = Path(images_dir)
    if not root.exists():
        raise FileNotFoundError(f"Images directory not found: {root}")
    if not root.is_dir():
        raise ValueError(f"Images path is not a directory: {root}")

    iterator = root.rglob("*") if recursive else root.iterdir()
    paths = sorted(
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    )
    if limit is not None:
        paths = paths[: max(0, limit)]
    return paths


def save_summary_json(path: str | Path, summary: BatchSummary) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def create_contact_sheet(
    summary: BatchSummary,
    output_path: str | Path,
    thumb_width: int = 420,
    columns: int = 3,
) -> Path:
    visual_items = [item for item in summary.items if item.visualization_path]
    if not visual_items:
        raise ValueError("No visualization images are available for contact sheet")

    columns = max(1, int(columns))
    thumb_width = max(160, int(thumb_width))
    label_height = 34
    thumbnails: list[np.ndarray] = []

    for item in visual_items:
        image = load_image(item.visualization_path)
        height, width = image.shape[:2]
        scale = thumb_width / float(width)
        thumb_height = max(1, int(round(height * scale)))
        thumbnail = cv2.resize(image, (thumb_width, thumb_height), interpolation=cv2.INTER_AREA)

        tile = np.full((thumb_height + label_height, thumb_width, 3), 245, dtype=np.uint8)
        tile[:thumb_height, :, :] = thumbnail
        label = f"{Path(item.image).name} | {item.status} | {item.count}"
        cv2.putText(
            tile,
            label[:70],
            (8, thumb_height + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )
        thumbnails.append(tile)

    tile_height = max(tile.shape[0] for tile in thumbnails)
    rows = int(np.ceil(len(thumbnails) / float(columns)))
    sheet = np.full((rows * tile_height, columns * thumb_width, 3), 255, dtype=np.uint8)

    for index, tile in enumerate(thumbnails):
        row = index // columns
        col = index % columns
        top = row * tile_height
        left = col * thumb_width
        sheet[top : top + tile.shape[0], left : left + tile.shape[1], :] = tile

    return save_image(output_path, sheet)


def _load_points_for_item(item: BatchItem, max_points: int | None = None) -> list[list[float]]:
    result_path = Path(item.json_path)
    if not result_path.exists():
        return []
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    points = payload.get("points", [])
    if max_points is None or max_points <= 0:
        return points
    return points[:max_points]


def _draw_points_on_image(image: np.ndarray, points: list[list[float]]) -> np.ndarray:
    canvas = image.copy()
    for index, point in enumerate(points, start=1):
        x = int(round(point[0]))
        y = int(round(point[1]))
        cv2.circle(canvas, (x, y), 24, (0, 255, 0), 3, cv2.LINE_AA)
        cv2.circle(canvas, (x, y), 4, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.line(canvas, (x - 20, y), (x + 20, y), (0, 0, 255), 2, cv2.LINE_AA)
        cv2.line(canvas, (x, y - 20), (x, y + 20), (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"F{index}",
            (x + 10, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    return canvas


def _draw_crop_marker(crop: np.ndarray, center: tuple[int, int], label: str) -> None:
    height, width = crop.shape[:2]
    x, y = center
    cv2.line(crop, (max(0, x - 18), y), (min(width - 1, x + 18), y), (0, 0, 255), 2, cv2.LINE_AA)
    cv2.line(crop, (x, max(0, y - 18)), (x, min(height - 1, y + 18)), (0, 0, 255), 2, cv2.LINE_AA)
    cv2.circle(crop, (x, y), 22, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(crop, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)


def _crop_around_point(image: np.ndarray, point: list[float], crop_size: int) -> np.ndarray:
    height, width = image.shape[:2]
    half = crop_size // 2
    x = int(round(point[0]))
    y = int(round(point[1]))

    left = max(0, x - half)
    top = max(0, y - half)
    right = min(width, x + half)
    bottom = min(height, y + half)

    crop = np.full((crop_size, crop_size, 3), 245, dtype=np.uint8)
    src = image[top:bottom, left:right]
    dst_left = max(0, half - x)
    dst_top = max(0, half - y)
    crop[dst_top : dst_top + src.shape[0], dst_left : dst_left + src.shape[1], :] = src

    marker_center = (x - left + dst_left, y - top + dst_top)
    return crop, marker_center


def create_review_detail_sheet(
    summary: BatchSummary,
    output_path: str | Path,
    crop_size: int = 240,
    max_points_per_image: int = 6,
    thumb_width: int = 360,
) -> Path:
    if not summary.items:
        raise ValueError("No batch items are available for review detail sheet")

    crop_size = max(120, int(crop_size))
    max_points_per_image = max(1, int(max_points_per_image))
    thumb_width = max(200, int(thumb_width))
    row_gap = 14
    label_height = 42
    rows: list[np.ndarray] = []

    for item in summary.items:
        original = load_image(item.image)
        points = _load_points_for_item(item, max_points=max_points_per_image)

        height, width = original.shape[:2]
        thumb_scale = thumb_width / float(width)
        thumb_height = max(1, int(round(height * thumb_scale)))
        thumbnail = cv2.resize(original, (thumb_width, thumb_height), interpolation=cv2.INTER_AREA)

        for index, point in enumerate(points, start=1):
            px = int(round(point[0] * thumb_scale))
            py = int(round(point[1] * thumb_scale))
            cv2.circle(thumbnail, (px, py), 10, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.circle(thumbnail, (px, py), 3, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(
                thumbnail,
                f"F{index}",
                (px + 8, py - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        crop_tiles: list[np.ndarray] = []
        for index, point in enumerate(points, start=1):
            crop, marker_center = _crop_around_point(original, point, crop_size=crop_size)
            _draw_crop_marker(
                crop,
                marker_center,
                label=f"F{index} ({point[0]:.0f}, {point[1]:.0f})",
            )
            crop_tiles.append(crop)

        if not crop_tiles:
            crop_tiles.append(np.full((crop_size, crop_size, 3), 235, dtype=np.uint8))
            cv2.putText(
                crop_tiles[0],
                "no points",
                (24, crop_size // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (40, 40, 40),
                2,
                cv2.LINE_AA,
            )

        content_height = max(thumb_height, crop_size)
        content_width = thumb_width + row_gap + len(crop_tiles) * (crop_size + row_gap)
        row = np.full((content_height + label_height, content_width, 3), 255, dtype=np.uint8)
        row[label_height : label_height + thumb_height, 0:thumb_width, :] = thumbnail

        x_cursor = thumb_width + row_gap
        for crop in crop_tiles:
            row[label_height : label_height + crop_size, x_cursor : x_cursor + crop_size, :] = crop
            x_cursor += crop_size + row_gap

        label = f"{Path(item.image).name} | {item.status} | points={item.count} | json={item.json_path}"
        cv2.putText(row, label[:140], (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2, cv2.LINE_AA)
        rows.append(row)

    sheet_width = max(row.shape[1] for row in rows)
    sheet_height = sum(row.shape[0] + row_gap for row in rows) - row_gap
    sheet = np.full((sheet_height, sheet_width, 3), 255, dtype=np.uint8)

    y_cursor = 0
    for row in rows:
        sheet[y_cursor : y_cursor + row.shape[0], 0 : row.shape[1], :] = row
        y_cursor += row.shape[0] + row_gap

    return save_image(output_path, sheet)


def create_per_image_review_files(
    summary: BatchSummary,
    output_dir: str | Path,
    crop_size: int = 320,
    max_points_per_image: int | None = None,
) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    crop_size = max(120, int(crop_size))

    for item in summary.items:
        stem = Path(item.image).stem
        image_dir = output_dir / stem
        image_dir.mkdir(parents=True, exist_ok=True)

        original = load_image(item.image)
        points = _load_points_for_item(item, max_points=max_points_per_image)

        original_path = image_dir / "01_original.jpg"
        save_image(original_path, original)
        created.append(original_path)

        if item.visualization_path and Path(item.visualization_path).exists():
            detected = load_image(item.visualization_path)
        else:
            detected = _draw_points_on_image(original, points)
        detected_path = image_dir / "02_detected.jpg"
        save_image(detected_path, detected)
        created.append(detected_path)

        for index, point in enumerate(points, start=1):
            crop, marker_center = _crop_around_point(original, point, crop_size=crop_size)
            _draw_crop_marker(
                crop,
                marker_center,
                label=f"F{index} ({point[0]:.0f}, {point[1]:.0f})",
            )
            crop_path = image_dir / f"{index + 2:02d}_F{index}_x{point[0]:.0f}_y{point[1]:.0f}.jpg"
            save_image(crop_path, crop)
            created.append(crop_path)

    return created


def process_images(
    images_dir: str | Path,
    output_dir: str | Path,
    config: DetectorConfig,
    recursive: bool = False,
    limit: int | None = None,
    save_visualizations: bool = True,
    draw_candidates: bool = False,
) -> BatchSummary:
    image_paths = iter_image_paths(images_dir, recursive=recursive, limit=limit)
    output_dir = Path(output_dir)
    json_dir = output_dir / "json"
    image_dir = output_dir / "images"

    detector = FiducialDetector(config)
    status_counts = {status.value: 0 for status in DetectionStatus}
    items: list[BatchItem] = []

    for image_path in image_paths:
        run = detector.detect_path(image_path)
        result = run.result
        status_counts[result.status.value] += 1

        result_json_path = json_dir / f"{image_path.stem}.json"
        save_result_json(result_json_path, result)

        visualization_path: Path | None = None
        if save_visualizations and run.preprocess is not None:
            annotated = draw_detection_result(
                run.preprocess.original,
                result,
                draw_candidates=draw_candidates,
            )
            visualization_path = image_dir / f"{image_path.stem}_detected.jpg"
            save_image(visualization_path, annotated)

        items.append(
            BatchItem(
                image=str(image_path),
                status=result.status.value,
                count=result.count,
                json_path=str(result_json_path),
                visualization_path=str(visualization_path) if visualization_path else None,
                message=result.message,
            )
        )

    return BatchSummary(
        images_dir=str(images_dir),
        total_images=len(image_paths),
        processed_images=len(items),
        status_counts=status_counts,
        items=items,
    )

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def coco_to_fiducial_entries(
    coco_payload: dict[str, Any],
    categories: set[str] | None = None,
) -> list[dict[str, Any]]:
    category_by_id = {category["id"]: category["name"] for category in coco_payload.get("categories", [])}
    image_by_id = {image["id"]: image for image in coco_payload.get("images", [])}

    by_image: dict[int, list[list[float]]] = {image_id: [] for image_id in image_by_id}
    for annotation in coco_payload.get("annotations", []):
        category_name = category_by_id.get(annotation.get("category_id"))
        if categories is not None and category_name not in categories:
            continue

        bbox = annotation.get("bbox", [])
        if len(bbox) != 4:
            continue
        x, y, width, height = [float(value) for value in bbox]
        center = [x + width / 2.0, y + height / 2.0]
        image_id = annotation.get("image_id")
        if image_id in by_image:
            by_image[image_id].append(center)

    entries: list[dict[str, Any]] = []
    for image_id, image in sorted(image_by_id.items(), key=lambda item: item[1].get("file_name", "")):
        entries.append(
            {
                "image": image["file_name"],
                "fiducials": by_image.get(image_id, []),
                "source": "coco_bbox_center",
                "width": image.get("width"),
                "height": image.get("height"),
            }
        )
    return entries


def convert_coco_file(
    coco_path: str | Path,
    output_path: str | Path,
    categories: set[str] | None = None,
) -> Path:
    coco_path = Path(coco_path)
    output_path = Path(output_path)
    payload = json.loads(coco_path.read_text(encoding="utf-8"))
    entries = coco_to_fiducial_entries(payload, categories=categories)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path

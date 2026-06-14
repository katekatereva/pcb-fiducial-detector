from __future__ import annotations

import json

from fiducial_detector.coco import coco_to_fiducial_entries, convert_coco_file


def test_coco_to_fiducial_entries_uses_bbox_centers() -> None:
    payload = {
        "images": [{"id": 1, "file_name": "board.jpg", "width": 640, "height": 640}],
        "categories": [{"id": 1, "name": "fiducial"}],
        "annotations": [
            {"image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40]},
        ],
    }

    entries = coco_to_fiducial_entries(payload, categories={"fiducial"})

    assert entries == [
        {
            "image": "board.jpg",
            "fiducials": [[25.0, 40.0]],
            "source": "coco_bbox_center",
            "width": 640,
            "height": 640,
        }
    ]


def test_convert_coco_file_writes_fiducial_json(tmp_path) -> None:
    coco_path = tmp_path / "annotations.coco.json"
    output_path = tmp_path / "fiducials.json"
    coco_path.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "board.jpg"}],
                "categories": [{"id": 1, "name": "fiducial"}],
                "annotations": [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 20]}],
            }
        ),
        encoding="utf-8",
    )

    convert_coco_file(coco_path, output_path, categories={"fiducial"})

    assert json.loads(output_path.read_text(encoding="utf-8"))[0]["fiducials"] == [[5.0, 10.0]]

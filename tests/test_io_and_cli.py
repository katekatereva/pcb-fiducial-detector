from __future__ import annotations

import json

import cv2
import numpy as np

from fiducial_detector.cli import main


def test_cli_saves_json_and_visualization(tmp_path) -> None:
    image = np.full((220, 280, 3), (20, 20, 20), dtype=np.uint8)
    cv2.rectangle(image, (30, 30), (250, 190), (35, 130, 45), thickness=-1)
    cv2.circle(image, (70, 70), 12, (245, 245, 245), thickness=-1)
    cv2.circle(image, (210, 150), 12, (245, 245, 245), thickness=-1)

    image_path = tmp_path / "board.png"
    output_path = tmp_path / "detected.png"
    json_path = tmp_path / "detected.json"
    assert cv2.imwrite(str(image_path), image)

    exit_code = main(
        [
            "--image",
            str(image_path),
            "--output",
            str(output_path),
            "--json",
            str(json_path),
            "--resize-max-side",
            "0",
            "--threshold-method",
            "fixed",
            "--fixed-threshold",
            "180",
            "--min-diameter",
            "18",
            "--max-diameter",
            "32",
            "--min-contrast",
            "25",
            "--expected-count",
            "2",
        ]
    )

    assert exit_code == 0
    assert output_path.exists()
    assert json_path.exists()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["status"] == "success"
    assert payload["count"] == 2
    assert len(payload["points"]) == 2

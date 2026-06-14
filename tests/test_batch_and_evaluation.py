from __future__ import annotations

import json

import cv2
import numpy as np

from fiducial_detector.annotations import build_annotation_template, save_annotation_template
from fiducial_detector.batch import (
    create_contact_sheet,
    create_per_image_review_files,
    create_review_detail_sheet,
    process_images,
)
from fiducial_detector.evaluation import evaluate_detection_dir, evaluate_points
from fiducial_detector.models import DetectionStatus
from fiducial_detector.profiles import make_profile
from fiducial_detector.review import (
    build_review_rows,
    load_review_table,
    create_reference_review_files,
    review_rows_to_annotations,
    save_annotations_from_review,
    save_review_csv,
    save_review_json,
)


def make_board(path, centers: list[tuple[int, int]]) -> None:
    image = np.full((220, 300, 3), (24, 24, 24), dtype=np.uint8)
    cv2.rectangle(image, (35, 35), (265, 185), (35, 130, 45), thickness=-1)
    for center in centers:
        cv2.circle(image, center, 12, (245, 245, 245), thickness=-1)
    assert cv2.imwrite(str(path), image)


def test_batch_processes_directory_and_writes_summary_artifacts(tmp_path) -> None:
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    make_board(images_dir / "board_a.png", [(75, 75), (225, 145)])
    make_board(images_dir / "board_b.png", [(80, 80), (220, 150)])

    config = make_profile("small_bright")
    config.preprocessing.resize_max_side = None
    config.preprocessing.threshold_method = "fixed"
    config.preprocessing.fixed_threshold = 180
    config.min_diameter = 18
    config.max_diameter = 32
    config.min_contrast = 25

    output_dir = tmp_path / "out"
    summary = process_images(images_dir, output_dir, config=config)

    assert summary.processed_images == 2
    assert summary.status_counts[DetectionStatus.SUCCESS.value] == 2
    assert (output_dir / "json" / "board_a.json").exists()
    assert (output_dir / "images" / "board_a_detected.jpg").exists()

    template = build_annotation_template(summary)
    assert template[0]["image"] == "board_a.png"
    assert template[0]["verified"] is False
    assert len(template[0]["fiducials"]) == 2

    template_path = tmp_path / "fiducials_template.json"
    save_annotation_template(template_path, summary)
    assert template_path.exists()

    contact_sheet_path = tmp_path / "contact_sheet.jpg"
    create_contact_sheet(summary, contact_sheet_path, thumb_width=180, columns=2)
    assert contact_sheet_path.exists()

    detail_sheet_path = tmp_path / "review_detail.jpg"
    create_review_detail_sheet(summary, detail_sheet_path, crop_size=140, thumb_width=180)
    assert detail_sheet_path.exists()

    review_files_dir = tmp_path / "review_files"
    created_files = create_per_image_review_files(summary, review_files_dir, crop_size=140)
    assert (review_files_dir / "board_a" / "01_original.jpg").exists()
    assert (review_files_dir / "board_a" / "02_detected.jpg").exists()
    assert list((review_files_dir / "board_a").glob("03_F1_*.jpg"))
    assert len(created_files) >= 8

    rows = build_review_rows(summary)
    assert rows[0]["image"] == "board_a.png"
    assert rows[0]["verified"] is False
    assert rows[0]["comment"] == ""
    assert "accepted_points" in rows[0]

    review_csv = tmp_path / "review.csv"
    review_json = tmp_path / "review.json"
    save_review_csv(review_csv, summary)
    save_review_json(review_json, summary)
    assert load_review_table(review_csv)[0]["image"] == "board_a.png"
    assert load_review_table(review_json)[0]["image"] == "board_a.png"

    rows[0]["verified"] = True
    rows[0]["accepted_points"] = "[[1, 2], [3, 4]]"
    annotations = review_rows_to_annotations(rows, require_verified=True)
    assert annotations == [
        {
            "image": "board_a.png",
            "fiducials": [[1.0, 2.0], [3.0, 4.0]],
            "verified": True,
            "comment": "",
        }
    ]

    reviewed_json = tmp_path / "reviewed.json"
    reviewed_json.write_text(json.dumps(rows), encoding="utf-8")
    output_annotations = tmp_path / "fiducials_reviewed.json"
    save_annotations_from_review(reviewed_json, output_annotations, require_verified=True)
    assert json.loads(output_annotations.read_text(encoding="utf-8"))[0]["fiducials"] == [[1.0, 2.0], [3.0, 4.0]]


def test_evaluate_points_computes_precision_recall_and_mean_error() -> None:
    metrics = evaluate_points(
        image="board.png",
        predicted=np.asarray([[10.0, 10.0], [100.0, 100.0], [200.0, 200.0]], dtype=np.float32),
        target=np.asarray([[11.0, 10.0], [99.0, 101.0]], dtype=np.float32),
        max_distance=3.0,
    )

    assert metrics.true_positive == 2
    assert metrics.false_positive == 1
    assert metrics.false_negative == 0
    assert round(metrics.precision, 3) == 0.667
    assert metrics.recall == 1.0
    assert metrics.mean_error is not None


def test_evaluate_detection_dir_reads_reference_fiducial_json(tmp_path) -> None:
    detections_dir = tmp_path / "detections"
    detections_dir.mkdir()
    (detections_dir / "board_a.json").write_text(
        json.dumps({"points": [[10, 10], [50, 50], [100, 100]]}),
        encoding="utf-8",
    )
    reference_path = tmp_path / "reference.json"
    reference_path.write_text(
        json.dumps([{"image": "board_a.png", "fiducials": [[11, 10], [50, 52]]}]),
        encoding="utf-8",
    )

    report = evaluate_detection_dir(reference_path, detections_dir, max_distance=3.0)

    assert report.images_evaluated == 1
    assert report.true_positive == 2
    assert report.false_positive == 1
    assert report.false_negative == 0
    assert round(report.f1, 3) == 0.8


def test_reference_review_files_are_created_from_fiducial_json(tmp_path) -> None:
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    make_board(images_dir / "board_a.png", [(75, 75), (225, 145)])
    annotations_path = tmp_path / "fiducials.json"
    annotations_path.write_text(
        json.dumps([{"image": "board_a.png", "fiducials": [[75, 75], [225, 145]]}]),
        encoding="utf-8",
    )

    output_dir = tmp_path / "reference_review"
    created = create_reference_review_files(annotations_path, images_dir, output_dir, crop_size=140)

    assert (output_dir / "board_a" / "01_original.jpg").exists()
    assert (output_dir / "board_a" / "02_reference.jpg").exists()
    assert list((output_dir / "board_a").glob("03_GT1_*.jpg"))
    assert len(created) == 4

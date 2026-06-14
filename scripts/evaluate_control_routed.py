from __future__ import annotations

from pathlib import Path

from fiducial_detector.detector import FiducialDetector
from fiducial_detector.evaluation import evaluate_detection_dir, save_evaluation_report
from fiducial_detector.io import save_image, save_result_json
from fiducial_detector.profiles import make_profile
from fiducial_detector.visualization import draw_detection_result


ROOT = Path(__file__).resolve().parents[1]
IMAGES_DIR = ROOT / "data" / "new_2_control" / "train"
ANNOTATIONS = ROOT / "data" / "annotations" / "new_2_control_fiducials.json"
OUTPUT_DIR = ROOT / "outputs" / "new_2_control_eval_routed_repro"


COLOR_ROUTES = {
    "OlimexRed_png_jpg.rf.5BjnSqZSO50LsMWik8dG": {"expected_count": 5},
    "RPI3B_Bottom_jpg.rf.ykKVjaCv2tTZ6p8Fzpge": {
        "expected_count": 4,
        "min_diameter": 20.0,
        "target_diameter": 31.0,
        "target_diameter_weight": 1.5,
    },
}


def make_routed_config(stem: str):
    config = make_profile("fiducial_dataset")
    if stem in COLOR_ROUTES:
        route = COLOR_ROUTES[stem]
        config.candidate_extractor = "color_pads"
        config.expected_count = int(route["expected_count"])
        if "min_diameter" in route:
            config.min_diameter = float(route["min_diameter"])
        if "target_diameter" in route:
            config.target_diameter = float(route["target_diameter"])
        if "target_diameter_weight" in route:
            config.target_diameter_weight = float(route["target_diameter_weight"])
    return config


def main() -> int:
    json_dir = OUTPUT_DIR / "json"
    image_dir = OUTPUT_DIR / "images"
    json_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(IMAGES_DIR.glob("*.jpg"))
    for image_path in image_paths:
        config = make_routed_config(image_path.stem)
        run = FiducialDetector(config).detect_path(image_path)
        save_result_json(json_dir / f"{image_path.stem}.json", run.result)
        if run.preprocess is not None:
            visualization = draw_detection_result(run.preprocess.original, run.result)
            save_image(image_dir / f"{image_path.stem}_detected.jpg", visualization)

    report = evaluate_detection_dir(ANNOTATIONS, json_dir, max_distance=25)
    save_evaluation_report(OUTPUT_DIR / "metrics.json", report)
    print(
        f"precision={report.precision:.3f}, "
        f"recall={report.recall:.3f}, "
        f"f1={report.f1:.3f}, "
        f"mean_error={report.mean_error}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

from fiducial_detector.models import DetectionResult, DetectionStatus, FiducialMark, SearchArea


def test_search_area_parse_scale_clamp_and_contains() -> None:
    area = SearchArea.parse("10,20,100,80")

    assert area.contains(10, 20)
    assert area.contains(109.9, 99.9)
    assert not area.contains(110, 100)

    assert area.scaled(0.5) == SearchArea(x=5, y=10, width=50, height=40)
    assert area.clamp(60, 70) == SearchArea(x=10, y=20, width=50, height=50)


def test_detection_result_to_dict_contains_status_points_and_features() -> None:
    mark = FiducialMark(
        x=12.5,
        y=24.0,
        radius=5.0,
        diameter=10.0,
        area=78.5,
        perimeter=31.4,
        circularity=0.98,
        contrast=120.0,
        score=0.9,
    )
    result = DetectionResult(
        status=DetectionStatus.SUCCESS,
        message="ok",
        marks=[mark],
        image_path="board.png",
    )

    payload = result.to_dict()

    assert payload["status"] == "success"
    assert payload["count"] == 1
    assert payload["points"] == [[12.5, 24.0]]
    assert payload["marks"][0]["diameter"] == 10.0

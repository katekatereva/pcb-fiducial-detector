from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import DetectorConfig
from .models import CandidateFeatures, DetectionStatus, FiducialMark, SearchArea


@dataclass
class SelectionResult:
    marks: list[FiducialMark]
    filtered_candidates: list[CandidateFeatures]
    ranked_candidates: list[CandidateFeatures]
    status: DetectionStatus
    message: str


def filter_candidates(
    candidates: list[CandidateFeatures],
    config: DetectorConfig,
    search_area: SearchArea,
) -> list[CandidateFeatures]:
    accepted: list[CandidateFeatures] = []

    for candidate in candidates:
        reasons: list[str] = []
        if candidate.diameter < config.min_diameter:
            reasons.append("diameter_below_min")
        if candidate.diameter > config.max_diameter:
            reasons.append("diameter_above_max")
        if candidate.circularity < config.min_circularity:
            reasons.append("circularity_below_min")
        if candidate.contrast < config.min_contrast:
            reasons.append("contrast_below_min")
        if config.max_ring_foreground_ratio is not None:
            if candidate.ring_foreground_ratio > config.max_ring_foreground_ratio:
                reasons.append("ring_foreground_above_max")
        if not search_area.contains(candidate.x, candidate.y):
            reasons.append("outside_search_area")

        candidate.rejection_reasons = reasons
        if not reasons:
            accepted.append(candidate)

    return accepted


def non_max_suppression(candidates: list[CandidateFeatures], min_distance: float) -> list[CandidateFeatures]:
    if not candidates:
        return []

    selected: list[CandidateFeatures] = []
    for candidate in candidates:
        if all(np.hypot(candidate.x - kept.x, candidate.y - kept.y) >= min_distance for kept in selected):
            selected.append(candidate)

    return selected


def _ranking_score(candidate: CandidateFeatures, config: DetectorConfig, search_area: SearchArea) -> float:
    score = candidate.score

    if search_area.width > 0 and search_area.height > 0:
        normalized_x = (candidate.x - search_area.x) / float(search_area.width)
        normalized_y = (candidate.y - search_area.y) / float(search_area.height)
        normalized_x = min(max(normalized_x, 0.0), 1.0)
        normalized_y = min(max(normalized_y, 0.0), 1.0)

        edge_distance = min(normalized_x, normalized_y, 1.0 - normalized_x, 1.0 - normalized_y)
        corner_distance = min(
            np.hypot(normalized_x, normalized_y),
            np.hypot(1.0 - normalized_x, normalized_y),
            np.hypot(normalized_x, 1.0 - normalized_y),
            np.hypot(1.0 - normalized_x, 1.0 - normalized_y),
        )
        score += config.edge_weight * (1.0 - edge_distance)
        score += config.corner_weight * (1.0 - corner_distance)

    if config.target_diameter is not None and config.target_diameter > 0 and config.target_diameter_weight > 0:
        tolerance = max(config.target_diameter * 2.5, 1.0)
        diameter_score = 1.0 - min(abs(candidate.diameter - config.target_diameter) / tolerance, 1.0)
        score += config.target_diameter_weight * diameter_score

    return float(score)


def rank_candidates(
    candidates: list[CandidateFeatures],
    config: DetectorConfig,
    search_area: SearchArea,
) -> list[CandidateFeatures]:
    return sorted(
        candidates,
        key=lambda item: _ranking_score(item, config=config, search_area=search_area),
        reverse=True,
    )


def _append_with_distance(
    selected: list[CandidateFeatures],
    candidates: list[CandidateFeatures],
    limit: int,
    min_distance: float,
) -> list[CandidateFeatures]:
    for candidate in candidates:
        if len(selected) >= limit:
            break
        if all(np.hypot(candidate.x - kept.x, candidate.y - kept.y) >= min_distance for kept in selected):
            selected.append(candidate)
    return selected


def _rank_blobs_then_color(
    filtered: list[CandidateFeatures],
    config: DetectorConfig,
    search_area: SearchArea,
) -> list[CandidateFeatures]:
    ranked = rank_candidates(filtered, config=config, search_area=search_area)
    if config.expected_count <= 3:
        return non_max_suppression(ranked, min_distance=config.nms_distance)

    primary_limit = min(3, config.expected_count)
    blob_ranked = [candidate for candidate in ranked if candidate.source != "color_pad"]
    color_ranked = [candidate for candidate in ranked if candidate.source == "color_pad"]

    selected: list[CandidateFeatures] = []
    _append_with_distance(selected, blob_ranked, primary_limit, config.nms_distance)
    _append_with_distance(selected, color_ranked, config.expected_count, config.nms_distance)
    _append_with_distance(selected, ranked, max(config.max_candidates, config.expected_count), config.nms_distance)
    return selected


def select_final_marks(
    candidates: list[CandidateFeatures],
    config: DetectorConfig,
    search_area: SearchArea,
) -> SelectionResult:
    filtered = filter_candidates(candidates, config=config, search_area=search_area)
    filtered = rank_candidates(filtered, config=config, search_area=search_area)
    if config.candidate_extractor == "blobs_color":
        ranked = _rank_blobs_then_color(filtered, config=config, search_area=search_area)
    else:
        ranked = non_max_suppression(filtered, min_distance=config.nms_distance)

    if not ranked:
        return SelectionResult(
            marks=[],
            filtered_candidates=filtered,
            ranked_candidates=ranked,
            status=DetectionStatus.NOT_FOUND,
            message="Реперные метки не обнаружены.",
        )

    if len(ranked) > config.max_candidates:
        limit = config.expected_count if config.expected_count > 0 else config.max_candidates
        limited = ranked[:limit]
        marks = [candidate.to_mark() for candidate in limited]
        return SelectionResult(
            marks=marks,
            filtered_candidates=filtered,
            ranked_candidates=ranked,
            status=DetectionStatus.TOO_MANY_CANDIDATES,
            message="После фильтрации осталось избыточное количество похожих кандидатов.",
        )

    final_candidates = ranked
    if config.expected_count > 0 and len(ranked) > config.expected_count:
        final_candidates = ranked[: config.expected_count]

    marks = [candidate.to_mark() for candidate in final_candidates]
    if config.expected_count > 0 and len(marks) < config.expected_count:
        return SelectionResult(
            marks=marks,
            filtered_candidates=filtered,
            ranked_candidates=ranked,
            status=DetectionStatus.INSUFFICIENT_MARKS,
            message="Найдено меньше реперных меток, чем требуется параметром expected_count.",
        )

    return SelectionResult(
        marks=marks,
        filtered_candidates=filtered,
        ranked_candidates=ranked,
        status=DetectionStatus.SUCCESS,
        message="Реперные метки успешно обнаружены.",
    )

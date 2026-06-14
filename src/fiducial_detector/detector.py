from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .candidates import extract_blob_candidates, extract_color_pad_candidates, extract_contour_candidates
from .config import DetectorConfig
from .io import load_image
from .models import DetectionResult, DetectionStatus
from .preprocessing import PreprocessResult, preprocess_image
from .search_area import build_search_mask
from .filtering import select_final_marks


@dataclass
class DetectionRun:
    result: DetectionResult
    preprocess: PreprocessResult | None = None


class FiducialDetector:
    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()
        self.config.validate()

    def detect_image(self, image, image_path: str | Path | None = None) -> DetectionRun:
        try:
            prep = preprocess_image(image, self.config.preprocessing)
            search_mask, original_area, _ = build_search_mask(
                original_shape=prep.original.shape,
                working_shape=prep.gray.shape,
                scale=prep.scale,
                area=self.config.search_area,
                working_image=prep.working,
                auto_enabled=self.config.auto_search_area,
                margin=self.config.search_area_margin,
            )
            candidates = []
            if self.config.candidate_extractor in {"contours", "contours_blobs"}:
                candidates.extend(
                    extract_contour_candidates(
                        binary=prep.binary,
                        gray=prep.gray,
                        search_mask=search_mask,
                        scale=prep.scale,
                        config=self.config,
                    )
                )
            if self.config.candidate_extractor in {"blobs", "contours_blobs", "blobs_color"}:
                candidates.extend(
                    extract_blob_candidates(
                        binary=prep.binary,
                        gray=prep.gray,
                        search_mask=search_mask,
                        scale=prep.scale,
                        config=self.config,
                    )
                )
            if self.config.candidate_extractor in {"color_pads", "blobs_color"}:
                candidates.extend(
                    extract_color_pad_candidates(
                        image=prep.working,
                        binary=prep.binary,
                        gray=prep.gray,
                        search_mask=search_mask,
                        scale=prep.scale,
                        config=self.config,
                    )
                )
            selection = select_final_marks(candidates, config=self.config, search_area=original_area)
            stored_candidates = candidates
            if self.config.max_stored_candidates > 0 and len(candidates) > self.config.max_stored_candidates:
                stored_candidates = selection.ranked_candidates[: self.config.max_stored_candidates]
                used_ids = {id(candidate) for candidate in stored_candidates}
                if len(stored_candidates) < self.config.max_stored_candidates:
                    remaining_slots = self.config.max_stored_candidates - len(stored_candidates)
                    stored_candidates = [
                        *stored_candidates,
                        *[candidate for candidate in candidates if id(candidate) not in used_ids][:remaining_slots],
                    ]
            result = DetectionResult(
                status=selection.status,
                message=selection.message,
                marks=selection.marks,
                candidates=stored_candidates,
                image_path=str(image_path) if image_path is not None else None,
                search_area=original_area,
                total_candidates=len(candidates),
                filtered_candidates=len(selection.filtered_candidates),
                ranked_candidates=len(selection.ranked_candidates),
            )
            return DetectionRun(result=result, preprocess=prep)
        except Exception as exc:
            result = DetectionResult(
                status=DetectionStatus.PROCESSING_ERROR,
                message=f"Ошибка обработки изображения: {exc}",
                image_path=str(image_path) if image_path is not None else None,
            )
            return DetectionRun(result=result, preprocess=None)

    def detect_path(self, path: str | Path) -> DetectionRun:
        try:
            image = load_image(path)
        except Exception as exc:
            result = DetectionResult(
                status=DetectionStatus.PROCESSING_ERROR,
                message=f"Ошибка загрузки изображения: {exc}",
                image_path=str(path),
            )
            return DetectionRun(result=result, preprocess=None)

        return self.detect_image(image, image_path=path)

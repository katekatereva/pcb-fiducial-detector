from __future__ import annotations

from dataclasses import dataclass, field

from .models import SearchArea


@dataclass
class PreprocessConfig:
    resize_max_side: int | None = 1600
    blur_kernel_size: int = 5
    clahe_clip_limit: float = 2.5
    clahe_grid_size: int = 8
    threshold_method: str = "adaptive"
    target_polarity: str = "bright"
    adaptive_block_size: int = 31
    adaptive_c: int = 5
    fixed_threshold: int = 128
    canny_threshold1: int = 80
    canny_threshold2: int = 160
    morph_kernel_size: int = 3
    morph_open_iterations: int = 1
    morph_close_iterations: int = 1


@dataclass
class DetectorConfig:
    preprocessing: PreprocessConfig = field(default_factory=PreprocessConfig)
    candidate_extractor: str = "contours"
    min_diameter: float = 8.0
    max_diameter: float = 160.0
    min_circularity: float = 0.65
    min_contrast: float = 8.0
    expected_count: int = 2
    max_candidates: int = 24
    max_stored_candidates: int = 500
    nms_distance: float = 12.0
    search_area: SearchArea | None = None
    auto_search_area: bool = True
    search_area_margin: int = 16
    contrast_ring_scale: float = 2.2
    max_ring_foreground_ratio: float | None = None
    corner_weight: float = 0.0
    edge_weight: float = 0.0
    target_diameter: float | None = None
    target_diameter_weight: float = 0.0

    def validate(self) -> None:
        allowed_extractors = {"contours", "blobs", "color_pads", "contours_blobs", "blobs_color"}
        if self.candidate_extractor not in allowed_extractors:
            raise ValueError("candidate_extractor must be one of: contours, blobs, color_pads, contours_blobs, blobs_color")
        if self.min_diameter <= 0:
            raise ValueError("min_diameter must be positive")
        if self.max_diameter < self.min_diameter:
            raise ValueError("max_diameter must be greater than or equal to min_diameter")
        if self.expected_count < 0:
            raise ValueError("expected_count cannot be negative")
        if self.max_candidates <= 0:
            raise ValueError("max_candidates must be positive")
        if self.max_stored_candidates < 0:
            raise ValueError("max_stored_candidates cannot be negative")
        if self.nms_distance < 0:
            raise ValueError("nms_distance cannot be negative")
        if self.search_area_margin < 0:
            raise ValueError("search_area_margin cannot be negative")

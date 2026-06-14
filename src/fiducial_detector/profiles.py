from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

from .config import DetectorConfig, PreprocessConfig


PROFILE_NAMES = ("default", "small_bright", "large_bright", "dark_marks", "strict", "fiducial_dataset")


def make_profile(name: str) -> DetectorConfig:
    normalized = name.lower()
    if normalized == "default":
        return DetectorConfig()

    if normalized == "small_bright":
        return DetectorConfig(
            preprocessing=PreprocessConfig(
                resize_max_side=1200,
                threshold_method="adaptive",
                target_polarity="bright",
                adaptive_block_size=31,
                adaptive_c=5,
                blur_kernel_size=5,
                morph_kernel_size=3,
            ),
            min_diameter=6.0,
            max_diameter=45.0,
            min_circularity=0.62,
            min_contrast=8.0,
            expected_count=2,
            max_candidates=30,
            nms_distance=10.0,
            auto_search_area=True,
        )

    if normalized == "large_bright":
        return DetectorConfig(
            preprocessing=PreprocessConfig(
                threshold_method="adaptive",
                target_polarity="bright",
                adaptive_block_size=41,
                adaptive_c=7,
                blur_kernel_size=5,
                morph_kernel_size=5,
            ),
            min_diameter=24.0,
            max_diameter=170.0,
            min_circularity=0.60,
            min_contrast=6.0,
            expected_count=2,
            max_candidates=30,
            nms_distance=18.0,
            auto_search_area=True,
        )

    if normalized == "dark_marks":
        return DetectorConfig(
            preprocessing=PreprocessConfig(
                threshold_method="adaptive",
                target_polarity="dark",
                adaptive_block_size=35,
                adaptive_c=3,
                blur_kernel_size=5,
                morph_kernel_size=3,
            ),
            min_diameter=8.0,
            max_diameter=90.0,
            min_circularity=0.62,
            min_contrast=8.0,
            expected_count=2,
            max_candidates=30,
            nms_distance=12.0,
            auto_search_area=True,
        )

    if normalized == "strict":
        config = DetectorConfig()
        config.min_circularity = 0.78
        config.min_contrast = 18.0
        config.max_candidates = 12
        config.max_ring_foreground_ratio = 0.55
        return config

    if normalized == "fiducial_dataset":
        return DetectorConfig(
            preprocessing=PreprocessConfig(
                threshold_method="adaptive",
                target_polarity="bright",
                adaptive_block_size=31,
                adaptive_c=5,
                blur_kernel_size=3,
                morph_kernel_size=3,
            ),
            candidate_extractor="blobs",
            min_diameter=2.0,
            max_diameter=600.0,
            min_circularity=0.20,
            min_contrast=0.0,
            expected_count=3,
            max_candidates=5000,
            nms_distance=18.0,
            auto_search_area=True,
            search_area_margin=0,
            corner_weight=2.0,
            edge_weight=0.5,
            target_diameter=80.0,
            target_diameter_weight=0.8,
        )

    raise ValueError(f"Unknown profile: {name}")


def clone_config(config: DetectorConfig) -> DetectorConfig:
    cloned = deepcopy(config)
    cloned.preprocessing = replace(config.preprocessing)
    return cloned

from __future__ import annotations

import pytest

from fiducial_detector.profiles import PROFILE_NAMES, make_profile


def test_profiles_are_constructible_and_valid() -> None:
    for name in PROFILE_NAMES:
        config = make_profile(name)
        config.validate()


def test_unknown_profile_raises_value_error() -> None:
    with pytest.raises(ValueError):
        make_profile("missing")

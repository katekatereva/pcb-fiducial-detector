from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class DetectionStatus(str, Enum):
    SUCCESS = "success"
    INSUFFICIENT_MARKS = "insufficient_marks"
    NOT_FOUND = "not_found"
    TOO_MANY_CANDIDATES = "too_many_candidates"
    PROCESSING_ERROR = "processing_error"


@dataclass(frozen=True)
class SearchArea:
    x: int
    y: int
    width: int
    height: int

    @classmethod
    def parse(cls, value: str) -> "SearchArea":
        parts = [part.strip() for part in value.split(",")]
        if len(parts) != 4:
            raise ValueError("ROI must have format x,y,width,height")
        x, y, width, height = [int(part) for part in parts]
        if width <= 0 or height <= 0:
            raise ValueError("ROI width and height must be positive")
        return cls(x=x, y=y, width=width, height=height)

    def clamp(self, image_width: int, image_height: int) -> "SearchArea":
        x = min(max(0, int(self.x)), image_width)
        y = min(max(0, int(self.y)), image_height)
        right = min(max(x, int(self.x + self.width)), image_width)
        bottom = min(max(y, int(self.y + self.height)), image_height)
        return SearchArea(x=x, y=y, width=max(0, right - x), height=max(0, bottom - y))

    def scaled(self, scale: float) -> "SearchArea":
        return SearchArea(
            x=int(round(self.x * scale)),
            y=int(round(self.y * scale)),
            width=int(round(self.width * scale)),
            height=int(round(self.height * scale)),
        )

    def contains(self, x: float, y: float) -> bool:
        return self.x <= x < self.x + self.width and self.y <= y < self.y + self.height

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass
class CandidateFeatures:
    x: float
    y: float
    radius: float
    diameter: float
    area: float
    perimeter: float
    circularity: float
    contrast: float
    ring_foreground_ratio: float
    score: float
    bbox: tuple[float, float, float, float]
    source: str = "contour"
    rejection_reasons: list[str] = field(default_factory=list)

    @property
    def accepted(self) -> bool:
        return not self.rejection_reasons

    def to_mark(self) -> "FiducialMark":
        return FiducialMark(
            x=self.x,
            y=self.y,
            radius=self.radius,
            diameter=self.diameter,
            area=self.area,
            perimeter=self.perimeter,
            circularity=self.circularity,
            contrast=self.contrast,
            score=self.score,
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["accepted"] = self.accepted
        return payload


@dataclass
class FiducialMark:
    x: float
    y: float
    radius: float
    diameter: float
    area: float
    perimeter: float
    circularity: float
    contrast: float
    score: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass
class DetectionResult:
    status: DetectionStatus
    message: str
    marks: list[FiducialMark] = field(default_factory=list)
    candidates: list[CandidateFeatures] = field(default_factory=list)
    image_path: str | None = None
    search_area: SearchArea | None = None
    total_candidates: int = 0
    filtered_candidates: int = 0
    ranked_candidates: int = 0

    @property
    def count(self) -> int:
        return len(self.marks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "image": self.image_path,
            "status": self.status.value,
            "message": self.message,
            "count": self.count,
            "points": [[mark.x, mark.y] for mark in self.marks],
            "marks": [mark.to_dict() for mark in self.marks],
            "total_candidates": self.total_candidates,
            "filtered_candidates": self.filtered_candidates,
            "ranked_candidates": self.ranked_candidates,
            "search_area": self.search_area.to_dict() if self.search_area else None,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
        }

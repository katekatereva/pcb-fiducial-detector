from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .batch import BatchSummary


def build_annotation_template(summary: BatchSummary) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []

    for item in summary.items:
        result_path = Path(item.json_path)
        points: list[list[float]] = []
        if result_path.exists():
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            points = payload.get("points", [])

        entries.append(
            {
                "image": Path(item.image).name,
                "fiducials": points,
                "verified": False,
                "source_status": item.status,
                "source_result": item.json_path,
                "note": "Проверить координаты вручную перед использованием как эталонной разметки.",
            }
        )

    return entries


def save_annotation_template(path: str | Path, summary: BatchSummary) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    template = build_annotation_template(summary)
    path.write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")
    return path

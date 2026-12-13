"""Workspace paths and structured CSV/JSON persistence helpers."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data"
SLIDES_ROOT = PROJECT_ROOT / "slides"
ARTICLES_ROOT = PROJECT_ROOT.parent / "papers"


def ensure_dir(path: Path) -> Path:
    """Create directory (and parents) if missing and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_rows_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> Path:
    """Write a sequence of dictionaries to CSV with stable column order."""
    row_list = list(rows)
    if not row_list:
        raise ValueError(f"Cannot write empty CSV to {path}")
    ensure_dir(path.parent)
    fieldnames = list(row_list[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(row_list)
    return path


def save_json(path: Path, payload: Any) -> Path:
    """Serialize structured experiment metadata/results to pretty JSON."""
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path

"""Shared data loading and output paths for model-validation scripts."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parents[2]
OUT = BASE / "model_artifacts" / "model_validation"
OUT.mkdir(parents=True, exist_ok=True)


def load_modeling_dataset() -> pd.DataFrame:
    """Load the supplied 3,399-core dataset and derive the training latitude bins."""
    data = pd.read_csv(BASE / "data" / "modeling_dataset.csv")
    data["lat_bin"] = pd.cut(
        data["latitude"], bins=np.arange(-90, 100, 10), labels=False
    )
    return data


def save_json(data: dict, filename: str) -> Path:
    path = OUT / filename
    with path.open("w", encoding="utf-8") as file:
        json.dump(_to_native(data), file, ensure_ascii=False, indent=2)
    return path


def _to_native(value):
    if isinstance(value, dict):
        return {key: _to_native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_native(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value

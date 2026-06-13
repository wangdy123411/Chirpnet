from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_split(path: str | Path) -> dict[str, Any]:
    split_path = Path(path)
    with split_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    payload["_split_path"] = str(split_path)
    return payload


def split_sample_ids(payload: dict[str, Any], split_name: str) -> list[str]:
    return list(payload.get(f"{split_name}_sample_ids", []))


def split_case_ids(payload: dict[str, Any], split_name: str) -> list[str]:
    return list(payload.get(f"{split_name}_case_ids", []))

from __future__ import annotations

import importlib.util
from pathlib import Path


_legacy_path = Path(__file__).resolve().parents[1] / "utils.py"
_spec = importlib.util.spec_from_file_location("_demod_legacy_utils", _legacy_path)
if _spec is None or _spec.loader is None:
    raise ImportError(f"Cannot load legacy utils module from {_legacy_path}")
_legacy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_legacy)

for _name in dir(_legacy):
    if not _name.startswith("_"):
        globals()[_name] = getattr(_legacy, _name)

__all__ = [_name for _name in globals() if not _name.startswith("_")]

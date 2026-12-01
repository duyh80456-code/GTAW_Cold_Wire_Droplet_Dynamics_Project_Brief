"""Make the cloned third-party repositories importable (see scripts/fetch_third_party.sh)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY = ROOT / "third_party"


def add(name: str) -> Path:
    path = THIRD_PARTY / name
    if not path.exists():
        raise ImportError(
            f"third_party/{name} not found. Run scripts/fetch_third_party.sh first."
        )
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path

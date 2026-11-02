from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any


def stable_seed(base_seed: int, *parts: Any) -> int:
    """Create a deterministic 32-bit seed independent of Python's salted hash()."""
    payload = "|".join([str(base_seed), *map(str, parts)]).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], "little", signed=False)


def ensure_dirs(*paths: Path) -> None:
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)

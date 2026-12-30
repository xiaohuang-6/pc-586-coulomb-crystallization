"""Shared runtime guards and deterministic JSON serialization helpers for PC-586."""
import hashlib
import json
import os
import sys
from pathlib import Path


def enforce_debug_mode() -> None:
    """Refuse Python optimization flags (-O, -OO, PYTHONOPTIMIZE)."""
    if (not __debug__) or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
        sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is forbidden.\n")
        sys.exit(2)


def write_json(path: Path, payload: dict) -> str:
    """Write canonical sorted-key UTF-8 JSON and return its SHA-256 hex digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def arb_str(x, digits: int = 35) -> str:
    """Format a python-flint arb midpoint cleanly to the requested significant digits."""
    return x.str(digits, radius=False)


def arb_rad_str(x) -> str:
    """Format a python-flint arb radius bound in scientific notation."""
    return f"{float(x.rad()):.3e}"

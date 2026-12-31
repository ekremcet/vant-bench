"""Checkout and data path discovery for vant-bench."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def repo_root() -> Path | None:
    """Return the repository root when running inside a checkout, or ``None`` if installed standalone."""
    candidates = [Path(os.environ["VANT_BENCH_ROOT"])] if os.environ.get("VANT_BENCH_ROOT") else []
    candidates += [Path(__file__).resolve().parents[1], Path.cwd()]
    for path in candidates:
        if (path / "vant_bench").is_dir() and (path / "scenarios" / "schema.json").is_file():
            return path
    return None


def require_repo() -> Path:
    root = repo_root()
    if root is None:
        raise SystemExit(
            "vant-bench: this command needs a checkout of the repository. "
            "Run it from the repository root or set VANT_BENCH_ROOT."
        )
    return root


def add_repo_to_path() -> Path:
    """Ensure the repository root (for ``harness`` and ``examples``) is importable."""
    root = require_repo()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def find_opus_lib() -> Path:
    """Locate the native libopus 1.6.1 shared library (with DRED and Deep PLC)."""
    for env_var in ("VANT_BENCH_OPUS_LIB", "STAGE0_OPUS_LIB"):
        val = os.environ.get(env_var)
        if val:
            return Path(val)
    root = repo_root() or Path(__file__).resolve().parents[1]
    candidates = [
        root / "third_party" / "opus" / "build" / "libopus.dylib",
        root / "third_party" / "opus" / "build" / "libopus.so",
        Path("/opt/opus/lib/libopus.so"),
        Path("/opt/opus/lib/libopus.dylib"),
    ]
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]

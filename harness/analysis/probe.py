"""Loss, burst lengths in time, and one-way delay from a probe record."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import evt


def analyse(path: Path, sent: int, pps: float) -> dict:
    """``sent``: packets that the sender emitted; ``pps``: probe rate."""
    record = evt.probe(path)
    interval_ms = 1000.0 / pps
    got = np.zeros(sent, dtype=bool)
    seq = record["seq"][record["seq"] < sent]
    got[seq] = True
    lost = ~got
    edges = np.diff(np.concatenate([[0], lost.astype(np.int8), [0]]))
    runs = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    delay = (record["recv"].astype(np.int64) - record["send"].astype(np.int64)) / 1e6
    order = np.argsort(record["recv"], kind="stable")
    reordered = int((np.diff(record["seq"][order].astype(np.int64)) < 0).sum()) if len(record) > 1 else 0
    out = {
        "sent": int(sent), "received": int(got.sum()), "loss": float(lost.mean()) if sent else 0.0,
        "pps": pps, "bursts": int(len(runs)),
        "mean_burst_ms": float(runs.mean() * interval_ms) if len(runs) else 0.0,
        "median_burst_ms": float(np.median(runs) * interval_ms) if len(runs) else 0.0,
        "max_burst_ms": float(runs.max() * interval_ms) if len(runs) else 0.0,
        "reordered": reordered,
    }
    if len(delay):
        for name, q in (("min", 0), ("p05", 5), ("p50", 50), ("p95", 95), ("p99", 99), ("max", 100)):
            out[f"delay_{name}_ms"] = float(np.percentile(delay, q))
    return out

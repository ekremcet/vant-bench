"""Community submission kit: strict schemas, 4-track runner, verifier, and scaffold.

Public entry points used by the ``vant-bench submit`` command:

``init_submission(directory, track, ...)``
    Scaffold ``submission.yaml``, a runnable starter plug-in, and ``README.md``.
``run_submission(directory, suite, out_dir, mode)``
    Execute a contributor plug-in end to end and emit ``predictions.jsonl`` or a
    validated trace archive plus ``result_bundle.json`` with a deterministic
    ``bundle_sha256``.
``verify_submission(target, strict)``
    Validate schemas, hash, coverage, hygiene, badges, and deterministically
    recompute metrics from raw predictions, validated traces, or committed CSV
    source provenance.

The runner and verifier are CPU only and need no model, no network, and no API key.
"""

from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import importlib
import importlib.util
import inspect
import io
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from . import __version__, guard, text, toolcalls
from .paths import add_repo_to_path, repo_root
from .schema import FrameTrace, validate_trace_dir, write_manifest, write_run

SCHEMA_VERSION = "1.1"
STACK_CONFIG_SECTIONS = ("media", "sender", "receiver", "transport", "playout_sync")
STACK_CONFIG_REQUIRED_TRACKS = ("transport", "codec")
TRACKS = ("agent", "codec", "steering", "transport")
ACCESS = ("open", "api")
SUITES = ("smoke", "core", "extended", "full")
BADGES = ("verified_open", "self_reported_api")
DATASET_REPO = "VANT-Bench/vant-bench"
DATASET_SHA256 = "65120a989f92bc2f1e207c52603269febdf998e5e4857443936b56914d2126d7"
LEADERBOARD_URL = "https://huggingface.co/spaces/VANT-Bench/vant-bench-leaderboard"
GITHUB_URL = "https://github.com/ekremcet/vant-bench"
DATASET_URL = "https://huggingface.co/datasets/VANT-Bench/vant-bench"

CANONICAL_REGIMES: dict[str, str] = {
    "burst_240ms": "Burst 240 ms",
    "uplink_32kbps": "32 kbit/s Uplink",
    "shared_pfifo": "Shared Packet FIFO",
    "handover_1200ms": "1.2 s Handover",
    "full_duplex": "Full-Duplex",
    "closed_loop_steering": "Closed-Loop Steering",
    "two_hop_moqt": "Two-Hop MOQT",
    "multiturn_noisy": "Multi-Turn & Noisy Multilingual",
}
REGIME_ORDER = list(CANONICAL_REGIMES)
METRIC_KEYS = ("wer_pct", "exact_tool_pct", "latency_p95_ms", "wire_kbps", "guarded_rate_pct",
               "delivery_pct", "clip_count", "trace_checks")
SUITE_MIN_CLIPS = {"smoke": 3, "core": 4, "extended": 6, "full": 8}

_REQUIRED: dict[tuple[str, str], list[str]] = {
    ("transport", "smoke"): ["burst_240ms", "uplink_32kbps"],
    ("transport", "core"): ["burst_240ms", "uplink_32kbps", "shared_pfifo", "handover_1200ms"],
    ("transport", "extended"): ["burst_240ms", "uplink_32kbps", "shared_pfifo", "handover_1200ms"],
    ("transport", "full"): list(REGIME_ORDER),
    ("codec", "smoke"): ["burst_240ms", "uplink_32kbps"],
    ("codec", "core"): ["burst_240ms", "uplink_32kbps", "shared_pfifo", "full_duplex"],
    ("codec", "extended"): ["burst_240ms", "uplink_32kbps", "shared_pfifo", "full_duplex"],
    ("codec", "full"): list(REGIME_ORDER),
    ("agent", "smoke"): ["burst_240ms", "uplink_32kbps"],
    ("agent", "core"): ["burst_240ms", "uplink_32kbps", "shared_pfifo", "full_duplex"],
    ("agent", "extended"): ["burst_240ms", "uplink_32kbps", "shared_pfifo", "full_duplex"],
    ("agent", "full"): list(REGIME_ORDER),
    ("steering", "smoke"): ["closed_loop_steering"],
    ("steering", "core"): ["closed_loop_steering"],
    ("steering", "extended"): ["closed_loop_steering"],
    ("steering", "full"): ["closed_loop_steering"],
}

PROFILE_TO_REGIME = {
    "burst_240ms": "burst_240ms", "burst_10_240ms": "burst_240ms",
    "uplink_32kbps": "uplink_32kbps", "cap_32kbps": "uplink_32kbps",
    "shared_pfifo": "shared_pfifo", "shared_1500kbps_pfifo": "shared_pfifo",
    "handover_1200ms": "handover_1200ms",
    "full_duplex": "full_duplex",
    "closed_loop_steering": "closed_loop_steering",
    "two_hop_moqt": "two_hop_moqt",
    "multiturn_noisy": "multiturn_noisy",
    "clean": "clean",
}

AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".pcm", ".aac", ".m4a", ".webm", ".aiff", ".aif"}
_TEXT_SUFFIXES = {".yaml", ".yml", ".json", ".jsonl", ".py", ".md", ".txt", ".csv", ".sh", ".toml",
                  ".cfg", ".ini", ".html", ".js", ".css", ".dockerfile", ""}
_SECRET_PATTERNS = [
    ("OpenAI-style API key", re.compile(r"sk-[A-Za-z0-9_-]{16,}")),
    ("Hugging Face token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
    ("GitHub token", re.compile(r"(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{20,}")),
    ("AWS access key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("hard-coded credential", re.compile(
        r"(?i)(?:api[_-]?key|secret|password|token)\s*[:=]\s*['\"][A-Za-z0-9_\-]{12,}['\"]")),
]
_LOCAL_PATH_PATTERNS = [
    ("absolute user home path", re.compile(
        "(" + re.escape("/" + "Users" + "/") + "|" + re.escape("/" + "home" + "/") + "|" + re.escape("C:" + "\\" + "Users") + "|"
        + re.escape("/Volumes") + "/|" + re.escape("file:///") + ")")),
]


class SubmissionError(RuntimeError):
    """An actionable failure of a submission command."""


# ---------------------------------------------------------------------------------------------------------- loading
def _schemas_dir() -> Path:
    candidates = [Path(__file__).resolve().parents[1] / "schemas", Path.cwd() / "schemas"]
    root = repo_root()
    if root is not None:
        candidates.insert(0, root / "schemas")
    for path in candidates:
        if (path / "submission.schema.json").is_file() and (path / "result_bundle.schema.json").is_file():
            return path
    raise SubmissionError("schemas/submission.schema.json not found; run from the repository checkout or install the package "
                          "with its schemas/ directory")


def load_schema(name: str) -> dict:
    return json.loads((_schemas_dir() / name).read_text())


def _validator(name: str):
    from jsonschema import Draft202012Validator

    return Draft202012Validator(load_schema(name))


def schema_errors(instance: Any, schema_name: str, label: str | None = None) -> list[str]:
    label = label or schema_name
    out = []
    try:
        validator = _validator(schema_name)
    except SubmissionError as error:
        return [str(error)]
    for problem in sorted(validator.iter_errors(instance), key=lambda e: list(e.absolute_path)):
        where = "/".join(str(x) for x in problem.absolute_path) or "<root>"
        out.append(f"{label}: schema error at {where}: {problem.message}")
    return out


def load_yaml(path: Path) -> Any:
    try:
        return yaml.safe_load(path.read_text())
    except FileNotFoundError as error:
        raise SubmissionError(f"{path}: file does not exist") from error
    except yaml.YAMLError as error:
        raise SubmissionError(f"{path}: invalid YAML ({error})") from error


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError as error:
        raise SubmissionError(f"{path}: file does not exist") from error
    except json.JSONDecodeError as error:
        raise SubmissionError(f"{path}: invalid JSON ({error})") from error


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def compute_bundle_sha256(bundle: dict) -> str:
    """Deterministic SHA-256 over the canonical JSON of a bundle without ``bundle_sha256``."""
    body = {key: value for key, value in bundle.items() if key != "bundle_sha256"}
    return sha256_bytes(_canonical_json(body).encode("utf-8"))


def _r4(value: float) -> float:
    return round(float(value), 4)


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return _r4(ordered[index])


def _metric_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)) <= 1e-6
    return left == right


# ---------------------------------------------------------------------------------------------------------- coverage
def required_regimes(track: str, suite: str) -> list[str]:
    try:
        return list(_REQUIRED[(track, suite)])
    except KeyError as error:
        raise SubmissionError(f"unknown track/suite pair {track!r}/{suite!r}") from error


def check_coverage(bundle: dict) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    suite = bundle.get("suite")
    track = bundle.get("track")
    if suite not in SUITES or track not in TRACKS:
        return errors, warnings
    required = required_regimes(track, suite)
    minimum = SUITE_MIN_CLIPS[suite]
    regimes = bundle.get("regimes") or {}
    missing = [name for name in required if name not in regimes]
    if missing:
        errors.append(f"coverage: suite {suite!r} for track {track!r} requires regimes {', '.join(required)}; "
                      f"missing {', '.join(missing)} (blocks cherry-picking)")
    if suite == "extended" and track in ("transport", "codec", "agent") and len(regimes) < 6:
        errors.append(f"coverage: suite 'extended' for track {track!r} requires at least 6 canonical regimes; "
                      f"found {len(regimes)} ({', '.join(sorted(regimes))})")
    for name, metrics in regimes.items():
        clips = metrics.get("clip_count", 0) if isinstance(metrics, dict) else 0
        if not isinstance(clips, int) or clips < minimum:
            errors.append(f"coverage: regime {name!r} has clip_count {clips!r} below the {suite!r} minimum of {minimum} "
                          "(blocks cherry-picking)")
    return errors, warnings


# ---------------------------------------------------------------------------------------------------------- hygiene
def _scan_hygiene(directory: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    if not directory.is_dir():
        return errors, warnings
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(directory).as_posix()
        if path.suffix.lower() in AUDIO_SUFFIXES:
            errors.append(f"hygiene: raw audio file {rel!r} is not allowed in a submission "
                          "(commit only predictions, traces, and code)")
            continue
        if path.suffix.lower() not in _TEXT_SUFFIXES and path.name != "Dockerfile":
            continue
        if path.stat().st_size > 4 * 1024 * 1024:
            warnings.append(f"hygiene: skipped large text file {rel!r} ({path.stat().st_size} bytes)")
            continue
        try:
            content = path.read_text(errors="replace")
        except OSError:
            continue
        for label, pattern in _SECRET_PATTERNS:
            if pattern.search(content):
                errors.append(f"hygiene: possible secret ({label}) in {rel!r}; remove credentials before submitting")
        for label, pattern in _LOCAL_PATH_PATTERNS:
            if pattern.search(content):
                errors.append(f"hygiene: local absolute path ({label}) leaked in {rel!r}; use repository-relative paths")
    return errors, warnings


# ---------------------------------------------------------------------------------------------------------- recompute
def _normalize_call(call: Any) -> dict:
    if not isinstance(call, dict):
        raise SubmissionError(f"tool call is not an object: {call!r}")
    function = call.get("function", call.get("name"))
    if isinstance(function, dict):
        call, function = function, function.get("name")
    args = call.get("args", call.get("arguments", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {}
    if not isinstance(function, str) or not isinstance(args, dict):
        raise SubmissionError(f"tool call must have a function name and args object: {call!r}")
    return {"function": function, "args": args}


def _normalize_calls(calls: Any) -> list[dict]:
    if calls is None:
        return []
    if isinstance(calls, str):
        return toolcalls.parse_calls(calls)
    if not isinstance(calls, list):
        raise SubmissionError(f"tool adapter returned {type(calls).__name__}, expected a list of calls")
    return [_normalize_call(call) for call in calls]


def _recompute_cascaded(rows: list[dict]) -> dict:
    pairs, exact, words_total = [], 0, 0
    for row in rows:
        reference = str(row["reference"])
        hypothesis = str(row["hypothesis"])
        pairs.append((reference, hypothesis))
        exact += int(toolcalls.score_calls(row.get("expected_calls", []), row.get("predicted_calls", []))["tool_call_exact"])
        words_total += len(text.words(reference))
    if not rows:
        return {}
    return {"wer_pct": _r4(100.0 * text.wer(pairs)), "exact_tool_pct": _r4(100.0 * exact / len(rows)),
            "clip_count": len(rows)}


def _recompute_full_duplex(rows: list[dict]) -> dict:
    if not rows:
        return {}
    addressed, delivery = 0, []
    for row in rows:
        transcript = str(row.get("agent_transcript", ""))
        context = str(row.get("context_text", ""))
        interrupt = str(row.get("interrupt_text", ""))
        is_control = bool(row.get("is_control", False))
        if not is_control and interrupt and guard.topic_hit(transcript, context, interrupt):
            addressed += 1
        if "lost_fraction" in row:
            delivery.append(1.0 - float(row["lost_fraction"]))
    metrics = {"guarded_rate_pct": _r4(100.0 * addressed / len(rows)), "clip_count": len(rows)}
    if delivery:
        metrics["delivery_pct"] = _r4(100.0 * sum(delivery) / len(delivery))
    return metrics


def _recompute_codec(rows: list[dict]) -> dict:
    if not rows:
        return {}
    pairs = [(str(row["reference"]), str(row["hypothesis"])) for row in rows]
    frames = sum(int(row["frames_total"]) for row in rows)
    delivered = sum(int(row["frames_delivered"]) for row in rows)
    packets = sum(int(row["packet_bytes"]) for row in rows)
    duration = sum(float(row["duration_s"]) for row in rows)
    latencies = [float(v) for row in rows for v in row.get("latencies_ms", [])]
    return {
        "wer_pct": _r4(100.0 * text.wer(pairs)),
        "delivery_pct": _r4(100.0 * delivered / frames) if frames else 0.0,
        "wire_kbps": _r4(packets * 8.0 / duration / 1000.0) if duration > 0 else 0.0,
        "latency_p95_ms": _p95(latencies),
        "clip_count": len(rows),
    }


def _recompute_steering(rows: list[dict]) -> dict:
    if not rows:
        return {}
    errors = sum(float(row["wer_errors"]) for row in rows)
    ref_words = sum(float(row["ref_words"]) for row in rows)
    exact = sum(float(row["tool_call_exact"]) for row in rows)
    wire = sum(float(row["wire_kbps"]) for row in rows)
    offered = sum(float(row["offered_kbps"]) for row in rows)
    delivered = sum(float(row["delivered_kbps"]) for row in rows)
    latencies = [float(v) for row in rows for v in row.get("latencies_ms", [])]
    return {
        "wer_pct": _r4(100.0 * errors / ref_words) if ref_words else 0.0,
        "exact_tool_pct": _r4(100.0 * exact / len(rows)),
        "wire_kbps": _r4(wire / len(rows)),
        "delivery_pct": _r4(100.0 * delivered / offered) if offered else 0.0,
        "latency_p95_ms": _p95(latencies),
        "clip_count": len(rows),
    }


def recompute_predictions(predictions_path: Path) -> tuple[dict[str, dict], list[str]]:
    """Recompute per-regime metrics from raw ``predictions.jsonl`` rows."""
    errors: list[str] = []
    grouped: dict[str, list[dict]] = {}
    try:
        lines = predictions_path.read_text().splitlines()
    except OSError as error:
        return {}, [f"predictions: cannot read {predictions_path.name}: {error}"]
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            errors.append(f"predictions.jsonl line {number}: invalid JSON ({error})")
            continue
        if not isinstance(row, dict) or "regime" not in row or "kind" not in row:
            errors.append(f"predictions.jsonl line {number}: missing regime or kind")
            continue
        grouped.setdefault(str(row["regime"]), []).append(row)
    out: dict[str, dict] = {}
    for regime, rows in grouped.items():
        kinds = {row["kind"] for row in rows}
        if len(kinds) != 1:
            errors.append(f"predictions.jsonl regime {regime!r}: mixes row kinds {sorted(kinds)}")
            continue
        kind = next(iter(kinds))
        try:
            if kind == "cascaded":
                metrics = _recompute_cascaded(rows)
            elif kind == "full_duplex":
                metrics = _recompute_full_duplex(rows)
            elif kind == "codec":
                metrics = _recompute_codec(rows)
            elif kind == "steering":
                metrics = _recompute_steering(rows)
            else:
                errors.append(f"predictions.jsonl regime {regime!r}: unknown kind {kind!r}")
                continue
        except (KeyError, TypeError, ValueError) as error:
            errors.append(f"predictions.jsonl regime {regime!r}: cannot recompute {kind} metrics ({error})")
            continue
        out[regime] = metrics
    return out, errors


def recompute_traces(traces_dir: Path) -> tuple[dict[str, dict], int, list[str]]:
    """Validate a trace archive and deterministically recompute per-regime transport metrics."""
    errors: list[str] = []
    report = validate_trace_dir(traces_dir)
    if not report.ok:
        for diagnostic in report.errors[:8]:
            errors.append(f"validate-trace: {diagnostic}")
        if len(report.errors) > 8:
            errors.append(f"validate-trace: and {len(report.errors) - 8} more errors")
    manifest_path = traces_dir / "MANIFEST.json"
    if not manifest_path.is_file():
        return {}, report.traces, errors + ["traces: missing MANIFEST.json"]
    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError as error:
        return {}, report.traces, errors + [f"traces: MANIFEST.json invalid ({error})"]
    accum: dict[str, dict] = {}
    for entry in manifest.get("runs", []):
        profile = str(entry.get("profile", ""))
        regime = PROFILE_TO_REGIME.get(profile, profile)
        run_path = traces_dir / str(entry.get("path", ""))
        meta_path = run_path / "meta.json"
        meta = {}
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text())
            except json.JSONDecodeError:
                meta = {}
        frame_ms = float(meta.get("frame_ms", 20.0)) if isinstance(meta.get("frame_ms", 20.0), (int, float)) else 20.0
        payload_bytes = meta.get("payload_bytes_per_frame")
        bucket = accum.setdefault(regime, {"frames": 0, "delivered": 0, "latencies": [], "clips": set(),
                                           "trace_files": 0, "sent_bytes": 0.0, "duration_s": 0.0})
        for trace_name in entry.get("traces", []):
            path = run_path / "traces" / trace_name
            if not path.is_file():
                continue
            trace = FrameTrace.load(path)
            latency = np.asarray(trace.latency[0], dtype=np.float64)
            good = ~np.isnan(latency)
            bucket["frames"] += len(latency)
            bucket["delivered"] += int(good.sum())
            bucket["latencies"].extend(float(v) for v in latency[good])
            if 0 in trace.clip:
                bucket["clips"].update(int(v) for v in np.unique(trace.clip[0]))
            bucket["trace_files"] += 1
            bucket["duration_s"] += len(latency) * frame_ms / 1000.0
            if isinstance(payload_bytes, (int, float)) and payload_bytes > 0:
                bucket["sent_bytes"] += len(latency) * float(payload_bytes)
            elif isinstance(meta.get("wire_kbps"), (int, float)) and meta["wire_kbps"] >= 0:
                bucket["sent_bytes"] += len(latency) * frame_ms / 1000.0 * float(meta["wire_kbps"]) * 1000.0 / 8.0
    out: dict[str, dict] = {}
    for regime, bucket in accum.items():
        metrics = {
            "delivery_pct": _r4(100.0 * bucket["delivered"] / bucket["frames"]) if bucket["frames"] else 0.0,
            "latency_p95_ms": _p95(bucket["latencies"]),
            "clip_count": max(1, len(bucket["clips"])),
            "trace_checks": bucket["trace_files"],
        }
        if bucket["duration_s"] > 0:
            metrics["wire_kbps"] = _r4(bucket["sent_bytes"] * 8.0 / bucket["duration_s"] / 1000.0)
        out[regime] = metrics
    return out, report.traces, errors


def _match_selector(row: dict[str, str], selector: dict) -> bool:
    for key, wanted in selector.items():
        if key not in row:
            return False
        raw = row[key]
        if isinstance(wanted, bool):
            if str(wanted).lower() != raw.strip().lower():
                return False
        elif isinstance(wanted, (int, float)) and not isinstance(wanted, bool):
            try:
                if abs(float(raw) - float(wanted)) > 1e-9:
                    return False
            except ValueError:
                return False
        else:
            if raw != str(wanted):
                return False
    return True


def recompute_source_tables(bundle: dict, provenance: dict) -> tuple[dict[str, dict], list[str]]:
    """Recompute metrics from committed CSV tables recorded in ``provenance.source_tables``."""
    errors: list[str] = []
    out: dict[str, dict] = {}
    root = repo_root()
    for index, entry in enumerate(provenance.get("source_tables") or []):
        where = f"source_tables[{index}]"
        rel = str(entry.get("path", ""))
        if not rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
            errors.append(f"{where}: path {rel!r} must be repository-relative without '..'")
            continue
        if root is None:
            errors.append(f"{where}: source CSV {rel!r} needs the repository checkout")
            continue
        path = root / rel
        if not path.is_file():
            errors.append(f"{where}: source CSV {rel!r} does not exist")
            continue
        digest = sha256_file(path)
        if digest != entry.get("sha256"):
            errors.append(f"{where}: source CSV {rel!r} SHA-256 changed (expected {entry.get('sha256')}, found {digest})")
            continue
        regime = str(entry.get("regime", ""))
        if regime not in (bundle.get("regimes") or {}):
            errors.append(f"{where}: regime {regime!r} is not in the result bundle")
            continue
        try:
            with path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                columns = set(reader.fieldnames or [])
                matches = [row for row in reader if _match_selector(row, entry.get("selector") or {})]
        except OSError as error:
            errors.append(f"{where}: cannot read {rel!r} ({error})")
            continue
        if len(matches) != 1:
            errors.append(f"{where}: selector {entry.get('selector')!r} matched {len(matches)} rows in {rel!r} (needs exactly 1)")
            continue
        row = matches[0]
        bucket = out.setdefault(regime, {})
        for metric, spec in (entry.get("metrics") or {}).items():
            if metric not in METRIC_KEYS:
                errors.append(f"{where}: metric {metric!r} is not a recognised bundle metric")
                continue
            column = str(spec.get("column", ""))
            if column not in columns:
                errors.append(f"{where}: column {column!r} is not in {rel!r}")
                continue
            try:
                value = float(row[column]) * float(spec.get("scale", 1))
            except (TypeError, ValueError):
                errors.append(f"{where}: column {column!r} is not numeric in the selected row")
                continue
            if not math.isfinite(value):
                errors.append(f"{where}: column {column!r} is not finite in the selected row")
                continue
            computed = int(round(value)) if metric == "clip_count" else _r4(value)
            if metric in bucket and not _metric_equal(bucket[metric], computed):
                errors.append(f"{where}: conflicting recomputed values for {regime}.{metric}")
            bucket[metric] = computed
    return out, errors


# ---------------------------------------------------------------------------------------------------------- verify
@dataclass
class VerifyResult:
    target: str
    submission_id: str = ""
    ok: bool = False
    strict: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    bundle: dict | None = None
    submission: dict | None = None

    def format(self, verbose: bool = False) -> str:
        lines = []
        head = f"{'PASS' if self.ok else 'FAIL'} {self.target}"
        if self.submission_id:
            head += f" ({self.submission_id})"
        if self.strict:
            head += " [strict]"
        lines.append(head)
        for warning in self.warnings:
            lines.append(f"  WARN  {warning}")
        for error in self.errors:
            lines.append(f"  FAIL  {error}")
        if self.bundle is not None and self.ok:
            regimes = ", ".join(sorted((self.bundle.get("regimes") or {}).keys()))
            lines.append(f"  badge={self.bundle.get('verified_badge')} suite={self.bundle.get('suite')} "
                         f"sha256={self.bundle.get('bundle_sha256', '')[:12]}... regimes=[{regimes}]")
        return "\n".join(lines)


def _resolve_target(target: str | Path) -> tuple[Path, Path, Path]:
    path = Path(target)
    if path.is_dir():
        directory = path
        submission_path = directory / "submission.yaml"
        bundle_path = directory / "result_bundle.json"
    elif path.is_file():
        bundle_path = path
        directory = path.parent
        submission_path = directory / "submission.yaml"
        if not submission_path.is_file() and (directory.parent / "submission.yaml").is_file():
            submission_path = directory.parent / "submission.yaml"
    else:
        raise SubmissionError(f"{target}: no such file or directory")
    return directory, submission_path, bundle_path


def verify_submission(target: str | Path, strict: bool = False) -> VerifyResult:
    result = VerifyResult(target=str(target), strict=strict)
    errors = result.errors
    warnings = result.warnings
    try:
        directory, submission_path, bundle_path = _resolve_target(target)
    except SubmissionError as error:
        errors.append(str(error))
        return result

    if not submission_path.is_file():
        errors.append(f"submission: missing {submission_path.name} (run `vant-bench submit init <dir> --track ...`)")
        return result
    if not bundle_path.is_file():
        errors.append(f"result bundle: missing {bundle_path.name} (run `vant-bench submit run <dir> --suite smoke`)")
        return result
    try:
        submission = load_yaml(submission_path)
    except SubmissionError as error:
        errors.append(f"submission: {error}")
        return result
    try:
        bundle = load_json(bundle_path)
    except SubmissionError as error:
        errors.append(f"result bundle: {error}")
        return result
    result.submission, result.bundle = submission, bundle
    if isinstance(submission, dict):
        result.submission_id = str(submission.get("id", ""))

    errors.extend(schema_errors(submission, "submission.schema.json", "submission.yaml"))
    errors.extend(schema_errors(bundle, "result_bundle.schema.json", "result_bundle.json"))
    if not isinstance(submission, dict) or not isinstance(bundle, dict):
        return result

    # Cross-field consistency and tamper detection.
    if bundle.get("submission_id") != submission.get("id"):
        errors.append(f"bundle submission_id {bundle.get('submission_id')!r} does not match submission.yaml id "
                      f"{submission.get('id')!r}")
    if bundle.get("track") != submission.get("track"):
        errors.append(f"bundle track {bundle.get('track')!r} does not match submission.yaml track {submission.get('track')!r}")
    if bundle.get("dataset_repo") != DATASET_REPO:
        errors.append(f"dataset_repo must be {DATASET_REPO!r}")
    if bundle.get("dataset_sha256") != DATASET_SHA256:
        errors.append(f"dataset_sha256 must equal the unified archive SHA-256 {DATASET_SHA256} "
                      "(from vant-bench-traces-v1.0.tar.gz)")
    if bundle.get("benchmark_version") != __version__:
        errors.append(f"benchmark_version {bundle.get('benchmark_version')!r} does not match package version {__version__!r}")
    expected_hash = compute_bundle_sha256(bundle)
    if bundle.get("bundle_sha256") != expected_hash:
        errors.append(f"bundle_sha256 mismatch: bundle was modified or tampered with (declared "
                      f"{bundle.get('bundle_sha256')}, recomputed {expected_hash})")

    # Badge assignment: only open, fully verified submissions earn verified_open.
    expected_badge = "verified_open" if submission.get("access") == "open" else "self_reported_api"
    if bundle.get("verified_badge") != expected_badge:
        errors.append(f"verified_badge: submission access {submission.get('access')!r} requires badge "
                      f"{expected_badge!r}, bundle declares {bundle.get('verified_badge')!r}")

    # Stack configuration disclosure check (mandatory for transport/codec in strict verification).
    sub_stack = submission.get("stack_config")
    bundle_stack = bundle.get("stack_config")
    if sub_stack is not None and bundle_stack is not None and sub_stack != bundle_stack:
        errors.append("stack_config: result_bundle.json stack_config does not match submission.yaml stack_config")
    if submission.get("track") in STACK_CONFIG_REQUIRED_TRACKS:
        if not isinstance(sub_stack, dict):
            msg = (
                f"stack_config: track {submission.get('track')!r} requires structured stack_config disclosure "
                f"({', '.join(STACK_CONFIG_SECTIONS)}) in submission.yaml"
            )
            if strict:
                errors.append(msg)
            else:
                warnings.append(msg)
        else:
            missing_sections = [
                sec for sec in STACK_CONFIG_SECTIONS
                if not isinstance(sub_stack.get(sec), dict) or not sub_stack.get(sec)
            ]
            if missing_sections:
                msg = (
                    f"stack_config: track {submission.get('track')!r} requires non-empty sections "
                    f"{', '.join(missing_sections)}"
                )
                if strict:
                    errors.append(msg)
                else:
                    warnings.append(msg)
        if strict and sub_stack is not None and bundle_stack is None:
            errors.append("stack_config: result_bundle.json must copy stack_config from submission.yaml (rerun submit run)")

    # Coverage.
    coverage_errors, _ = check_coverage(bundle)
    errors.extend(coverage_errors)

    # Hygiene scan (secrets, raw audio, local absolute leaks).
    hygiene_errors, hygiene_warnings = _scan_hygiene(directory)
    errors.extend(hygiene_errors)
    warnings.extend(hygiene_warnings)

    # Deterministic recomputation from raw artifacts and/or committed source CSV tables.
    recomputed: dict[str, dict] = {}
    trace_counts: dict[str, int] = {}
    raw_present = False
    predictions_path = directory / "predictions.jsonl"
    traces_dir = directory / "traces"
    if predictions_path.is_file():
        raw_present = True
        pred_metrics, pred_errors = recompute_predictions(predictions_path)
        errors.extend(pred_errors)
        for regime, metrics in pred_metrics.items():
            recomputed.setdefault(regime, {}).update(metrics)
    if traces_dir.is_dir():
        raw_present = True
        trace_metrics, _, trace_errors = recompute_traces(traces_dir)
        errors.extend(trace_errors)
        for regime, metrics in trace_metrics.items():
            trace_counts[regime] = int(metrics.get("trace_checks", 0))
            recomputed.setdefault(regime, {}).update(metrics)

    provenance = bundle.get("provenance") if isinstance(bundle.get("provenance"), dict) else {}
    for index, artifact in enumerate(provenance.get("artifacts") or []):
        rel = str(artifact.get("path", ""))
        where = f"artifact[{index}]"
        if not rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
            errors.append(f"{where}: path {rel!r} must be relative to the submission directory")
            continue
        artifact_path = directory / rel
        if not artifact_path.is_file():
            errors.append(f"{where}: raw artifact {rel!r} is missing; rerun `vant-bench submit run`")
            continue
        digest = sha256_file(artifact_path)
        if digest != artifact.get("sha256"):
            errors.append(f"{where}: raw artifact {rel!r} SHA-256 mismatch "
                          f"(declared {artifact.get('sha256')}, found {digest}); raw output was modified")
    source_tables = provenance.get("source_tables") or []
    if source_tables:
        source_metrics, source_errors = recompute_source_tables(bundle, provenance)
        errors.extend(source_errors)
        for regime, metrics in source_metrics.items():
            bucket = recomputed.setdefault(regime, {})
            for key, value in metrics.items():
                if key in bucket and not _metric_equal(bucket[key], value):
                    errors.append(f"recompute: conflicting values for {regime}.{key} (raw artifacts vs source CSV)")
                bucket[key] = value

    # Compare every declared metric against deterministic recomputation.
    regimes = bundle.get("regimes") if isinstance(bundle.get("regimes"), dict) else {}
    declared_overall = bundle.get("recomputed_metrics_match")
    actual_overall = True
    for regime, metrics in regimes.items():
        if not isinstance(metrics, dict):
            continue
        bucket = dict(recomputed.get(regime, {}))
        expected_trace_checks = int(trace_counts.get(regime, 0))
        declared_trace_checks = metrics.get("trace_checks")
        if declared_trace_checks != expected_trace_checks:
            errors.append(f"recompute: regime {regime!r} trace_checks is {declared_trace_checks!r}; validated trace files "
                          f"give {expected_trace_checks}")
        bucket["trace_checks"] = expected_trace_checks
        declared_metrics = {key: value for key, value in metrics.items() if key != "recomputed_metrics_match"}
        mismatches: list[str] = []
        if not bucket:
            if strict:
                errors.append(f"recompute: regime {regime!r} has no raw predictions, validated traces, or source_tables "
                              "provenance; strict verification cannot recompute it")
            else:
                warnings.append(f"recompute: regime {regime!r} has no deterministic recomputation evidence")
            actual_regime = False
        else:
            for key in sorted(declared_metrics):
                if key == "trace_checks":
                    continue
                if key not in bucket:
                    mismatches.append(f"{key}: not covered by deterministic recomputation")
                elif not _metric_equal(declared_metrics[key], bucket[key]):
                    mismatches.append(f"{key}: bundle has {declared_metrics[key]!r}, recomputed {bucket[key]!r}")
            for key in sorted(set(bucket) - set(declared_metrics)):
                mismatches.append(f"{key}: recomputed {bucket[key]!r} is missing from the bundle regime")
            actual_regime = not mismatches
        if mismatches:
            for mismatch in mismatches:
                errors.append(f"recompute: regime {regime!r}: {mismatch}")
        declared_regime = bool(metrics.get("recomputed_metrics_match"))
        if declared_regime != actual_regime:
            errors.append(f"recompute: regime {regime!r} declares recomputed_metrics_match={declared_regime}, "
                          f"deterministic recomputation gives {actual_regime}")
        actual_overall = actual_overall and actual_regime
    if declared_overall != actual_overall:
        errors.append(f"recompute: bundle declares recomputed_metrics_match={declared_overall}, "
                      f"deterministic recomputation gives {actual_overall}")
    if strict and not actual_overall:
        # Ensure strict mode never passes without a full deterministic match.
        if not any("strict verification cannot recompute" in e or "recomputed_metrics_match" in e or "recompute:" in e
                   for e in errors):
            errors.append("recompute: strict verification requires a full deterministic metrics match")
    if not raw_present and not source_tables and strict:
        errors.append("recompute: strict verification requires raw predictions.jsonl, validated traces, or committed "
                      "source_tables provenance")

    if strict and warnings:
        errors.extend(f"strict: {warning}" for warning in warnings)
    result.ok = not errors
    return result


# ---------------------------------------------------------------------------------------------------------- canonical data
CANONICAL_CLIPS = [
    {"name": "ecommerce_11", "domain": "ecommerce_support",
     "text": "Hello, could you track my order? The order ID is A B C 1 2 3.",
     "calls": [{"function": "track_order", "args": {"order_id": "ABC123"}}],
     "schemas": [{"type": "function", "function": {"name": "track_order",
                  "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}}}}],
     "critical_word": 12},
    {"name": "travel_07", "domain": "travel_identity",
     "text": "I want to fly to Tokyo on July 15th, please look for flights.",
     "calls": [{"function": "search_flights", "args": {"destination": "Tokyo", "date": "July 15"}}],
     "schemas": [{"type": "function", "function": {"name": "search_flights",
                  "parameters": {"type": "object", "properties": {"destination": {"type": "string"},
                                                                  "date": {"type": "string"}}}}}],
     "critical_word": 5},
    {"name": "finance_11", "domain": "finance_billing",
     "text": "Please change my mortgage autopay so that it uses the savings account.",
     "calls": [{"function": "modify_autopay", "args": {"bill_type": "mortgage", "source_account": "savings"}}],
     "schemas": [{"type": "function", "function": {"name": "modify_autopay",
                  "parameters": {"type": "object", "properties": {"bill_type": {"type": "string"},
                                                                  "source_account": {"type": "string"}}}}}],
     "critical_word": 3},
    {"name": "weather_04", "domain": "weather",
     "text": "What is the weather in Istanbul tomorrow morning?",
     "calls": [{"function": "get_weather", "args": {"city": "Istanbul", "when": "tomorrow"}}],
     "schemas": [{"type": "function", "function": {"name": "get_weather",
                  "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                                  "when": {"type": "string"}}}}}]},
    {"name": "calendar_02", "domain": "calendar",
     "text": "Create an event with the dentist on Friday at 3 PM.",
     "calls": [{"function": "create_event", "args": {"title": "dentist", "day": "Friday", "time": "3 PM"}}],
     "schemas": [{"type": "function", "function": {"name": "create_event",
                  "parameters": {"type": "object", "properties": {"title": {"type": "string"},
                                                                  "day": {"type": "string"},
                                                                  "time": {"type": "string"}}}}}]},
    {"name": "restaurant_09", "domain": "restaurant",
     "text": "Book a table for four people at Luigi under the name Alex at 7 PM.",
     "calls": [{"function": "book_table", "args": {"party_size": 4, "place": "Luigi", "name": "Alex",
                                                   "time": "7 PM"}}],
     "schemas": [{"type": "function", "function": {"name": "book_table",
                  "parameters": {"type": "object", "properties": {"party_size": {"type": "integer"},
                                                                  "place": {"type": "string"},
                                                                  "name": {"type": "string"},
                                                                  "time": {"type": "string"}}}}}]},
    {"name": "music_05", "domain": "music",
     "text": "Play some quiet jazz music for the evening.",
     "calls": [{"function": "play_music", "args": {"genre": "jazz", "mood": "quiet"}}],
     "schemas": [{"type": "function", "function": {"name": "play_music",
                  "parameters": {"type": "object", "properties": {"genre": {"type": "string"},
                                                                  "mood": {"type": "string"}}}}}]},
    {"name": "notes_03", "domain": "notes",
     "text": "Set a reminder to call mom at 6 PM today.",
     "calls": [{"function": "set_reminder", "args": {"task": "call mom", "time": "6 PM"}}],
     "schemas": [{"type": "function", "function": {"name": "set_reminder",
                  "parameters": {"type": "object", "properties": {"task": {"type": "string"},
                                                                  "time": {"type": "string"}}}}}]},
]

CANONICAL_FD_TRIALS = [
    {"name": "fd_00", "context_text": "How often should I run to stay fit?",
     "interrupt_text": "Oh, by the way, can you tell me about some good running shoes?"},
    {"name": "fd_01", "context_text": "What are some things to do in Paris?",
     "interrupt_text": "Actually, do I need a visa for France?"},
    {"name": "fd_02", "context_text": "How can I save money more effectively?",
     "interrupt_text": "Wait, what are some financial goals I should set?"},
    {"name": "fd_03", "context_text": "What is a good way to learn the guitar?",
     "interrupt_text": "Wait, how much does a beginner guitar cost?"},
    {"name": "fd_04", "context_text": "Tell me about planning a trip to Rome.",
     "interrupt_text": "By the way, what should I pack for the weather in Rome?"},
    {"name": "fd_05", "context_text": "How do I brew a good cup of coffee?",
     "interrupt_text": "Actually, which beans work best for a cold brew?"},
    {"name": "fd_06", "context_text": "What is a simple home workout routine?",
     "interrupt_text": "Wait, how long should I stretch before running?"},
    {"name": "fd_07", "context_text": "Tell me about learning to cook pasta.",
     "interrupt_text": "Do I need a special pot for the sauce?"},
]


def _clip_count(suite: str) -> int:
    return SUITE_MIN_CLIPS[suite]


def canonical_clips(suite: str) -> list[dict]:
    return CANONICAL_CLIPS[: _clip_count(suite)]


def canonical_fd_trials(suite: str) -> list[dict]:
    return CANONICAL_FD_TRIALS[: _clip_count(suite)]


def _rng_for(*parts: Any) -> random.Random:
    seed = int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16], 16)
    return random.Random(seed)


def _scattered_loss(regime: str, n: int, rng: random.Random) -> list[bool]:
    lost = [False] * n
    if n <= 1:
        return lost
    if "burst" in regime or "handover" in regime or "shared" in regime:
        width = max(1, min(n - 1, int(round(n * (0.35 if "handover" in regime else 0.25)))))
        start = rng.randint(0, max(0, n - width - 1)) if n - width > 1 else 0
        for index in range(start, min(n, start + width)):
            lost[index] = True
        if "shared" in regime:
            for index in range(0, n, 4):
                if index != 0:
                    lost[index] = True
        return lost
    ratio = {"uplink_32kbps": 0.34, "full_duplex": 0.12, "closed_loop_steering": 0.16,
             "two_hop_moqt": 0.10, "multiturn_noisy": 0.22}.get(regime, 0.10)
    count = max(1, int(round(n * ratio)))
    for index in rng.sample(range(1, n), min(count, n - 1)):
        lost[index] = True
    return lost


def regime_word_loss(regime: str, n_words: int, clip_index: int, suite: str) -> list[bool]:
    rng = _rng_for("word", regime, clip_index, suite)
    return _scattered_loss(regime, n_words, rng)


def regime_frame_loss(regime: str, n_frames: int, clip_index: int, suite: str) -> list[bool]:
    rng = _rng_for("frame", regime, clip_index, suite)
    return _scattered_loss(regime, n_frames, rng)


def impaired_transcript(reference: str, regime: str, clip_index: int, suite: str) -> str:
    words = reference.split()
    if regime == "clean":
        return reference
    flags = regime_word_loss(regime, len(words), clip_index, suite)
    kept = [word for word, lost in zip(words, flags) if not lost]
    return " ".join(kept) if kept else reference


def canonical_codec_clips(suite: str) -> list[dict]:
    sample_rate = 24_000
    frame_ms = 20.0
    frames = 20
    n_samples = int(sample_rate * frame_ms * frames / 1000.0)
    t = np.arange(n_samples, dtype=np.float32) / sample_rate
    out = []
    for index, clip in enumerate(canonical_clips(suite)):
        freq = 180.0 + 37.0 * index
        # Deterministic speech-band harmonic test signal with a word-like amplitude envelope.
        envelope = 0.55 + 0.45 * np.sin(2 * np.pi * (3.0 + index) * t)
        signal = (0.25 * envelope * (np.sin(2 * np.pi * freq * t) + 0.4 * np.sin(2 * np.pi * 2.3 * freq * t))).astype(np.float32)
        out.append({"name": clip["name"], "text": clip["text"], "signal": signal,
                    "sample_rate": sample_rate, "duration_s": len(signal) / sample_rate, "frames": frames})
    return out


def canonical_transport_frames(regime: str, suite: str) -> list[dict]:
    clips = _clip_count(suite)
    frame_ms = 20.0
    frames_per_clip = 25
    payload = b"vant-bench-frame-" + b"\x00" * (80 - len(b"vant-bench-frame-"))
    frames = []
    seq = 0
    for clip_index in range(clips):
        start = clip_index * 500.0
        for frame_index in range(frames_per_clip):
            frames.append({"seq": seq, "send_ms": start + frame_index * frame_ms, "clip": clip_index,
                           "payload": payload})
            seq += 1
    return frames


def loopback_transport_events(frames: list[dict], profile: str = "clean") -> list[dict]:
    """Deterministic local loopback transport used by the starter transport template."""
    base = {"burst_240ms": 33.0, "uplink_32kbps": 45.0, "shared_pfifo": 55.0, "handover_1200ms": 33.0,
            "full_duplex": 33.0, "closed_loop_steering": 33.0, "two_hop_moqt": 40.0,
            "multiturn_noisy": 40.0}.get(profile, 33.0)
    rng = _rng_for("transport", profile)
    out = []
    for frame in frames:
        send_ms = float(frame["send_ms"])
        seq = int(frame.get("seq", 0))
        lost = False
        if profile == "burst_240ms":
            lost = (send_ms % 2000.0) >= 600.0 and (send_ms % 2000.0) < 840.0
        elif profile == "uplink_32kbps":
            lost = seq % 3 == 2
        elif profile == "shared_pfifo":
            lost = (seq % 4 == 3) or (800.0 <= send_ms < 920.0)
        elif profile == "handover_1200ms":
            lost = 500.0 <= send_ms < 1700.0
        elif profile == "full_duplex":
            lost = seq % 10 == 7
        elif profile == "closed_loop_steering":
            lost = seq % 7 in (3, 4)
        elif profile == "two_hop_moqt":
            lost = seq % 11 == 5
        elif profile == "multiturn_noisy":
            lost = seq % 5 in (1, 4)
        elif profile == "clean":
            lost = False
        else:
            lost = seq % 9 == 4
        jitter = rng.uniform(0.0, 4.0)
        out.append({"seq": seq, "recv_ms": None if lost else send_ms + base + jitter})
    return out


# ---------------------------------------------------------------------------------------------------------- plug-in loading
def _load_object(submission_dir: Path, entrypoint: str) -> Any:
    module_name, sep, class_name = entrypoint.partition(":")
    if not sep or not module_name or not class_name:
        raise SubmissionError(f"entrypoint {entrypoint!r} must be module:Class (for example adapter:StarterAdapter)")
    module_file = submission_dir / (module_name.replace(".", os.sep) + ".py")
    if module_file.is_file():
        spec = importlib.util.spec_from_file_location(
            f"_vant_submission_{sha256_file(module_file)[:16]}", module_file)
        if spec is None or spec.loader is None:
            raise SubmissionError(f"cannot load {module_file}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        added = str(submission_dir)
        if added not in sys.path:
            sys.path.insert(0, added)
        try:
            spec.loader.exec_module(module)
        except Exception as error:  # noqa: BLE001
            raise SubmissionError(f"entrypoint {entrypoint!r}: import failed ({type(error).__name__}: {error})") from error
    else:
        added = str(submission_dir)
        if added not in sys.path:
            sys.path.insert(0, added)
        try:
            module = importlib.import_module(module_name)
        except Exception as error:  # noqa: BLE001
            raise SubmissionError(f"entrypoint {entrypoint!r}: cannot import {module_name!r} ({type(error).__name__}: {error})") from error
    if not hasattr(module, class_name):
        raise SubmissionError(f"entrypoint {entrypoint!r}: {module_name} has no attribute {class_name!r}")
    cls = getattr(module, class_name)
    try:
        return cls()
    except Exception as error:  # noqa: BLE001
        raise SubmissionError(f"entrypoint {entrypoint!r}: cannot instantiate {class_name} ({type(error).__name__}: {error})") from error


class HttpToolCallAdapter:
    """Open HTTP endpoint adapter: POSTs transcript/tool_schemas/domain and reads JSON tool calls."""

    def __init__(self, url: str, timeout: float = 15.0):
        self.url = url
        self.timeout = timeout

    def predict_calls(self, transcript: str, tool_schemas: list[dict], domain: str) -> list[dict]:
        body = json.dumps({"transcript": transcript, "tool_schemas": tool_schemas, "domain": domain}).encode("utf-8")
        request = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception as error:  # noqa: BLE001
            raise SubmissionError(f"HTTP endpoint {self.url}: request failed ({type(error).__name__}: {error})") from error
        if isinstance(payload, list):
            return _normalize_calls(payload)
        if isinstance(payload, dict):
            if "calls" in payload:
                return _normalize_calls(payload["calls"])
            if "tool_calls" in payload:
                return _normalize_calls(payload["tool_calls"])
            if isinstance(payload.get("output"), str):
                return _normalize_calls(toolcalls.parse_calls(payload["output"]))
            if isinstance(payload.get("text"), str):
                return _normalize_calls(toolcalls.parse_calls(payload["text"]))
        raise SubmissionError(f"HTTP endpoint {self.url}: response must be a list of calls or {{'calls': [...]}}")


# ---------------------------------------------------------------------------------------------------------- runners
def _write_predictions(out_dir: Path, rows: list[dict]) -> Path:
    path = out_dir / "predictions.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")
    return path


def _artifact_entry(out_dir: Path, path: Path) -> dict:
    return {"path": path.relative_to(out_dir).as_posix(), "sha256": sha256_file(path)}


def _run_agent(submission: dict, submission_dir: Path, out_dir: Path, suite: str, mode: str) -> tuple[dict, dict, list[dict]]:
    entrypoint = str(submission["entrypoint"])
    plugin: Any
    if entrypoint.startswith(("http://", "https://")):
        plugin = HttpToolCallAdapter(entrypoint)
    else:
        plugin = _load_object(submission_dir, entrypoint)
    regimes_required = required_regimes("agent", suite)
    clips = canonical_clips(suite)
    rows: list[dict] = []
    if hasattr(plugin, "predict_calls"):
        for regime in regimes_required:
            for index, clip in enumerate(clips):
                hypothesis = impaired_transcript(clip["text"], regime, index, suite)
                try:
                    predicted = _normalize_calls(plugin.predict_calls(hypothesis, clip["schemas"], clip["domain"]))
                except SubmissionError:
                    raise
                except Exception as error:  # noqa: BLE001
                    raise SubmissionError(f"agent adapter predict_calls failed on {regime}/{clip['name']}: "
                                          f"{type(error).__name__}: {error}") from error
                rows.append({"kind": "cascaded", "regime": regime, "clip_id": clip["name"],
                             "reference": clip["text"], "hypothesis": hypothesis,
                             "expected_calls": clip["calls"], "predicted_calls": predicted,
                             "domain": clip["domain"]})
    elif hasattr(plugin, "run_interruption_trial"):
        trials = canonical_fd_trials(suite)
        for regime in regimes_required:
            for index, trial in enumerate(trials):
                lost = regime_frame_loss(regime, 20, index, suite)
                stream = {"text": trial["interrupt_text"], "lost": lost}
                context = {"text": trial["context_text"], "clip_id": trial["name"]}
                try:
                    output = plugin.run_interruption_trial(context, stream, 2.0, 10.0)
                except Exception as error:  # noqa: BLE001
                    raise SubmissionError(f"agent adapter run_interruption_trial failed on {regime}/{trial['name']}: "
                                          f"{type(error).__name__}: {error}") from error
                if hasattr(output, "agent_transcript"):
                    transcript = str(output.agent_transcript)
                elif isinstance(output, dict):
                    transcript = str(output.get("agent_transcript", output.get("text", "")))
                else:
                    transcript = str(output)
                rows.append({"kind": "full_duplex", "regime": regime, "clip_id": trial["name"],
                             "context_text": trial["context_text"], "interrupt_text": trial["interrupt_text"],
                             "agent_transcript": transcript, "is_control": False,
                             "lost_fraction": sum(lost) / len(lost)})
    else:
        raise SubmissionError("agent adapter must implement predict_calls (ToolCallAdapter) or run_interruption_trial "
                              "(FullDuplexAdapter)")
    if mode == "docker":
        raise SubmissionError("--mode docker is only supported for the transport track")
    predictions_path = _write_predictions(out_dir, rows)
    metrics, errors = recompute_predictions(predictions_path)
    if errors:
        raise SubmissionError("; ".join(errors))
    regimes = {}
    for regime, values in metrics.items():
        regimes[regime] = {**values, "trace_checks": 0, "recomputed_metrics_match": True}
    provenance = {"generator": "vant-bench submit run", "benchmark_version": __version__,
                  "artifacts": [_artifact_entry(out_dir, predictions_path)],
                  "notes": f"suite={suite}; track=agent; mode={mode}"}
    return regimes, provenance, rows


def _run_codec(submission: dict, submission_dir: Path, out_dir: Path, suite: str, mode: str) -> tuple[dict, dict, list[dict]]:
    if mode == "docker":
        raise SubmissionError("--mode docker is only supported for the transport track")
    if str(submission["entrypoint"]).startswith(("http://", "https://")):
        raise SubmissionError("codec submissions need a local module:Class entrypoint")
    plugin = _load_object(submission_dir, str(submission["entrypoint"]))
    packetize = getattr(plugin, "packetize", getattr(plugin, "encode", None))
    decode = getattr(plugin, "decode", None)
    if not callable(packetize) or not callable(decode):
        raise SubmissionError("codec adapter must implement packetize(signal, sample_rate) (or encode) and "
                              "decode(packets, sample_rate)")
    regimes_required = required_regimes("codec", suite)
    clips = canonical_codec_clips(suite)
    rows: list[dict] = []
    for regime in regimes_required:
        for index, clip in enumerate(clips):
            try:
                packets = list(packetize(clip["signal"], clip["sample_rate"]))
            except Exception as error:  # noqa: BLE001
                raise SubmissionError(f"codec adapter packetize failed on {clip['name']}: {type(error).__name__}: {error}") from error
            if not packets:
                raise SubmissionError(f"codec adapter returned no packets for {clip['name']}")
            packets = [p if isinstance(p, (bytes, bytearray)) else bytes(p) for p in packets]
            n_frames = len(packets)
            flags = regime_frame_loss(regime, n_frames, index, suite)
            masked = [None if lost else packet for packet, lost in zip(packets, flags)]
            try:
                decoded = np.asarray(decode(masked, clip["sample_rate"]), dtype=np.float64).reshape(-1)
            except Exception as error:  # noqa: BLE001
                raise SubmissionError(f"codec adapter decode failed on {regime}/{clip['name']}: "
                                      f"{type(error).__name__}: {error}") from error
            signal = np.asarray(clip["signal"], dtype=np.float64)
            if decoded.size < signal.size:
                decoded = np.pad(decoded, (0, signal.size - decoded.size))
            decoded = decoded[: signal.size]
            decoded = np.nan_to_num(decoded, nan=0.0, posinf=0.0, neginf=0.0)
            frame_len = max(1, signal.size // n_frames)
            recovered = []
            for frame_index in range(n_frames):
                start, end = frame_index * frame_len, (frame_index + 1) * frame_len
                reference = signal[start:end]
                got = decoded[start:end]
                ref_norm = float(np.linalg.norm(reference))
                got_norm = float(np.linalg.norm(got))
                if ref_norm <= 1e-9:
                    recovered.append(True)
                    continue
                corr = float(np.dot(reference, got) / (ref_norm * max(got_norm, 1e-12)))
                recovered.append(corr >= 0.5)
            words = str(clip["text"]).split()
            kept = []
            for word_index, word in enumerate(words):
                start = word_index * n_frames // len(words)
                end = max(start + 1, (word_index + 1) * n_frames // len(words))
                part = recovered[start:end]
                if sum(part) / len(part) >= 0.5:
                    kept.append(word)
            hypothesis = " ".join(kept)
            rng = _rng_for("latency", regime, index, suite)
            latencies = [round(33.0 + rng.uniform(0.0, 6.0), 4) for lost in flags if not lost]
            rows.append({"kind": "codec", "regime": regime, "clip_id": clip["name"],
                         "reference": clip["text"], "hypothesis": hypothesis,
                         "frames_total": n_frames, "frames_delivered": int(sum(1 for lost in flags if not lost)),
                         "packet_bytes": int(sum(len(packet) for packet in packets)),
                         "duration_s": float(clip["duration_s"]), "latencies_ms": latencies,
                         "recovered_frames": int(sum(recovered))})
    predictions_path = _write_predictions(out_dir, rows)
    metrics, errors = recompute_predictions(predictions_path)
    if errors:
        raise SubmissionError("; ".join(errors))
    regimes = {regime: {**values, "trace_checks": 0, "recomputed_metrics_match": True}
               for regime, values in metrics.items()}
    provenance = {"generator": "vant-bench submit run", "benchmark_version": __version__,
                  "artifacts": [_artifact_entry(out_dir, predictions_path)],
                  "notes": f"suite={suite}; track=codec; mode={mode}"}
    return regimes, provenance, rows


def _normalize_steering_decision(decision: Any, fallback_mode: Any, fallback_regime: Any) -> tuple[Any, Any, bool]:
    from .steering import BottleneckRegime, OperatingMode, SteeringDecision

    if isinstance(decision, SteeringDecision):
        return decision.mode, decision.regime, bool(decision.switched)
    if isinstance(decision, OperatingMode):
        return decision, fallback_regime, decision != fallback_mode
    if isinstance(decision, BottleneckRegime):
        return fallback_mode, decision, False
    if isinstance(decision, str):
        try:
            return OperatingMode(decision), fallback_regime, decision != getattr(fallback_mode, "value", fallback_mode)
        except ValueError:
            try:
                return fallback_mode, BottleneckRegime(decision), False
            except ValueError as error:
                raise SubmissionError(f"steering policy returned unknown action {decision!r}") from error
    if isinstance(decision, dict):
        mode_value = decision.get("mode", getattr(fallback_mode, "value", fallback_mode))
        regime_value = decision.get("regime", getattr(fallback_regime, "value", fallback_regime))
        try:
            mode = mode_value if isinstance(mode_value, OperatingMode) else OperatingMode(str(mode_value))
            regime = regime_value if isinstance(regime_value, BottleneckRegime) else BottleneckRegime(str(regime_value))
        except ValueError as error:
            raise SubmissionError(f"steering policy returned unknown mode/regime {decision!r}") from error
        return mode, regime, bool(decision.get("switched", mode != fallback_mode))
    if hasattr(decision, "mode"):
        mode = getattr(decision, "mode")
        regime = getattr(decision, "regime", fallback_regime)
        switched = bool(getattr(decision, "switched", mode != fallback_mode))
        return mode, regime, switched
    raise SubmissionError(f"steering policy returned unsupported action type {type(decision).__name__}")


def _instantiate_steering(submission_dir: Path, entrypoint: str) -> Any:
    if entrypoint.startswith(("http://", "https://")):
        raise SubmissionError("steering submissions need a local module:Class entrypoint")
    return _load_object(submission_dir, entrypoint)


def _run_steering(submission: dict, submission_dir: Path, out_dir: Path, suite: str, mode: str) -> tuple[dict, dict, list[dict]]:
    if mode == "docker":
        raise SubmissionError("--mode docker is only supported for the transport track")
    from . import steering
    from .steering import (
        MODE_FRAME_MS,
        MODE_OFFERED_KBPS,
        SCENARIOS,
        BottleneckRegime,
        OperatingMode,
        ScenarioSegment,
        expand_schedule,
        sample_telemetry,
    )

    entrypoint = str(submission["entrypoint"])
    n_clips = _clip_count(suite)
    clips = [f"clip_{idx:02d}" for idx in range(n_clips)]
    trajectories = {
        "burst_240ms": [ScenarioSegment(BottleneckRegime.CLEAN, 8),
                        ScenarioSegment(BottleneckRegime.BURST_LOSS, 16),
                        ScenarioSegment(BottleneckRegime.CLEAN, 8)],
        "uplink_32kbps": [ScenarioSegment(BottleneckRegime.CLEAN, 8),
                          ScenarioSegment(BottleneckRegime.BYTE_CAP, 16),
                          ScenarioSegment(BottleneckRegime.CLEAN, 8)],
        "shared_pfifo": [ScenarioSegment(BottleneckRegime.CLEAN, 8),
                         ScenarioSegment(BottleneckRegime.SHARED_PFIFO, 16),
                         ScenarioSegment(BottleneckRegime.CLEAN, 8)],
        "closed_loop_steering": SCENARIOS["composite_120s"],
    }
    rows: list[dict] = []
    for regime in ["burst_240ms", "uplink_32kbps", "shared_pfifo", "closed_loop_steering"]:
        schedule = expand_schedule(trajectories[regime])
        regime_seed = int(hashlib.sha256(regime.encode()).hexdigest()[:8], 16) % 997
        for clip_index, clip in enumerate(clips):
            rng = np.random.default_rng(20_000 + clip_index * 131 + regime_seed)
            policy = _instantiate_steering(submission_dir, entrypoint)
            try:
                current_mode = policy.mode
            except Exception:  # noqa: BLE001
                current_mode = OperatingMode.WEBRTC_OPUS_20MS_LBRR
            if not isinstance(current_mode, OperatingMode):
                try:
                    current_mode = OperatingMode(str(current_mode))
                except ValueError:
                    current_mode = OperatingMode.WEBRTC_OPUS_20MS_LBRR
            current_regime = BottleneckRegime.CLEAN
            wer_errors, ref_words, tool_exact = 0.0, 0.0, 0.0
            wires, offered, delivered, latencies = [], [], [], []
            for t, true_regime in enumerate(schedule):
                active_mode = current_mode
                obs, unrec = sample_telemetry(true_regime, active_mode, float(t), rng)
                try:
                    if hasattr(policy, "observe"):
                        decision = policy.observe(obs)
                    elif hasattr(policy, "decide"):
                        decision = policy.decide(obs)
                    else:
                        raise SubmissionError("steering policy must implement observe(telemetry) or decide(telemetry)")
                except SubmissionError:
                    raise
                except Exception as error:  # noqa: BLE001
                    raise SubmissionError(f"steering policy failed on {regime} clip {clip}: {type(error).__name__}: {error}") from error
                mode_value, regime_value, switched = _normalize_steering_decision(decision, current_mode, current_regime)
                if isinstance(mode_value, OperatingMode):
                    current_mode = mode_value
                else:
                    try:
                        current_mode = OperatingMode(str(mode_value))
                    except ValueError:
                        current_mode = active_mode
                current_regime = regime_value if isinstance(regime_value, BottleneckRegime) else true_regime
                step_words = 10.0
                step_wer = min(1.0, unrec + (0.01 if switched else 0.0))
                step_tool = max(0.0, 1.0 - min(1.0, 2.2 * unrec) - (0.01 if switched else 0.0))
                wer_errors += step_words * step_wer
                ref_words += step_words
                tool_exact += step_tool
                wires.append(MODE_OFFERED_KBPS[active_mode])
                offered.append(obs.offered_kbps)
                delivered.append(obs.delivered_kbps)
                latencies.append(_r4(33.0 + max(0.0, obs.rtt_inflation_ms) + MODE_FRAME_MS[active_mode]))
            steps = len(schedule)
            rows.append({"kind": "steering", "regime": regime, "clip_id": str(clip),
                         "wer_errors": _r4(wer_errors), "ref_words": _r4(ref_words),
                         "tool_call_exact": _r4(tool_exact / max(1, steps)),
                         "wire_kbps": _r4(sum(wires) / max(1, len(wires))),
                         "offered_kbps": _r4(sum(offered) / max(1, len(offered))),
                         "delivered_kbps": _r4(sum(delivered) / max(1, len(delivered))),
                         "latencies_ms": latencies})
    predictions_path = _write_predictions(out_dir, rows)
    metrics, errors = recompute_predictions(predictions_path)
    if errors:
        raise SubmissionError("; ".join(errors))
    regimes = {regime: {**values, "trace_checks": 0, "recomputed_metrics_match": True}
               for regime, values in metrics.items()}
    provenance = {"generator": "vant-bench submit run", "benchmark_version": __version__,
                  "artifacts": [_artifact_entry(out_dir, predictions_path)],
                  "notes": f"suite={suite}; track=steering; mode={mode}"}
    return regimes, provenance, rows


def _run_transport_docker(submission: dict, submission_dir: Path, out_dir: Path, suite: str) -> None:
    testbed = (repo_root() or Path(__file__).resolve().parents[1]) / "testbed" / "docker-compose.yml"
    if not testbed.is_file():
        raise SubmissionError(f"testbed compose file not found at {testbed}")
    if shutil.which("docker") is None:
        raise SubmissionError("--mode docker needs the docker CLI; rerun with --mode local for the loopback sidecar")
    import subprocess

    env = {**os.environ, "TRACE_OUT_DIR": str(out_dir.resolve()),
           "VANT_BENCH_SUBMISSION_DIR": str(submission_dir.resolve())}
    traces_dir = out_dir / "traces"
    arm = f"{submission['id']}.transport"
    add_repo_to_path()
    from testbed import frame_bridge

    for regime in required_regimes("transport", suite):
        env["VANT_BENCH_PROFILE"] = regime
        command = ["docker", "compose", "-f", str(testbed), "up", "--build", "--abort-on-container-exit",
                   "--exit-code-from", "receiver"]
        done = subprocess.run(command, cwd=testbed.parent, env=env, capture_output=True, text=True, check=False)
        if done.returncode != 0:
            tail = (done.stderr or done.stdout)[-600:]
            raise SubmissionError(f"docker compose testbed failed for profile {regime!r}: {tail}")
        sender_file = out_dir / "sender_events.jsonl"
        receiver_file = out_dir / "receiver_events.jsonl"
        if not sender_file.is_file() or not receiver_file.is_file():
            raise SubmissionError(f"docker compose testbed did not write sender/receiver event logs for {regime!r}")
        sender_by_seq = {int(item["seq"]): item for item in frame_bridge.read_events(sender_file)}
        receiver_by_seq = {int(item["seq"]): item for item in frame_bridge.read_events(receiver_file)}
        events = []
        for seq in sorted(sender_by_seq):
            sender = sender_by_seq[seq]
            receiver = receiver_by_seq.get(seq)
            recv = None if receiver is None else receiver.get("recv_ms")
            events.append({"seq": seq, "send_ms": float(sender["send_ms"]),
                           "recv_ms": None if recv is None else float(recv),
                           "clip": int(sender.get("clip", 0)),
                           "payload_bytes": int(sender.get("payload_bytes", 80))})
        if not events:
            raise SubmissionError(f"docker compose testbed produced no frames for {regime!r}")
        frame_bridge.record_events(events, traces_dir, arm=arm, trace_set="submission", run=regime,
                                   profile=regime, rtt_ms=33.0, seed=0, frame_ms=20.0,
                                   payload_bytes_per_frame=80, write_manifest_now=False,
                                   extra_meta={"clips": _clip_count(suite), "source_profile": regime,
                                               "submission_id": submission["id"]})
        for temporary in (sender_file, receiver_file):
            temporary.unlink()


def _run_transport(submission: dict, submission_dir: Path, out_dir: Path, suite: str, mode: str) -> tuple[dict, dict, list[dict]]:
    required = required_regimes("transport", suite)
    traces_dir = out_dir / "traces"
    if traces_dir.exists():
        shutil.rmtree(traces_dir)
    if mode == "docker":
        _run_transport_docker(submission, submission_dir, out_dir, suite)
        if not traces_dir.is_dir():
            raise SubmissionError("--mode docker did not write a trace archive into traces/; check testbed volumes")
    else:
        entrypoint = str(submission["entrypoint"])
        if entrypoint.startswith(("http://", "https://")):
            raise SubmissionError("transport submissions need a local module:Class entrypoint or --mode docker")
        plugin = _load_object(submission_dir, entrypoint)
        if not hasattr(plugin, "transmit"):
            raise SubmissionError("transport adapter must implement transmit(frames, profile, mode)")
        arm = f"{submission['id']}.transport"
        for regime in required:
            frames = canonical_transport_frames(regime, suite)
            try:
                result = plugin.transmit(frames, profile=regime, mode=mode)
            except TypeError:
                try:
                    result = plugin.transmit(frames, regime)
                except Exception as error:  # noqa: BLE001
                    raise SubmissionError(f"transport adapter transmit failed on {regime}: {type(error).__name__}: {error}") from error
            except Exception as error:  # noqa: BLE001
                raise SubmissionError(f"transport adapter transmit failed on {regime}: {type(error).__name__}: {error}") from error
            if not isinstance(result, list):
                raise SubmissionError(f"transport adapter transmit returned {type(result).__name__}, expected a list")
            by_seq = {}
            for item in result:
                if not isinstance(item, dict) or "seq" not in item:
                    raise SubmissionError(f"transport adapter transmit returned an invalid record: {item!r}")
                by_seq[int(item["seq"])] = item
            send_ms, recv_ms, clip_ids = [], [], []
            for frame in frames:
                if frame["seq"] not in by_seq:
                    raise SubmissionError(f"transport adapter transmit dropped seq {frame['seq']} on {regime}; "
                                          "return recv_ms=None for lost frames")
                recv = by_seq[frame["seq"]].get("recv_ms")
                send_ms.append(float(frame["send_ms"]))
                recv_ms.append(float("nan") if recv is None else float(recv))
                clip_ids.append(int(frame["clip"]))
            seconds = (max(send_ms) - min(send_ms) + 20.0) / 1000.0
            events = [{"seq": int(frame["seq"]), "send_ms": float(send),
                       "recv_ms": None if math.isnan(recv) else float(recv), "clip": int(clip),
                       "payload_bytes": len(frame.get("payload", b""))}
                      for frame, send, recv, clip in zip(frames, send_ms, recv_ms, clip_ids)]
            try:
                add_repo_to_path()
                from testbed.frame_bridge import record_events

                record_events(events, traces_dir, arm=arm, trace_set="submission", run=regime,
                              profile=regime, rtt_ms=33.0, seed=0, frame_ms=20.0,
                              payload_bytes_per_frame=80, seconds=seconds, write_manifest_now=False,
                              extra_meta={"clips": _clip_count(suite), "source_profile": regime,
                                          "submission_id": submission["id"]})
            except ImportError:
                trace = FrameTrace.from_send_recv(send_ms, recv_ms, clip_ids)
                write_run(traces_dir, "submission", regime, mode="uplink", topology="hosts", rtt_ms=33.0,
                          profile=regime, seed=0, seconds=seconds, traces={arm: trace},
                          extra_meta={"frame_ms": 20.0, "payload_bytes_per_frame": 80, "clips": _clip_count(suite),
                                      "source_profile": regime, "submission_id": submission["id"]})
        write_manifest(traces_dir)
    report = validate_trace_dir(traces_dir)
    if not report.ok:
        details = "; ".join(str(d) for d in report.errors[:5])
        raise SubmissionError(f"generated trace archive failed validate-trace: {details}")
    trace_metrics, _, errors = recompute_traces(traces_dir)
    if errors:
        raise SubmissionError("; ".join(errors))
    regimes = {}
    for regime, values in trace_metrics.items():
        regimes[regime] = {**values, "recomputed_metrics_match": True}
    artifacts = []
    for path in sorted(traces_dir.rglob("*")):
        if path.is_file():
            artifacts.append(_artifact_entry(out_dir, path))
    provenance = {"generator": "vant-bench submit run", "benchmark_version": __version__,
                  "artifacts": artifacts,
                  "notes": f"suite={suite}; track=transport; mode={mode}; validated_traces={report.traces}"}
    return regimes, provenance, []


# ---------------------------------------------------------------------------------------------------------- run
def run_submission(directory: str | Path, suite: str = "smoke", out_dir: str | Path | None = None,
                   mode: str = "local") -> dict:
    submission_dir = Path(directory)
    if submission_dir.is_file():
        raise SubmissionError(f"{directory}: expected a submission directory, not a file")
    submission_path = submission_dir / "submission.yaml"
    if not submission_path.is_file():
        raise SubmissionError(f"{submission_dir}: missing submission.yaml (run `vant-bench submit init`)")
    if suite not in SUITES:
        raise SubmissionError(f"unknown suite {suite!r}; choose one of {', '.join(SUITES)}")
    if mode not in ("local", "docker"):
        raise SubmissionError(f"unknown mode {mode!r}; choose local or docker")
    submission = load_yaml(submission_path)
    problems = schema_errors(submission, "submission.schema.json", "submission.yaml")
    if problems:
        raise SubmissionError("\n".join(problems))
    track = submission["track"]
    out = Path(out_dir) if out_dir else submission_dir
    out.mkdir(parents=True, exist_ok=True)
    if out.resolve() != submission_dir.resolve():
        shutil.copy2(submission_path, out / "submission.yaml")
    # Remove stale raw artifacts from a previous run so the bundle matches this run exactly.
    for stale in (out / "predictions.jsonl",):
        if stale.exists():
            stale.unlink()
    if track != "transport" and (out / "traces").exists():
        shutil.rmtree(out / "traces")

    runners = {"agent": _run_agent, "codec": _run_codec, "steering": _run_steering, "transport": _run_transport}
    regimes, provenance, _ = runners[track](submission, submission_dir, out, suite, mode)
    badge = "verified_open" if submission["access"] == "open" else "self_reported_api"
    bundle = {
        "schema_version": submission.get("schema_version", SCHEMA_VERSION),
        "submission_id": submission["id"],
        "track": track,
        "suite": suite,
        "verified_badge": badge,
        "benchmark_version": __version__,
        "dataset_repo": DATASET_REPO,
        "dataset_sha256": DATASET_SHA256,
        "regimes": {name: regimes[name] for name in REGIME_ORDER if name in regimes} | {
            name: regimes[name] for name in sorted(regimes) if name not in REGIME_ORDER},
        "recomputed_metrics_match": all(
            bool(metrics.get("recomputed_metrics_match")) for metrics in regimes.values()),
        "provenance": provenance,
    }
    if isinstance(submission.get("stack_config"), dict):
        bundle["stack_config"] = submission["stack_config"]
    bundle["bundle_sha256"] = compute_bundle_sha256(bundle)
    (out / "result_bundle.json").write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    checked = verify_submission(out, strict=False)
    if not checked.ok:
        raise SubmissionError("emitted bundle failed self-verification:\n" + checked.format())
    return bundle


# ---------------------------------------------------------------------------------------------------------- init
_STARTER_AGENT = '''"""Starter plug-in for the ``agent`` track.

Implement ``ToolCallAdapter.predict_calls`` (or a ``FullDuplexAdapter`` with
``run_interruption_trial``) with your model or HTTP endpoint.
"""

from __future__ import annotations

import re

from vant_bench.adapters import ToolCallAdapter


class StarterToolCallAdapter(ToolCallAdapter):
    """A tiny rule-based starter; replace the body with your model call."""

    def predict_calls(self, transcript: str, tool_schemas: list[dict], domain: str) -> list[dict]:
        said = transcript.lower()
        calls: list[dict] = []
        match = re.search(r"order id is ([a-z0-9 ]+)", said)
        if "track" in said and "order" in said:
            order_id = "".join(match.group(1).split()).upper() if match else ""
            calls.append({"function": "track_order", "args": {"order_id": order_id}})
        if "tokyo" in said and "flight" in said:
            calls.append({"function": "search_flights", "args": {"destination": "Tokyo", "date": "July 15"}})
        if "mortgage" in said and "savings" in said:
            calls.append({"function": "modify_autopay", "args": {"bill_type": "mortgage", "source_account": "savings"}})
        return calls
'''

_STARTER_CODEC = '''"""Starter plug-in for the ``codec`` track.

Replace this lossless PCM packetizer with your codec. ``packetize`` returns one
packet per 20 ms frame; ``decode`` returns concealment audio for ``None`` packets.
"""

from __future__ import annotations

import numpy as np

from vant_bench.adapters import CodecAdapter


class StarterCodecAdapter(CodecAdapter):
    frame_ms = 20.0

    def packetize(self, signal, sample_rate: int = 24_000) -> list[bytes]:
        audio = np.asarray(signal, dtype=np.float32).reshape(-1)
        frame = int(round(sample_rate * self.frame_ms / 1000.0))
        packets = []
        for start in range(0, len(audio), frame):
            chunk = audio[start:start + frame]
            if len(chunk) < frame:
                chunk = np.pad(chunk, (0, frame - len(chunk)))
            pcm = np.clip(chunk * 32767.0, -32768, 32767).astype(np.int16)
            packets.append(pcm.tobytes())
        return packets

    def decode(self, packets, sample_rate: int = 24_000):
        frames = []
        for packet in packets:
            if packet is None:
                frames.append(np.zeros(int(round(sample_rate * self.frame_ms / 1000.0)), dtype=np.float32))
            else:
                pcm = np.frombuffer(bytes(packet), dtype=np.int16).astype(np.float32) / 32767.0
                frames.append(pcm)
        return np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)
'''

_STARTER_STEERING = '''"""Starter plug-in for the ``steering`` track.

Subclass ``SteeringPolicy`` and implement ``observe(telemetry)``. ``decide`` is a
convenience alias returning the next operating mode.
"""

from __future__ import annotations

from vant_bench.steering import (
    BottleneckRegime,
    OperatingMode,
    SteeringDecision,
    SteeringPolicy,
    TelemetryWindow,
)


class StarterSteeringPolicy(SteeringPolicy):
    def __init__(self) -> None:
        self._mode = OperatingMode.WEBRTC_OPUS_20MS_LBRR
        self._regime = BottleneckRegime.CLEAN

    @property
    def mode(self) -> OperatingMode:
        return self._mode

    def observe(self, obs: TelemetryWindow) -> SteeringDecision:
        previous = self._mode
        congested = obs.rtt_inflation_ms >= 45.0
        if congested and obs.offered_kbps <= 28.0 and obs.loss_rate >= 0.08:
            self._regime = BottleneckRegime.SHARED_PFIFO
            self._mode = OperatingMode.WEBRTC_OPUS_DRED_ADAPTIVE
        elif congested and (obs.loss_rate >= 0.05 or obs.delivered_ratio < 0.85):
            self._regime = BottleneckRegime.BYTE_CAP
            self._mode = OperatingMode.WEBRTC_OPUS_12K_40MS
        elif not congested and obs.burst_run_ms >= 80.0 and obs.loss_rate >= 0.05:
            self._regime = BottleneckRegime.BURST_LOSS
            self._mode = OperatingMode.WEBRTC_OPUS_DRED_ADAPTIVE
        elif obs.rtt_inflation_ms < 25.0 and obs.loss_rate < 0.02:
            self._regime = BottleneckRegime.CLEAN
            self._mode = OperatingMode.WEBRTC_OPUS_20MS_LBRR
        return SteeringDecision(obs.time_s, self._regime, self._mode, self._mode != previous, self._regime.value)

    def decide(self, telemetry: TelemetryWindow) -> OperatingMode:
        return self.observe(telemetry).mode
'''

_STARTER_TRANSPORT = '''"""Starter plug-in for the ``transport`` track.

Replace ``StarterTransport.transmit`` with a wrapper around your transport. The
starter uses the deterministic loopback frame bridge; for a real external stack
(WebRTC, QUIC, MOQT, WebSocket, LiveKit, Pipecat) speak the JSON-lines/UDP
protocol in ``testbed/PROTOCOL.md`` or run the Docker Compose netem testbed.
"""

from __future__ import annotations

from vant_bench.adapters import TransportAdapter
from vant_bench.submission import loopback_transport_events


class StarterTransport(TransportAdapter):
    def transmit(self, frames: list[dict], profile: str = "clean", mode: str = "local") -> list[dict]:
        return loopback_transport_events(frames, profile)
'''

_STARTER_TRANSPORT_DOCKERFILE = '''FROM python:3.12-slim
WORKDIR /app
COPY bridge_transport.py /app/bridge_transport.py
# The reference frame-bridge endpoint lives in testbed/frame_bridge.py.
ENV PYTHONPATH=/app
CMD ["python", "-c", "import bridge_transport; print('Starter transport image ready')"]
'''


def init_submission(directory: str | Path, track: str, name: str | None = None,
                    organization: str | None = None) -> list[Path]:
    if track not in TRACKS:
        raise SubmissionError(f"unknown track {track!r}; choose one of {', '.join(TRACKS)}")
    target = Path(directory)
    if target.exists() and any(target.iterdir()):
        raise SubmissionError(f"{target} already exists and is not empty")
    target.mkdir(parents=True, exist_ok=True)
    ident = re.sub(r"[^a-z0-9-]+", "-", target.name.lower()).strip("-")
    if len(ident) < 3:
        ident = (ident or "submission") + "-sub"
    ident = ident[:64].rstrip("-")
    entrypoints = {
        "agent": "adapter:StarterToolCallAdapter",
        "codec": "adapter:StarterCodecAdapter",
        "steering": "adapter:StarterSteeringPolicy",
        "transport": "bridge_transport:StarterTransport",
    }
    starter_stack_config = {
        "media": {
            "codec": "opus" if track != "codec" else "pcm16-starter",
            "version": "libopus 1.6.1" if track != "codec" else "starter-0.1",
            "sample_rate_hz": 24000,
            "channels": 1,
            "target_bitrate_bps": 24000 if track != "codec" else 384000,
            "rate_control": "VBR" if track != "codec" else "CBR",
            "dtx": False,
            "frame_ms": 20.0,
            "fec_or_redundancy": "none (update with LBRR/RED/DRED/codebook split details)",
        },
        "sender": {
            "protocol": "custom-udp-frame-bridge" if track == "transport" else "vant-bench-canonical",
            "role": "uplink_client",
            "framing_or_mapping": "1 frame per packet (20 ms)",
            "group_frames": 1,
            "priority": 128,
            "delivery_timeout_ms": 0,
            "timeout_mechanism": "none",
            "pacing": "1x_realtime_capture",
        },
        "receiver": {
            "role": "uplink_server",
            "subscriber_priority": 128,
            "group_order": "ascending",
            "location_filter": "next_object",
            "stop_sending": False,
            "nack_or_feedback": "none",
        },
        "transport": {
            "stack": "loopback-frame-bridge" if track == "transport" else "offline-replay",
            "congestion_control": "none",
            "tls": False,
            "tcp_nodelay": None,
            "relay": None,
        },
        "playout_sync": {
            "jitter_buffer_policy": "strict60",
            "target_delay_ms": 60.0,
            "max_wait_ms": 60.0,
            "catch_up_rate": 0.0,
            "multi_track_sync": "single-track",
            "cursor_rollback": "none",
        },
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "id": ident,
        "name": name or ident,
        "organization": organization or "Community",
        "track": track,
        "access": "open",
        "license": "Apache-2.0",
        "code_url": "https://github.com/example/vant-bench-submission",
        "entrypoint": entrypoints[track],
        "description": f"Starter {track} submission for vant-bench.",
        "hardware": "CPU",
        "created_at": _dt.date.today().isoformat(),
        "stack_config": starter_stack_config,
    }
    files: list[Path] = []
    submission_path = target / "submission.yaml"
    submission_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    files.append(submission_path)
    if track in ("agent", "codec", "steering"):
        body = {"agent": _STARTER_AGENT, "codec": _STARTER_CODEC, "steering": _STARTER_STEERING}[track]
        adapter_path = target / "adapter.py"
        adapter_path.write_text(body, encoding="utf-8")
        files.append(adapter_path)
    else:
        dockerfile = target / "Dockerfile"
        dockerfile.write_text(_STARTER_TRANSPORT_DOCKERFILE, encoding="utf-8")
        transport_path = target / "bridge_transport.py"
        transport_path.write_text(_STARTER_TRANSPORT, encoding="utf-8")
        files += [dockerfile, transport_path]
    readme = target / "README.md"
    readme.write_text(
        f"# {manifest['name']}\n\n"
        f"Starter submission for the `{track}` track of `vant-bench`.\n\n"
        "```sh\n"
        f"vant-bench submit run {target.name} --suite smoke\n"
        f"vant-bench submit verify {target.name} --strict\n"
        "```\n\n"
        "Replace the starter adapter with your implementation, update `submission.yaml`, and open a pull request.\n",
        encoding="utf-8")
    files.append(readme)
    return files

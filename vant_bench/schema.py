"""The trace format of the live transport runs (Stage 1), and its validator.

A trace archive is a directory::

    <root>/MANIFEST.json                    all runs: cell, arms, trace files
    <root>/runs/<set>/<run>/meta.json       one run: cell, arms, packet counters
    <root>/runs/<set>/<run>/traces/<arm>.npz   one arm of an uplink run: one value for each frame
    <root>/packs/                           optional: the payload bytes of each arm (``.vbp``), session files
    <root>/rendered/                        optional: received audio, tokens, and latents of key cells

A *run* is one network cell (set, topology, RTT, profile, seed) with one or more arms that
share the path. An *arm* is one carrier with one payload format; its name is
``<session>.<arm>`` or ``<session>.<arm>@<relay>`` (``casc.webrtc_opus_dred``,
``fd.moq_mimi8_split_240@moqx``).

Arrays of ``traces/<arm>.npz`` (``N`` = frames of the track, in the order of the session):

==================  ==========  =======================================================================
``base_ms``         float, ()   smallest latency of track 0 in the run (the path delay)
``latency_<k>``     float, (N)  track ``k``: receive time minus scheduled capture time (ms); NaN = not received
``clip_<k>``        int, (N)    track ``k``: index of the clip (utterance) of each frame
``status_<policy>`` int8, (N)   optional, Opus arms: result of a jitter-buffer policy for each frame:
                                0 decoded, 1 LBRR, 2 RED, 3 DRED, 4 concealed, 5 decoded after a hold
``delay_adaptive``  float, (N)  optional: playout delay of the adaptive buffer at each frame (ms)
``latency_effective``  float, (N)  optional, duplication arms: latency of the first copy of each frame
==================  ==========  =======================================================================

An arm has one track (``latency_0``, ``clip_0``) or two (the split Mimi arms: track 0 has
codebooks 0 to 3, track 1 has the other codebooks). The policies of the paper are
``strict40``, ``strict60``, ``adaptive``, ``age240``, and ``ideal``.

A trace has no send time, receive time, or byte count for each frame, because it does not
need them. ``latency = receive time - send time`` (one clock, so no offset); a lost frame
is a NaN; the payload size of each frame is in the pack of the arm; and the bytes on the
wire are the packet counters of the arm in ``meta.json`` (``counters.up`` and
``counters.down``, by client port). :meth:`FrameTrace.from_send_recv` makes a trace from
send and receive times.

    from vant_bench.schema import validate_trace_dir
    report = validate_trace_dir("data/vant-bench-traces-v1.0")
    print(report.format())
    assert report.ok
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCHEMA_VERSION = "1"
MODES = ("uplink", "tts")
TOPOLOGIES = ("netns", "hosts")
STATUS_NAMES = ("ok", "lbrr", "red", "dred", "plc", "held")
OPUS_POLICIES = ("strict40", "strict60", "adaptive", "age240", "ideal")
MANIFEST_RUN_KEYS = ("set", "run", "mode", "topology", "rtt_ms", "profile", "seed", "path", "arms", "traces")
META_KEYS = ("mode", "rtt_ms", "profile", "seed", "topology", "seconds", "arms")
POLICY_TEXT = {
    "strict60": "Opus: fixed playout 60 ms after the base delay; late packets are dropped",
    "adaptive": "Opus: playout held up to 1 s for a late packet or a repair packet (jb_dred_adaptive)",
    "age240": "Opus: fixed playout 240 ms after the capture",
    "any": "tokens and latents: a frame counts if it arrives at any time (cascaded consumer)",
    "d240": "tokens and latents: a frame counts if its latency is 240 ms or less (full-duplex consumer)",
}
_ARM = re.compile(r"^(?P<session>[A-Za-z0-9_-]+)\.(?P<arm>[A-Za-z0-9_-]+(?:#\d+)?)(?:@(?P<relay>[A-Za-z0-9_-]+))?$")
_TRACK = re.compile(r"^(latency|clip)_(\d+)$")


@dataclass(frozen=True)
class ArmName:
    """The parts of an arm name ``<session>.<arm>[@<relay>]``."""

    session: str
    arm: str
    relay: str = ""

    @classmethod
    def parse(cls, name: str) -> "ArmName":
        match = _ARM.match(name)
        if not match:
            raise ValueError(f"arm name {name!r} is not <session>.<arm> or <session>.<arm>@<relay>")
        return cls(match["session"], match["arm"], match["relay"] or "")

    def __str__(self) -> str:
        return f"{self.session}.{self.arm}" + (f"@{self.relay}" if self.relay else "")


@dataclass
class FrameTrace:
    """The arrays of one ``traces/<arm>.npz`` file (see the module text)."""

    base_ms: float
    latency: dict[int, np.ndarray]
    clip: dict[int, np.ndarray]
    status: dict[str, np.ndarray] = field(default_factory=dict)
    delay_adaptive: np.ndarray | None = None
    latency_effective: np.ndarray | None = None

    @classmethod
    def from_send_recv(cls, send_ms, recv_ms, clip, status: dict[str, np.ndarray] | None = None) -> "FrameTrace":
        """A trace with one track from the send time and the receive time of each frame.

        ``send_ms``: scheduled capture time of each frame. ``recv_ms``: receive time on the same clock;
        NaN (or a negative value) for a frame that did not arrive. ``clip``: clip index of each frame.
        """
        send = np.asarray(send_ms, dtype=np.float64)
        recv = np.asarray(recv_ms, dtype=np.float64)
        latency = np.where(np.isnan(recv) | (recv < 0), np.nan, recv - send).astype(np.float32)
        base = float(np.nanmin(latency)) if (~np.isnan(latency)).any() else 0.0
        return cls(base, {0: latency}, {0: np.asarray(clip, dtype=np.int16)}, dict(status or {}))

    @classmethod
    def load(cls, path: str | Path) -> "FrameTrace":
        with np.load(path) as data:
            arrays = {key: data[key] for key in data.files}
        tracks = sorted(int(m.group(2)) for m in map(_TRACK.match, arrays) if m and m.group(1) == "latency")
        return cls(float(arrays["base_ms"]), {k: arrays[f"latency_{k}"] for k in tracks},
                   {k: arrays[f"clip_{k}"] for k in tracks if f"clip_{k}" in arrays},
                   {key[7:]: value for key, value in arrays.items() if key.startswith("status_")},
                   arrays.get("delay_adaptive"), arrays.get("latency_effective"))

    def arrays(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {"base_ms": np.float32(self.base_ms)}
        for track, latency in sorted(self.latency.items()):
            out[f"latency_{track}"] = np.asarray(latency, dtype=np.float32)
            out[f"clip_{track}"] = np.asarray(self.clip[track], dtype=np.int16)
        for policy, status in self.status.items():
            out[f"status_{policy}"] = np.asarray(status, dtype=np.int8)
        if self.delay_adaptive is not None:
            out["delay_adaptive"] = np.asarray(self.delay_adaptive, dtype=np.float32)
        if self.latency_effective is not None:
            out["latency_effective"] = np.asarray(self.latency_effective, dtype=np.float32)
        return out

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.arrays())

    def lost(self, track: int = 0, deadline_ms: float | None = None) -> np.ndarray:
        """Frames of a track that did not arrive, or that arrived after ``deadline_ms`` of latency."""
        latency = self.latency[track]
        missing = np.isnan(latency)
        return missing if deadline_ms is None else missing | (np.nan_to_num(latency, nan=np.inf) > deadline_ms)

    def delivered(self, track: int = 0) -> float:
        """Share of the frames of a track that arrived (at any time)."""
        return float((~np.isnan(self.latency[track])).mean()) if len(self.latency[track]) else float("nan")


@dataclass(frozen=True)
class Diagnostic:
    level: str  # "error" or "warning"
    where: str  # file or run, relative to the root of the archive
    message: str

    def __str__(self) -> str:
        return f"{self.level.upper():7} {self.where}: {self.message}"


@dataclass
class ValidationReport:
    """Result of :func:`validate_trace_dir`. ``ok`` is true when there is no error."""

    root: str
    runs: int = 0
    runs_by_mode: dict[str, int] = field(default_factory=dict)
    runs_by_set: dict[str, int] = field(default_factory=dict)
    arm_names: int = 0
    arms_in_largest_run: int = 0
    traces: int = 0
    frames: int = 0
    diagnostics: list[Diagnostic] = field(default_factory=list)

    @property
    def errors(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.level == "error"]

    @property
    def warnings(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.level == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {"root": self.root, "ok": self.ok, "schema_version": SCHEMA_VERSION, "runs": self.runs,
                "runs_by_mode": self.runs_by_mode, "runs_by_set": self.runs_by_set, "arm_names": self.arm_names,
                "arms_in_largest_run": self.arms_in_largest_run, "traces": self.traces, "frames": self.frames,
                "errors": [str(d) for d in self.errors], "warnings": [str(d) for d in self.warnings]}

    def format(self, limit: int = 20) -> str:
        sets = ", ".join(f"{name} {count}" for name, count in sorted(self.runs_by_set.items()))
        modes = ", ".join(f"{name} {count}" for name, count in sorted(self.runs_by_mode.items()))
        lines = [f"trace archive: {self.root}",
                 f"  runs: {self.runs:,} ({modes})" if self.runs else "  runs: 0",
                 f"  sets: {sets}",
                 f"  arm names: {self.arm_names}; arms in the largest run: {self.arms_in_largest_run}",
                 f"  trace files checked: {self.traces:,} ({self.frames:,} frames)",
                 f"  errors: {len(self.errors)}; warnings: {len(self.warnings)}"]
        for group in (self.errors, self.warnings):
            lines += [f"  {d}" for d in group[:limit]]
            if len(group) > limit:
                lines.append(f"  ... and {len(group) - limit} more")
        lines.append("  result: " + ("PASS" if self.ok else "FAIL"))
        return "\n".join(lines)


def validate_trace_arrays(arrays: dict[str, np.ndarray], where: str = "trace") -> list[Diagnostic]:
    """Checks of the arrays of one trace file."""
    out: list[Diagnostic] = []

    def error(message: str) -> None:
        out.append(Diagnostic("error", where, message))

    def warning(message: str) -> None:
        out.append(Diagnostic("warning", where, message))

    if "base_ms" not in arrays:
        error("no `base_ms`")
    elif np.ndim(arrays["base_ms"]) != 0 or not np.isfinite(arrays["base_ms"]):
        error("`base_ms` is not one finite number")
    tracks = sorted(int(m.group(2)) for m in map(_TRACK.match, arrays) if m and m.group(1) == "latency")
    if not tracks:
        error("no `latency_0`")
        return out
    if tracks != list(range(len(tracks))):
        error(f"the tracks are {tracks}; they must be 0, 1, ... with no gap")
    for track in tracks:
        latency = arrays[f"latency_{track}"]
        if latency.ndim != 1 or latency.dtype.kind != "f":
            error(f"`latency_{track}` is not a one-dimensional float array")
            continue
        if np.isinf(latency).any():
            error(f"`latency_{track}` has an infinite value (a lost frame is NaN)")
        if (latency[~np.isnan(latency)] < 0).any():
            warning(f"`latency_{track}` has a negative value (the two clocks have an offset)")
        clip = arrays.get(f"clip_{track}")
        if clip is None:
            error(f"no `clip_{track}`")
        elif clip.ndim != 1 or clip.dtype.kind not in "iu" or len(clip) != len(latency):
            error(f"`clip_{track}` is not an integer array with the length of `latency_{track}`")
        elif len(clip) and (clip.min() < 0 or (np.diff(clip.astype(np.int64)) < 0).any()):
            error(f"`clip_{track}` has a negative index or is not in the order of the session")
    first = arrays["latency_0"]
    if first.ndim == 1 and first.dtype.kind == "f" and "base_ms" in arrays and np.ndim(arrays["base_ms"]) == 0:
        got = first[~np.isnan(first)]
        if len(got) and abs(float(got.min()) - float(arrays["base_ms"])) > 0.01:
            error(f"`base_ms` ({float(arrays['base_ms']):.3f}) is not the smallest value of `latency_0` ({float(got.min()):.3f})")
    frames = len(first) if first.ndim == 1 else 0
    for key, value in arrays.items():
        if key == "base_ms" or _TRACK.match(key):
            continue
        if key.startswith("status_"):
            if value.ndim != 1 or value.dtype.kind not in "iu" or len(value) != frames:
                error(f"`{key}` is not an integer array with the length of `latency_0`")
            elif len(value) and (value.min() < 0 or value.max() >= len(STATUS_NAMES)):
                error(f"`{key}` has a value outside 0 to {len(STATUS_NAMES) - 1}")
        elif key in ("delay_adaptive", "latency_effective"):
            if value.ndim != 1 or value.dtype.kind != "f" or len(value) != frames:
                error(f"`{key}` is not a float array with the length of `latency_0`")
            elif key == "delay_adaptive" and (not np.isfinite(value).all() or (value < 0).any()):
                error("`delay_adaptive` has a value that is not finite or is negative")
            elif key == "latency_effective" and first.ndim == 1:
                both = ~np.isnan(first) & ~np.isnan(value)
                if (value[both] > first[both] + 0.01).any():
                    error("`latency_effective` is larger than `latency_0` for a frame that arrived")
                if (np.isnan(value) & ~np.isnan(first)).any():
                    error("`latency_effective` is NaN for a frame that arrived")
        else:
            warning(f"unknown array `{key}`")
    if "delay_adaptive" in arrays and "status_adaptive" not in arrays:
        warning("`delay_adaptive` with no `status_adaptive`")
    return out


def validate_trace_file(path: str | Path, where: str | None = None) -> tuple[list[Diagnostic], int]:
    """Checks of one ``.npz`` trace file. Returns the diagnostics and the number of frames of track 0."""
    where = where or str(path)
    try:
        with np.load(path, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
    except Exception as problem:  # a file that numpy cannot read
        return [Diagnostic("error", where, f"cannot read the file ({type(problem).__name__}: {problem})")], 0
    frames = len(arrays["latency_0"]) if "latency_0" in arrays and arrays["latency_0"].ndim == 1 else 0
    return validate_trace_arrays(arrays, where), frames


def _read_json(path: Path, where: str, out: list[Diagnostic]):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        out.append(Diagnostic("error", where, "the file does not exist"))
    except (json.JSONDecodeError, UnicodeDecodeError) as problem:
        out.append(Diagnostic("error", where, f"not valid JSON ({problem})"))
    return None


def validate_trace_dir(path: str | Path, max_runs: int | None = None, arrays: bool = True) -> ValidationReport:
    """Validate a trace archive against the schema of this module.

    ``max_runs``: read the trace files of the first ``max_runs`` runs only (the manifest and
    each ``meta.json`` are always checked). ``arrays=False``: do not open the trace files.
    Returns a :class:`ValidationReport` with a list of errors and warnings; ``report.ok`` is
    true when the archive has no error.
    """
    root = Path(path)
    report = ValidationReport(str(path))
    out = report.diagnostics
    if not root.is_dir():
        out.append(Diagnostic("error", str(path), "not a directory"))
        return report
    manifest = _read_json(root / "MANIFEST.json", "MANIFEST.json", out)
    if manifest is None:
        return report
    if not isinstance(manifest, dict) or not isinstance(manifest.get("runs"), list):
        out.append(Diagnostic("error", "MANIFEST.json", "no list `runs`"))
        return report
    if not isinstance(manifest.get("policies"), dict):
        out.append(Diagnostic("warning", "MANIFEST.json", "no object `policies` (the meaning of each receiver policy)"))
    packs = root / str(manifest.get("packs", "packs/"))
    seen: set[tuple] = set()
    names: set[str] = set()
    for number, entry in enumerate(manifest["runs"]):
        where = f"MANIFEST.json runs[{number}]"
        if not isinstance(entry, dict):
            out.append(Diagnostic("error", where, "not an object"))
            continue
        missing = [key for key in MANIFEST_RUN_KEYS if key not in entry]
        if missing:
            out.append(Diagnostic("error", where, f"no key {', '.join(missing)}"))
            continue
        where = str(entry["path"])
        report.runs += 1
        report.runs_by_mode[entry["mode"]] = report.runs_by_mode.get(entry["mode"], 0) + 1
        report.runs_by_set[entry["set"]] = report.runs_by_set.get(entry["set"], 0) + 1
        if (entry["set"], entry["run"]) in seen:
            out.append(Diagnostic("error", where, "this (set, run) is in the manifest two times"))
        seen.add((entry["set"], entry["run"]))
        if entry["mode"] not in MODES:
            out.append(Diagnostic("error", where, f"mode {entry['mode']!r} is not one of {MODES}"))
        if entry["topology"] not in TOPOLOGIES:
            out.append(Diagnostic("warning", where, f"topology {entry['topology']!r} is not one of {TOPOLOGIES}"))
        if not isinstance(entry["rtt_ms"], (int, float)) or not isinstance(entry["seed"], int):
            out.append(Diagnostic("error", where, "`rtt_ms` is not a number or `seed` is not an integer"))
        if Path(str(entry["path"])).is_absolute() or ".." in Path(str(entry["path"])).parts:
            out.append(Diagnostic("error", where, "`path` is not a path below the root of the archive"))
            continue
        arms = entry["arms"] if isinstance(entry["arms"], list) else []
        if not arms or len(set(arms)) != len(arms):
            out.append(Diagnostic("error", where, "`arms` is empty or has one name two times"))
        for name in arms:
            try:
                ArmName.parse(str(name))
            except ValueError as problem:
                out.append(Diagnostic("error", where, str(problem)))
        names.update(map(str, arms))
        report.arms_in_largest_run = max(report.arms_in_largest_run, len(arms))
        run = root / entry["path"]
        meta = _read_json(run / "meta.json", f"{where}/meta.json", out)
        failed: list[str] = []
        if isinstance(meta, dict):
            gone = [key for key in META_KEYS if key not in meta]
            if gone:
                out.append(Diagnostic("error", f"{where}/meta.json", f"no key {', '.join(gone)}"))
            for key in ("mode", "rtt_ms", "profile", "seed", "topology"):
                if key in meta and meta[key] != entry[key]:
                    out.append(Diagnostic("error", f"{where}/meta.json", f"`{key}` is {meta[key]!r}; the manifest has {entry[key]!r}"))
            meta_arms = [arm.get("name") if isinstance(arm, dict) else None for arm in meta.get("arms", [])]
            if meta_arms != arms:
                out.append(Diagnostic("error", f"{where}/meta.json", "the arm names are not those of the manifest"))
            failed = list(meta.get("failed_arms", []))
            if packs.is_dir():
                for arm in meta.get("arms", []):
                    if isinstance(arm, dict) and arm.get("pack") and not (packs / f"{arm['pack']}.vbp").is_file():
                        out.append(Diagnostic("warning", f"{where}/meta.json", f"no pack file for {arm.get('name')} ({arm['pack']}.vbp)"))
        traces = entry["traces"] if isinstance(entry["traces"], list) else []
        for name in traces:
            if not str(name).endswith(".npz") or str(name)[:-4] not in arms:
                out.append(Diagnostic("error", where, f"trace file {name} is not <arm>.npz of an arm of the run"))
        on_disk = sorted(p.name for p in (run / "traces").glob("*.npz")) if (run / "traces").is_dir() else []
        if sorted(traces) != on_disk:
            out.append(Diagnostic("error", where, f"the manifest lists {len(traces)} trace files; the directory has {len(on_disk)}"))
        if entry["mode"] == "uplink":
            for name in arms:
                if f"{name}.npz" not in traces and name not in failed:
                    out.append(Diagnostic("warning", where, f"no trace of the arm {name}"))
        if arrays and (max_runs is None or number < max_runs):
            for name in traces:
                if (run / "traces" / str(name)).is_file():
                    found, frames = validate_trace_file(run / "traces" / str(name), f"{where}/traces/{name}")
                    out.extend(found)
                    report.traces += 1
                    report.frames += frames
    report.arm_names = len(names)
    if not report.runs:
        out.append(Diagnostic("error", "MANIFEST.json", "no run"))
    return report


def write_run(root: str | Path, trace_set: str, run: str, *, mode: str = "uplink", topology: str = "netns",
              rtt_ms: float, profile: str, seed: int, seconds: float, traces: dict[str, FrameTrace | None],
              extra_meta: dict | None = None) -> Path:
    """Write one run of a custom transport: ``meta.json`` and one trace file for each arm.

    ``traces``: arm name -> trace (``None`` for an arm with no trace, for example a downlink arm).
    ``extra_meta``: more keys for ``meta.json`` (packet counters, software versions, notes).
    """
    for name in traces:
        ArmName.parse(name)
    directory = Path(root) / "runs" / trace_set / run
    directory.mkdir(parents=True, exist_ok=True)
    meta = {"mode": mode, "rtt_ms": rtt_ms, "profile": profile, "seed": seed, "topology": topology,
            "seconds": seconds, "arms": [{"name": name} for name in traces], "failed_arms": [], **(extra_meta or {})}
    (directory / "meta.json").write_text(json.dumps(meta, indent=1))
    for name, trace in traces.items():
        if trace is not None:
            trace.save(directory / "traces" / f"{name}.npz")
    return directory


def write_manifest(root: str | Path, policies: dict[str, str] | None = None) -> dict:
    """Write ``MANIFEST.json`` from the runs that are below ``<root>/runs``. Returns the manifest."""
    root = Path(root)
    manifest: dict = {"packs": "packs/", "policies": dict(policies or POLICY_TEXT), "runs": []}
    for meta_path in sorted((root / "runs").rglob("meta.json")):
        run = meta_path.parent
        meta = json.loads(meta_path.read_text())
        manifest["runs"].append({
            "set": run.parent.name, "run": run.name, "mode": meta["mode"], "topology": meta["topology"],
            "rtt_ms": meta["rtt_ms"], "profile": meta["profile"], "seed": meta["seed"],
            "path": run.relative_to(root).as_posix(), "arms": [arm["name"] for arm in meta["arms"]],
            "traces": sorted(p.name for p in (run / "traces").glob("*.npz")) if (run / "traces").is_dir() else []})
    (root / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    return manifest

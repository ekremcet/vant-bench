#!/usr/bin/env python3
"""Metrics of the runs of the transport harness.

    python -m harness.analysis.metrics RUNS_DIR [--traces] [--jobs 6]

For each run directory below ``RUNS_DIR`` (a directory with ``meta.json``) it writes
``summary.json``: one row for each arm (uplink) or for each arm and utterance (downlink).
With ``--traces`` it also writes ``traces/<arm>.npz``: the latency of each frame of each
track, and the frame status of each jitter-buffer policy for the Opus arms.

Definitions (uplink)
    latency          receive time of a frame at the server minus its scheduled capture time
    base             smallest latency of the arm in the run (the path delay)
    delivered        share of the frames that arrive (at any time)
    ot_<D>           share of the frames with a latency of ``base + D`` ms or less
    end of turn      for each clip: the time at which the server has all frames up to the
                     last spoken frame, minus the time at which that frame arrives on a
                     path with no loss (its capture time + base). ``eot_*`` uses the clips
                     in which all these frames arrive; ``lossless_clips`` is their share.
    wire rate        IP bytes of the arm at the client (before the shaper), from the packet
                     counters: ``up`` = sent by the client, ``down`` = sent to the client.

The jitter-buffer policies of the Opus arms are in ``jitter.py``.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import evt, jitter

PACKS = Path(os.environ.get("VB_PACKS", "/opt/vant-bench/packs"))
THRESHOLDS = (40, 60, 100, 160, 240, 500, 1500)
START_PHASE_S = 10.0
GATE_A_TAIL_S = 3.0  # silence after the speech of a Gate A clip: 1.5 s of the clip and 1.5 s added


def percentiles(values: np.ndarray, prefix: str) -> dict:
    values = values[~np.isnan(values)]
    if not len(values):
        return {f"{prefix}{k}": None for k in ("p50", "p95", "p99", "max", "mean")}
    q = np.percentile(values, [50, 95, 99, 100])
    return {f"{prefix}p50": float(q[0]), f"{prefix}p95": float(q[1]), f"{prefix}p99": float(q[2]),
            f"{prefix}max": float(q[3]), f"{prefix}mean": float(values.mean())}


def arm_identity(meta: dict, arm: dict, pack: evt.Pack) -> dict:
    session, rest = arm["name"].split(".", 1)
    name, _, relay = rest.partition("@")
    carrier = "moq" if relay else ("ws" if name.startswith("ws") else "webrtc")
    return {"run": meta.get("run", ""), "set": meta.get("set", ""), "mode": meta["mode"], "topology": meta["topology"],
            "rtt_ms": meta["rtt_ms"], "profile": meta["profile"], "seed": meta["seed"], "cc": meta.get("cc", "bbr"),
            "session": session, "arm": name, "relay": relay, "carrier": carrier, "family": pack.header["family"],
            "variant": pack.header["variant"], "layout": pack.header["layout"]}


def wire(meta: dict, arm: dict, seconds: float) -> dict:
    out = {}
    for direction in ("up", "down"):
        entry = next((meta["counters"][direction][f"{proto}:{arm['port']}"] for proto in ("udp", "tcp")
                      if f"{proto}:{arm['port']}" in meta["counters"][direction]), {"bytes": 0, "packets": 0})
        out[f"{direction}_kbps"] = entry["bytes"] * 8 / seconds / 1000
        out[f"{direction}_packets"] = entry["packets"]
        out[f"{direction}_bytes"] = entry["bytes"]
    return out


def session_info(name: str) -> dict:
    return json.loads((PACKS / f"{name}.session.json").read_text())


def last_spoken_frame(clip: dict, session: str, frame_us: float, frames: int) -> int:
    speech_end = clip["speech_seconds"] if session.startswith("fd") else clip["seconds"] - GATE_A_TAIL_S
    return int(min(frames - 1, max(0, np.ceil(speech_end * 1e6 / frame_us) - 1)))


def end_of_turn(clip_of: np.ndarray, sched: np.ndarray, arrival: np.ndarray, base: float, info: dict, session: str,
                frame_us: float, deadline_ms: float) -> dict:
    """End-of-turn delay of each clip. ``arrival``: ms, NaN = not received."""
    added, added_all, lossless, missing = [], [], [], []
    for clip in info["clips"]:
        index = np.flatnonzero(clip_of == clip["index"])
        if not len(index):
            continue
        last = last_spoken_frame(clip, session, frame_us, len(index))
        part = index[: last + 1]
        got = ~np.isnan(arrival[part])
        reference = sched[part[-1]] + base
        missing.append(int((~got).sum()))
        lossless.append(bool(got.all()))
        if got.all():
            added.append(float(max(0.0, arrival[part].max() - reference)))
        # A missing frame is known as lost when its deadline passes (0 for a track with no retransmission).
        known = np.where(got, arrival[part], sched[part] + base + deadline_ms)
        added_all.append(float(max(0.0, known.max() - reference)))
    out = {"clips": len(lossless), "lossless_clips": float(np.mean(lossless)) if lossless else None,
           "missing_frames_per_clip": float(np.mean(missing)) if missing else None}
    out.update(percentiles(np.array(added, dtype=float), "eot_"))
    out.update(percentiles(np.array(added_all, dtype=float), "eot_all_"))
    return out


def track_metrics(prefix: str, sched: np.ndarray, arrival: np.ndarray, base: float, path: float | None = None) -> dict:
    """``path``: the delay of the path with no queue (known on one host); ``pot_<D>`` counts from it."""
    latency = arrival - sched
    got = ~np.isnan(arrival)
    out = {f"{prefix}frames": int(len(sched)), f"{prefix}delivered": float(got.mean()) if len(sched) else None}
    out.update(percentiles(latency, f"{prefix}lat_"))
    for threshold in THRESHOLDS:
        out[f"{prefix}ot_{threshold}"] = float((latency <= base + threshold).mean()) if len(sched) else None
        if path is not None:
            out[f"{prefix}pot_{threshold}"] = float((latency <= path + threshold).mean()) if len(sched) else None
    for name, mask in (("start", sched < START_PHASE_S * 1000), ("steady", sched >= START_PHASE_S * 1000)):
        if mask.any():
            out[f"{prefix}{name}_delivered"] = float(got[mask].mean())
            part = latency[mask]
            part = part[~np.isnan(part)]
            out[f"{prefix}{name}_p50"] = float(np.percentile(part, 50)) if len(part) else None
            out[f"{prefix}{name}_p95"] = float(np.percentile(part, 95)) if len(part) else None
    return out


def opus_policies(sched: np.ndarray, arrival: np.ndarray, base: float, features: jitter.Features, clip_of: np.ndarray,
                  info: dict, session: str, frame_us: float = 20_000) -> tuple[dict, dict]:
    """Jitter-buffer policies of an Opus arm. Returns (summary fields, arrays for the trace).

    ``frame_us``: the packet time of the pack. The policies work on packets and on times, thus a
    packet of 40 or 60 ms is one unit of loss, of repair, and of concealment.
    """
    out, arrays = {}, {}
    # The receiver tracks the base delay (it moves with a queue that stays full).
    tracked = jitter.rolling_base(sched, arrival)
    out["tracked_base_p50"] = float(np.median(tracked))
    out["tracked_base_max"] = float(tracked.max()) if len(tracked) else None
    runs = {
        "strict40": jitter.strict(sched, arrival, features, tracked, 40.0),
        "strict60": jitter.strict(sched, arrival, features, tracked, 60.0),
        "adaptive": jitter.adaptive(sched, arrival, features, tracked),
        # A fixed playout point 240 ms after the capture (the full-duplex deadline of the MOQT arms).
        "age240": jitter.strict(sched, arrival, features, 0.0, 240.0),
    }
    base = tracked
    n = max(1, len(sched))
    for name, result in runs.items():
        status = result["status"]
        count = jitter.counts(status)
        out[f"{name}_plc"] = count["plc"] / n
        out[f"{name}_repaired"] = (count["lbrr"] + count["red"] + count["dred"]) / n
        out[f"{name}_held"] = count["held"] / n
        out[f"{name}_late_dropped"] = result["late_dropped"] / n
        arrays[f"status_{name}"] = status
    delay = runs["adaptive"]["delay_ms"]
    arrays["delay_adaptive"] = delay.astype(np.float32)
    out.update(percentiles(delay, "adaptive_delay_"))
    per_clip_mean, per_clip_max, at_end = [], [], []
    for clip in info["clips"]:
        index = np.flatnonzero(clip_of == clip["index"])
        if len(index):
            per_clip_mean.append(delay[index].mean())
            per_clip_max.append(delay[index].max())
            at_end.append(delay[index[last_spoken_frame(clip, session, frame_us, len(index))]])
    out["adaptive_utt_delay_mean"] = float(np.mean(per_clip_mean)) if per_clip_mean else None
    out["adaptive_utt_delay_max_p50"] = float(np.median(per_clip_max)) if per_clip_max else None
    out["adaptive_utt_delay_max_p95"] = float(np.percentile(per_clip_max, 95)) if per_clip_max else None
    out["adaptive_utt_delay_max"] = float(np.max(per_clip_max)) if per_clip_max else None
    out.update(percentiles(np.array(at_end, dtype=float), "adaptive_eot_"))
    best = jitter.ideal(sched, arrival, features, base)
    count = jitter.counts(best["status"])
    lost = int(np.isnan(arrival).sum())
    out["ideal_plc"] = count["plc"] / n
    out["ideal_repaired"] = (count["lbrr"] + count["red"] + count["dred"]) / n
    out["ideal_repaired_of_lost"] = (count["lbrr"] + count["red"] + count["dred"]) / lost if lost else None
    out.update(percentiles(best["repair_wait_ms"], "repair_wait_"))
    arrays["status_ideal"] = best["status"]
    return out, arrays


def _dynamic_uplink_arm(meta: dict, arm: dict, out_dir: Path, traces: bool) -> dict:
    """Metrics for a live dynamic WebRTC arm that switches between pre-encoded Opus packs mid-session."""
    from . import features as feature_module

    base_pack = evt.load_pack(str(PACKS / f"{arm['pack']}.vbp"))
    alt_names = list(arm.get("alt_packs", []))
    all_packs = [base_pack] + [evt.load_pack(str(PACKS / f"{name}.vbp")) for name in alt_names]
    all_pack_names = [arm["pack"]] + alt_names
    row = arm_identity(meta, arm, base_pack)
    session = row["session"]
    info = session_info(session)
    start = meta["start_ns"]
    sent = evt.events(out_dir / f"{arm['name']}.client.evt")
    received = evt.events(out_dir / f"{arm['name']}.server.evt")
    seconds = min(meta["seconds"], info["seconds"])
    row.update(wire(meta, arm, seconds))
    row["streams_acked"] = 0
    row["streams_reset"] = 0
    row["send_failed"] = int((sent["kind"] == evt.SEND_FAIL).sum())
    ready = sent[sent["kind"] == evt.READY]
    row["ready_before_start_ms"] = float((start - int(ready["t1"][0])) / 1e6) if len(ready) else None

    send = sent[sent["kind"] == evt.SEND]
    row["send_late_p99_ms"] = float(np.percentile((send["t2"] - send["t1"]) / 1e6, 99)) if len(send) else None
    row["payload_kbps"] = float(send["a"].sum() * 8 / seconds / 1000) if len(send) else 0.0

    # Verify strict monotonic RTP sequence continuity on sender and monotonic timestamps on receiver.
    send_seqs = send["seq"].astype(np.int64)
    expected_seqs = np.arange(len(send_seqs), dtype=np.int64)
    row["rtp_seq_discontinuities"] = int((send_seqs != expected_seqs).sum())
    recv_ev = received[received["kind"] == evt.RECV]
    recv_ts = recv_ev["t2"].astype(np.int64)
    row["rtp_ts_non_monotonic"] = int((np.diff(recv_ts) <= 0).sum()) if len(recv_ts) > 1 else 0

    n = len(send)
    sched = (send["t1"].astype(np.int64) - start) / 1e6
    clip_of = send["utt"].astype(np.int16)
    pack_idx = send["track"].astype(np.int32)
    send_crc = send["b"]

    got_ns = np.zeros(n, dtype=np.uint64)
    crc_mismatch = 0
    if len(recv_ev):
        rseq = recv_ev["seq"].astype(np.int64)
        ok = (rseq >= 0) & (rseq < n)
        order = np.argsort(recv_ev["t1"][ok], kind="stable")[::-1]
        idx_ok = rseq[ok][order]
        got_ns[idx_ok] = recv_ev["t1"][ok][order]
        crc_mismatch = int((recv_ev["b"][ok][order] != send_crc[idx_ok]).sum())
    row["crc_mismatches"] = crc_mismatch

    arrival = np.where(got_ns > 0, (got_ns.astype(np.int64) - start) / 1e6, np.nan)
    latency = arrival - sched
    base = float(np.nanmin(latency)) if (~np.isnan(latency)).any() else float(meta["rtt_ms"] / 2)
    path = meta["rtt_ms"] / 2 if meta["topology"] == "netns" else base
    row["base_ms"] = base
    row["path_ms"] = path
    row.update(track_metrics("a_", sched, arrival, base, path))
    row["a_deadline_ms"] = 0.0
    row["a_delivery"] = "stream"

    # Per-packet Opus features from whichever pack generated each transmitted packet.
    pack_features = [feature_module.load(PACKS / f"{p.rsplit('__', 1)[0]}__plain.vbp") for p in all_pack_names]
    pack_t_us = [p.track(0)["t_us"] for p in all_packs]
    lbrr = np.zeros(n, dtype=bool)
    red = np.zeros(n, dtype=bool)
    dred_frames = np.zeros(n, dtype=np.int16)
    t_us_sent = (send["t1"].astype(np.int64) - start) // 1000
    for i in range(n):
        pi = int(pack_idx[i])
        if pi < len(all_packs):
            ts_arr = pack_t_us[pi]
            k = int(np.searchsorted(ts_arr, t_us_sent[i]))
            if k >= len(ts_arr):
                k = len(ts_arr) - 1
            elif k > 0 and abs(int(ts_arr[k - 1]) - int(t_us_sent[i])) < abs(int(ts_arr[k]) - int(t_us_sent[i])):
                k -= 1
            feat = pack_features[pi]
            lbrr[i] = bool(feat.lbrr[k])
            red[i] = bool(feat.red[k])
            dred_frames[i] = int(feat.dred_frames[k])
    dyn_features = jitter.Features(clip_of, lbrr, red, dred_frames)
    fields, policy_arrays = opus_policies(sched, arrival, base, dyn_features, clip_of, info, session, base_pack.frame_us)
    row.update(fields)

    # Dynamic mode-switch and telemetry summary.
    sw_ev = sent[sent["kind"] == evt.MODE_SWITCH]
    telem_ev = sent[sent["kind"] == evt.TELEMETRY]
    row["mode_switches"] = int(len(sw_ev))
    row["telemetry_windows"] = int(len(telem_ev))
    for pi in range(len(all_packs)):
        row[f"mode{pi}_share"] = float((pack_idx == pi).mean()) if n else 0.0

    arrays: dict[str, np.ndarray] = {
        "latency_0": latency.astype(np.float32),
        "clip_0": clip_of,
    }
    arrays.update(policy_arrays)
    if traces:
        (out_dir / "traces").mkdir(exist_ok=True)
        np.savez_compressed(out_dir / "traces" / f"{arm['name']}.npz", base_ms=np.float32(base), **arrays)
    return row


def uplink_arm(meta: dict, arm: dict, out_dir: Path, traces: bool) -> dict:
    if arm.get("dynamic") or arm.get("alt_packs"):
        return _dynamic_uplink_arm(meta, arm, out_dir, traces)
    pack = evt.load_pack(str(PACKS / f"{arm['pack']}.vbp"))
    row = arm_identity(meta, arm, pack)
    session = row["session"]
    info = session_info(session)
    start = meta["start_ns"]
    sent = evt.events(out_dir / f"{arm['name']}.client.evt")
    received = evt.events(out_dir / f"{arm['name']}.server.evt")
    seconds = meta["seconds"]
    row.update(wire(meta, arm, min(seconds, info["seconds"])))
    done = sent[sent["kind"] == evt.STREAM_DONE]
    row["streams_acked"] = int((done["a"] == 0).sum())
    row["streams_reset"] = int((done["a"] == 1).sum())
    row["nack_sent"] = int((received["kind"] == evt.NACK_SEND).sum())
    row["nack_recv"] = int((sent["kind"] == evt.NACK_RECV).sum())
    row["rtx_sent"] = int((sent["kind"] == evt.RTX_SEND).sum())
    row["rtx_expired"] = int((sent["kind"] == evt.RTX_EXPIRED).sum())
    row["send_failed"] = int((sent["kind"] == evt.SEND_FAIL).sum())
    ready = sent[sent["kind"] == evt.READY]
    row["ready_before_start_ms"] = float((start - int(ready["t1"][0])) / 1e6) if len(ready) else None
    send = sent[sent["kind"] == evt.SEND]
    row["send_late_p99_ms"] = float(np.percentile((send["t2"] - send["t1"]) / 1e6, 99)) if len(send) else None
    row["payload_kbps"] = float(send["a"].sum() * 8 / min(seconds, info["seconds"]) / 1000) if len(send) else 0.0

    arrays: dict[str, np.ndarray] = {}
    tracks = []
    for index, spec in enumerate(pack.tracks):
        rows = pack.track(index)
        rows = rows[rows["t_us"] < seconds * 1e6]
        sched = rows["t_us"] / 1000.0
        got = evt.arrivals(pack, received, index)[: len(rows)]
        arrival = np.where(got > 0, (got.astype(np.int64) - start) / 1e6, np.nan)
        tracks.append((spec, rows, sched, arrival))
        arrays[f"latency_{index}"] = (arrival - sched).astype(np.float32)
        arrays[f"clip_{index}"] = rows["utt"].astype(np.int16)
    latency0 = tracks[0][3] - tracks[0][2]
    base = float(np.nanmin(latency0)) if (~np.isnan(latency0)).any() else float(meta["rtt_ms"] / 2)
    row["base_ms"] = base
    # The path delay with no queue: set on one host; the smallest delay of the run on the machines.
    path = meta["rtt_ms"] / 2 if meta["topology"] == "netns" else base
    row["path_ms"] = path
    for index, (spec, rows, sched, arrival) in enumerate(tracks):
        prefix = "a_" if index == 0 else "b_"
        row.update(track_metrics(prefix, sched, arrival, base, path))
        deadline = float(arm.get("nack_deadline_ms", 0)) if row["carrier"] == "webrtc" else (
            float(spec.get("deadline_ms", 0)) if spec.get("delivery") == "stream" else 0.0)
        row[f"{prefix}deadline_ms"] = deadline
        row[f"{prefix}delivery"] = spec.get("delivery")
        eot = end_of_turn(rows["utt"], sched, arrival, base, info, session, pack.frame_us, deadline)
        row.update({f"{prefix}{key}": value for key, value in eot.items()})

    spec, rows, sched, arrival = tracks[0]
    if row["family"] == "opus":
        from . import features as feature_module

        features = feature_module.load(PACKS / f"{arm['pack'].rsplit('__', 1)[0]}__plain.vbp")
        if len(features.clip) != len(sched):
            features = jitter.Features(features.clip[: len(sched)], features.lbrr[: len(sched)],
                                       features.red[: len(sched)], features.dred_frames[: len(sched)])
        if row["carrier"] != "webrtc":
            # WebSocket and MOQT carry plain Opus packets with no redundancy of the codec.
            zero = np.zeros(len(sched), dtype=bool)
            features = jitter.Features(features.clip, zero, zero, np.zeros(len(sched), dtype=np.int16))
        fields, policy_arrays = opus_policies(sched, arrival, base, features, rows["utt"], info, session, pack.frame_us)
        row.update(fields)
        arrays.update(policy_arrays)
    if row["variant"] == "haru_dup1":
        # Frame i is in packet i and in packet i + 1 (same clip).
        nxt = np.full(len(arrival), np.nan)
        same = rows["utt"][1:] == rows["utt"][:-1]
        nxt[:-1] = np.where(same, arrival[1:], np.nan)
        effective = np.fmin(arrival, nxt)
        row.update(track_metrics("eff_", sched, effective, base, path))
        eot = end_of_turn(rows["utt"], sched, effective, base, info, session, pack.frame_us, 0.0)
        row.update({f"eff_{key}": value for key, value in eot.items()})
        arrays["latency_effective"] = (effective - sched).astype(np.float32)
    if len(tracks) == 2:
        a, b = tracks[0][3], tracks[1][3]
        n = min(len(a), len(b))
        row["split_full"] = float((~np.isnan(a[:n]) & ~np.isnan(b[:n])).mean())
        row["split_a_only"] = float((~np.isnan(a[:n]) & np.isnan(b[:n])).mean())
        row["split_none"] = float(np.isnan(a[:n]).mean())
    if traces:
        (out_dir / "traces").mkdir(exist_ok=True)
        np.savez_compressed(out_dir / "traces" / f"{arm['name']}.npz", base_ms=np.float32(base), **arrays)
    return row


# ------------------------------------------------------------------ downlink

def downlink_arm(meta: dict, arm: dict, out_dir: Path) -> list[dict]:
    """One row for each utterance of a downlink arm, for each playout policy of the arm."""
    pack = evt.load_pack(str(PACKS / f"{arm['pack']}.vbp"))
    identity = arm_identity(meta, arm, pack)
    info = session_info(identity["session"])
    start = meta["start_ns"]
    server = evt.events(out_dir / f"{arm['name']}.server.evt")
    client = evt.events(out_dir / f"{arm['name']}.client.evt")
    rows = pack.track(0)
    frame_ms = pack.frame_us / 1000.0
    got = evt.arrivals(pack, client, 0)
    arrival = np.where(got > 0, (got.astype(np.int64) - start) / 1e6, np.nan)
    sched = rows["t_us"] / 1000.0
    paced = identity["carrier"] == "webrtc"
    traffic = wire(meta, arm, min(meta["seconds"], info["seconds"]))
    send = server[server["kind"] == evt.SEND]
    sent_flag = np.zeros(len(rows), dtype=bool)
    sent_flag[send["seq"][send["seq"] < len(rows)]] = True
    payload_sent = float(rows["size"][sent_flag].sum())
    frames_sent = int(sent_flag.sum())
    # IP bytes of one frame on the wire: payload and the mean overhead of the arm in this run.
    overhead = max(0.0, (traffic["down_bytes"] - payload_sent) / frames_sent) if frames_sent else 0.0
    latency = arrival - sched
    base = float(np.nanmin(latency)) if (~np.isnan(latency)).any() else meta["rtt_ms"] / 2

    def first(kind: int, utt: int, source: np.ndarray) -> float | None:
        events = source[(source["kind"] == kind) & (source["utt"] == utt)]
        return float((int(events["t1"].min()) - start) / 1e6) if len(events) else None

    features = None
    if paced:
        from . import features as feature_module

        features = feature_module.load(PACKS / f"{arm['pack']}.vbp")
    out = []
    for clip in info["clips"]:
        utt = clip["index"]
        index = np.flatnonzero(rows["utt"] == utt)
        if not len(index) or sched[index[0]] > meta["seconds"] * 1000:
            continue
        t0 = sched[index[0]]
        arr = arrival[index]
        was_sent = sent_flag[index]
        n_sent = int(was_sent.sum())
        barge = first(evt.MIC_SEND, utt, client)
        detect = first(evt.CANCEL, utt, server)
        flush = first(evt.FLUSH_RECV, utt, client)
        reset = first(evt.RESET_RECV, utt, client)
        signals = [t for t in (flush, reset) if t is not None]
        common = dict(identity, utt=utt, frames=len(index), frames_sent=n_sent, seconds=clip["seconds"],
                      bargein_ms=clip.get("bargein_ms", -1), barge_at_ms=barge - t0 if barge is not None else None,
                      detect_ms=detect - barge if barge is not None and detect is not None else None,
                      first_arrival_ms=float(arr[0] - t0) if not np.isnan(arr[0]) else None,
                      # Delivery lag: arrival of a frame minus its generation time.
                      lag_p50_ms=float(np.nanpercentile(arr - sched[index], 50)) if (~np.isnan(arr)).any() else None,
                      lag_p95_ms=float(np.nanpercentile(arr - sched[index], 95)) if (~np.isnan(arr)).any() else None,
                      lag_max_ms=float(np.nanmax(arr - sched[index])) if (~np.isnan(arr)).any() else None,
                      payload_bytes_sent=int(rows["size"][index][was_sent].sum()),
                      wire_bytes_sent=float(rows["size"][index][was_sent].sum() + overhead * n_sent),
                      total_wire_bytes=traffic["down_bytes"], uplink_wire_bytes=traffic["up_bytes"])
        policies: dict[str, dict] = {}
        if paced:
            part = jitter.Features(features.clip[index], features.lbrr[index], features.red[index], features.dred_frames[index])
            # The server sends in real time: the capture time of a frame is its send time.
            capture = sched[index]
            for name, result in (("jb_strict60", jitter.strict(capture, arr, part, base, 60.0)),
                                 ("jb_dred_adaptive", jitter.adaptive(capture, arr, part, base))):
                playout = capture + base + result["delay_ms"]
                concealed = (result["status"] == jitter.PLC) & was_sent
                held = np.diff(np.concatenate([[result["delay_ms"][0] if len(playout) else 0.0], result["delay_ms"]]))
                hold_ms = float(np.clip(held, 0, None)[was_sent].sum())
                episodes = int((np.diff(np.concatenate([[0], concealed.astype(np.int8)])) == 1).sum()) + int((held > 1.0).sum())
                end = float(playout[was_sent][-1] + frame_ms) if n_sent else None
                played = n_sent
                policies[name] = {"ttfa_ms": float(playout[0] - t0) if n_sent else None,
                                  "stall_count": episodes, "stall_ms": float(concealed.sum() * frame_ms + hold_ms),
                                  "stop_at": end, "played": played}
        else:
            # Burst carriers: the client plays a frame when it has it, in order, from the first frame on.
            cursor, stalls, stall_ms, played, play_at = None, 0, 0.0, 0, []
            stop = min(signals) if signals else None
            for i in range(len(index)):
                if np.isnan(arr[i]):
                    break  # the frame never arrives (cancelled utterance)
                due = arr[i] if cursor is None else cursor
                at = max(due, arr[i])
                if stop is not None and at >= stop:
                    break
                if cursor is not None and arr[i] > cursor + 1.0:
                    stalls += 1
                    stall_ms += arr[i] - cursor
                play_at.append(at)
                cursor = at + frame_ms
                played += 1
            natural_end = cursor
            stop_at = min(stop, natural_end) if stop is not None and natural_end is not None else natural_end
            policies["burst"] = {"ttfa_ms": float(play_at[0] - t0) if play_at else None, "stall_count": stalls,
                                 "stall_ms": float(stall_ms), "stop_at": stop_at, "played": played}
        for name, policy in policies.items():
            row = dict(common, policy=name, ttfa_ms=policy["ttfa_ms"], stall_count=policy["stall_count"],
                       stall_ms=policy["stall_ms"], played_frames=policy["played"])
            played_ms = policy["played"] * frame_ms
            row["stall_pct"] = 100.0 * policy["stall_ms"] / played_ms if played_ms else None
            if barge is not None and policy["stop_at"] is not None:
                row["barge_in_stop_ms"] = float(max(0.0, policy["stop_at"] - barge))
                unplayed = was_sent.copy()
                unplayed[: policy["played"]] = False
                row["wasted_payload_bytes"] = int(rows["size"][index][unplayed].sum())
                row["wasted_wire_bytes"] = float(rows["size"][index][unplayed].sum() + overhead * unplayed.sum())
                row["wasted_audio_ms"] = float(unplayed.sum() * frame_ms)
            out.append(row)
    return out


def analyse_run(args: tuple[str, bool]) -> str:
    out_dir, traces = Path(args[0]), args[1]
    meta = json.loads((out_dir / "meta.json").read_text())
    meta["run"] = out_dir.name
    meta["set"] = out_dir.parent.name
    rows: list[dict] = []
    for arm in meta["arms"]:
        try:
            if meta["mode"] == "uplink":
                rows.append(uplink_arm(meta, arm, out_dir, traces))
            else:
                rows += downlink_arm(meta, arm, out_dir)
        except Exception as error:  # one broken arm does not stop the analysis of the run
            rows.append({"run": meta["run"], "set": meta["set"], "arm": arm["name"], "error": repr(error)})
    probe_path = out_dir / "probe.bin"
    probe = None
    if probe_path.exists():
        from . import probe as probe_module

        from harness.run.run_cell import PROBE_PPS

        probe = probe_module.analyse(probe_path, int(meta["seconds"] * PROBE_PPS), PROBE_PPS)
    (out_dir / "summary.json").write_text(json.dumps({"meta": {k: meta[k] for k in (
        "run", "set", "mode", "rtt_ms", "profile", "seed", "topology", "seconds", "failed_arms", "loadavg_start",
        "loadavg_end")}, "probe": probe, "rows": rows}))
    return f"{out_dir.name}: {len(rows)} rows"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", type=Path)
    parser.add_argument("--traces", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    todo = [str(p.parent) for p in sorted(args.runs.rglob("meta.json"))
            if args.force or not (p.parent / "summary.json").exists()]
    print(f"[metrics] {len(todo)} runs")
    with ProcessPoolExecutor(args.jobs) as pool:
        for line in pool.map(analyse_run, [(run, args.traces) for run in todo]):
            print("[metrics]", line, flush=True)


if __name__ == "__main__":
    main()

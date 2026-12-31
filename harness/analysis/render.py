#!/usr/bin/env python3
"""Rebuilds what the receiver has from a trace: Opus audio, Mimi tokens, Haru latents.

A trace (``traces/<arm>.npz`` of a run, from ``metrics.py --traces``) has the latency of
each frame and, for the Opus arms, the frame status of each jitter-buffer policy. The
payload bytes of each frame are in the pack of the arm; the carriers do not change them
(the receiver checks the CRC-32 of each payload). This module joins the two:

    Opus    PCM of each clip, decoded with libopus 1.6.1 in the order of the policy: normal
            decode, LBRR decode from the next packet, the RED copy, DRED decode from the
            repair packet, or concealment (Deep PLC).
    Mimi    codes ``[frames, codebooks]`` (int16) of each clip, -1 = erased.
    Haru    wire bytes ``[frames, 66]`` (uint8) of each clip and a ``lost`` flag for each frame.

    python -m harness.analysis.render --run RUN_DIR --packs PACKS_DIR --out OUT_DIR \
        [--arms NAME ...] [--opus-policies strict60 adaptive] [--deadline-ms 240]

For Mimi and Haru, a frame counts as received if it arrives at any time (``any``: the
cascaded consumer) or with a latency of ``--deadline-ms`` or less (``d<ms>``: the
full-duplex consumer). The same code runs on the harness machine and on the local
machine (``VANT_BENCH_OPUS_LIB`` names the libopus 1.6.1 build).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import evt, jitter


def clip_slices(clip_of: np.ndarray) -> dict[int, np.ndarray]:
    return {int(c): np.flatnonzero(clip_of == c) for c in np.unique(clip_of)}


def render_opus_clip(payloads: list[bytes], status: np.ndarray, arrived: np.ndarray, features: jitter.Features,
                     is_red: bool, num_samples: int, frame_ms: int = 20) -> np.ndarray:
    """PCM (float32, 24 kHz) of one clip. ``payloads``, ``status``, ``arrived``, ``features``: the frames of the clip.

    ``frame_ms``: the packet time of the pack (20 ms; 40 or 60 ms for the adapted modes of Stage 5).
    """
    from vant_bench import opus_codec
    from harness.run.packs import red_split

    def primary(k: int) -> bytes:
        return red_split(payloads[k])[0] if is_red else payloads[k]

    decoder = opus_codec.Decoder(dred=bool(features.dred_frames.any()), frame_ms=frame_ms)
    frame = decoder.frame
    reach = 1000 // frame_ms + 1  # packets in the largest DRED window (1 s)
    n = len(payloads)
    out = np.zeros(n * frame, dtype=np.float32)
    parsed = -1
    for i in range(n):
        s = int(status[i])
        if s in (jitter.OK, jitter.LATE_OK):
            pcm = decoder.decode(primary(i))
        elif s == jitter.LBRR and i + 1 < n:
            pcm = decoder.decode_lbrr(primary(i + 1))
        elif s == jitter.RED and i + 1 < n:
            redundant = red_split(payloads[i + 1])[1]
            pcm = decoder.decode(redundant) if redundant else decoder.conceal()
        elif s == jitter.DRED:
            # The first arrived packet after frame i whose DRED data reaches back to it.
            k = next((k for k in range(i + 1, min(n, i + reach)) if arrived[k] and features.dred_frames[k] >= k - i), None)
            if k is None:
                pcm = decoder.conceal()
            else:
                if parsed != k:
                    decoder.dred_parse(primary(k))
                    parsed = k
                pcm = decoder.dred_decode((k - i) * frame)
        else:
            pcm = decoder.conceal()
        out[i * frame : i * frame + len(pcm)] = pcm
    lookahead = opus_codec.Encoder(opus_codec.OpusConfig.for_mode("opus_plc")).lookahead
    aligned = out[lookahead : lookahead + num_samples]
    return np.pad(aligned, (0, max(0, num_samples - len(aligned))))


def received_mask(latency: np.ndarray, deadline_ms: float | None) -> np.ndarray:
    ok = ~np.isnan(latency)
    return ok if deadline_ms is None else ok & (np.nan_to_num(latency, nan=np.inf) <= deadline_ms)


def render_tokens(pack: evt.Pack, trace: dict, deadline_ms: float | None) -> dict[str, np.ndarray]:
    """Mimi codes of each clip (key = clip index as text), -1 = erased."""
    from harness.run.packs import unpack_bits

    variant = pack.header["variant"]
    total = 8 if variant.startswith("mimi8") else 32
    split = variant.endswith("_split")
    layout = [(0, 0, 4), (1, 4, total)] if split else [(0, 0, total)]
    out: dict[str, np.ndarray] = {}
    for track, lo, hi in layout:
        payloads = pack.track_payloads(track)
        latency = trace[f"latency_{track}"]
        ok = received_mask(latency, deadline_ms)
        for clip, index in clip_slices(trace[f"clip_{track}"]).items():
            codes = out.setdefault(str(clip), np.full((len(index), total), -1, dtype=np.int16))
            for row, i in enumerate(index):
                if ok[i]:
                    codes[row, lo:hi] = unpack_bits(payloads[i], hi - lo)
    return out


def render_haru(pack: evt.Pack, trace: dict, deadline_ms: float | None) -> dict[str, np.ndarray]:
    """Wire bytes of each clip (``<clip>``) and the lost flags (``<clip>.lost``)."""
    payloads = pack.track_payloads(0)
    dup = pack.header["variant"] == "haru_dup1"
    key = "latency_effective" if dup else "latency_0"
    ok = received_mask(trace[key], deadline_ms)
    own = received_mask(trace["latency_0"], deadline_ms)
    out: dict[str, np.ndarray] = {}
    for clip, index in clip_slices(trace["clip_0"]).items():
        wire = np.zeros((len(index), 66), dtype=np.uint8)
        for row, i in enumerate(index):
            if own[i]:
                wire[row] = np.frombuffer(payloads[i][:66], dtype=np.uint8)
            elif ok[i] and dup:
                wire[row] = np.frombuffer(payloads[i + 1][66:132], dtype=np.uint8)  # the copy in the next packet
        out[str(clip)] = wire
        out[f"{clip}.lost"] = ~ok[index]
    return out


def render_run(run: Path, packs: Path, out: Path, arms: list[str] | None, opus_policies: list[str],
               deadline_ms: float, opus: bool = True) -> list[dict]:
    import soundfile as sf

    from . import features as feature_module

    meta = json.loads((run / "meta.json").read_text())
    written = []
    for arm in meta["arms"]:
        name = arm["name"]
        if arms and name not in arms:
            continue
        trace_path = run / "traces" / f"{name}.npz"
        if not trace_path.exists():
            continue
        trace = dict(np.load(trace_path))
        pack = evt.Pack(packs / f"{arm['pack']}.vbp", payloads=True)
        family = pack.header["family"]
        session = json.loads((packs / f"{pack.header['session']}.session.json").read_text())
        names = {clip["index"]: clip["name"] for clip in session["clips"]}
        seconds = {clip["index"]: clip["seconds"] for clip in session["clips"]}
        if family == "opus" and opus:
            payloads = pack.track_payloads(0)
            features = feature_module.load(packs / f"{arm['pack'].rsplit('__', 1)[0]}__plain.vbp")
            if "webrtc" not in name:
                zero = np.zeros(len(features.clip), dtype=bool)
                features = jitter.Features(features.clip, zero, zero, np.zeros(len(zero), dtype=np.int16))
            arrived = ~np.isnan(trace["latency_0"])
            for policy in opus_policies:
                status = trace[f"status_{policy}"]
                folder = out / f"{name}.{policy}"
                folder.mkdir(parents=True, exist_ok=True)
                for clip, index in clip_slices(trace["clip_0"]).items():
                    part = jitter.Features(features.clip[index], features.lbrr[index], features.red[index],
                                           features.dred_frames[index])
                    pcm = render_opus_clip([payloads[i] for i in index], status[index], arrived[index], part,
                                           pack.header["variant"] == "opus_red1", int(round(seconds[clip] * 24000)),
                                           int(round(pack.frame_us / 1000)))
                    sf.write(str(folder / f"{names[clip]}.flac"), np.clip(pcm, -1, 1), 24000, subtype="PCM_16")
                written.append({"arm": name, "kind": "opus_pcm", "policy": policy, "path": folder.name})
        elif family in ("mimi", "haru"):
            for label, limit in (("any", None), (f"d{int(deadline_ms)}", deadline_ms)):
                data = render_tokens(pack, trace, limit) if family == "mimi" else render_haru(pack, trace, limit)
                data = {names[int(key.split(".")[0])] + key[len(key.split(".")[0]):]: value for key, value in data.items()}
                out.mkdir(parents=True, exist_ok=True)
                file = out / f"{name}.{label}.npz"
                np.savez_compressed(file, **data)
                written.append({"arm": name, "kind": family, "policy": label, "path": file.name})
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--packs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="*")
    parser.add_argument("--opus-policies", nargs="*", default=["strict60", "adaptive"])
    parser.add_argument("--deadline-ms", type=float, default=240.0)
    parser.add_argument("--no-opus", action="store_true")
    args = parser.parse_args()
    written = render_run(args.run, args.packs, args.out, args.arms, args.opus_policies, args.deadline_ms, not args.no_opus)
    (args.out / "rendered.json").write_text(json.dumps(written, indent=1))
    print(f"[render] {args.run.name}: {len(written)} outputs -> {args.out}")


if __name__ == "__main__":
    main()

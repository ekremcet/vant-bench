"""A small synthetic trace archive in the real format, for the smoke test and for examples.

The archive has no measurement value. It has the layout and the arrays of a real archive:
three runs (a clean cell and a burst cell with four uplink arms each, and one downlink run
with no trace), an Opus arm with jitter-buffer policies, a split Mimi arm with two tracks,
and a Haru arm with a copy of the previous frame. All arms of a run see the same outages,
as in the live harness.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .schema import FrameTrace, write_manifest, write_run

OK, PLC, HELD = 0, 4, 5
CLIPS = 4
CLIP_SECONDS = 5.0
RTT_MS = 66.0


def outages(rng: np.random.Generator, seconds: float, loss: float, burst_ms: float) -> list[tuple[float, float]]:
    """Outages (start, end) in ms: a two-state schedule in time, like ``harness/run/outage.py``."""
    out, t = [], 0.0
    while loss > 0 and t < seconds * 1000:
        t += rng.exponential(burst_ms * (1 - loss) / loss)
        length = rng.exponential(burst_ms)
        out.append((t, t + length))
        t += length
    return out


def latencies(frame_ms: float, seconds: float, bad: list[tuple[float, float]], rng: np.random.Generator,
              retransmit: bool) -> tuple[np.ndarray, np.ndarray]:
    """Latency (ms, NaN = lost) and clip index of each frame of a track with one frame each ``frame_ms``."""
    send = np.arange(0.0, seconds * 1000, frame_ms)
    latency = (RTT_MS / 2 + rng.gamma(2.0, 0.4, len(send))).astype(np.float32)
    for start, end in bad:
        hit = (send >= start) & (send < end)
        # A stream delivers the frame after the outage; a datagram or an RTP packet is lost.
        latency[hit] = (end - send[hit] + RTT_MS) if retransmit else np.nan
    clip = np.minimum(send // (CLIP_SECONDS * 1000), CLIPS - 1).astype(np.int16)
    return latency, clip


def opus_trace(latency: np.ndarray, clip: np.ndarray) -> FrameTrace:
    """An Opus trace with two policies: a fixed 60 ms buffer and an adaptive buffer (hold up to 1 s)."""
    base = float(np.nanmin(latency))
    late = np.nan_to_num(latency, nan=np.inf) - base
    strict = np.where(late <= 60, OK, PLC).astype(np.int8)
    adaptive = np.where(late <= 40, OK, np.where(late <= 1000, HELD, PLC)).astype(np.int8)
    delay = np.where(adaptive == HELD, late, 40.0).astype(np.float32)
    return FrameTrace(base, {0: latency}, {0: clip}, {"strict60": strict, "adaptive": adaptive}, delay)


def make_archive(root: str | Path, seed: int = 0) -> Path:
    """Write the synthetic archive below ``root`` and return ``root``."""
    root = Path(root)
    seconds = CLIPS * CLIP_SECONDS
    for profile, loss, burst_ms in (("clean", 0.0, 0.0), ("burst_10_240ms", 0.10, 240.0)):
        rng = np.random.default_rng([seed, int(loss * 100)])
        bad = outages(rng, seconds, loss, burst_ms)
        webrtc = opus_trace(*latencies(20.0, seconds, bad, rng, retransmit=False))
        moq_opus = opus_trace(*latencies(20.0, seconds, bad, rng, retransmit=True))
        low, clip = latencies(80.0, seconds, bad, rng, retransmit=True)  # codebooks 0 to 3: a stream
        high, _ = latencies(80.0, seconds, bad, rng, retransmit=False)  # codebooks 4 to 31: datagrams
        mimi = FrameTrace(float(np.nanmin(low)), {0: low, 1: high}, {0: clip, 1: clip})
        own, clip = latencies(1000 / 7.5, seconds, bad, rng, retransmit=False)
        following = np.append(own[1:], np.nan)
        following[np.append(clip[1:] != clip[:-1], True)] = np.nan  # the copy is in the next packet of the same clip
        haru = FrameTrace(float(np.nanmin(own)), {0: own}, {0: clip}, latency_effective=np.fmin(own, following))
        write_run(root, "uplink_loss", f"uplink-rtt66-{profile}-s{seed}", rtt_ms=RTT_MS, profile=profile, seed=seed,
                  seconds=seconds, traces={"casc.webrtc_opus_plc": webrtc, "casc.moq_opus_utt_1500@moqx": moq_opus,
                                           "casc.moq_mimi32_split_1500@moqx": mimi, "casc.moq_haru_dup1@moqx": haru},
                  extra_meta={"sessions": ["casc"], "synthetic": True})
    write_run(root, "downlink", f"tts-rtt66-clean-s{seed}", mode="tts", rtt_ms=RTT_MS, profile="clean", seed=seed,
              seconds=seconds, traces={"tts.webrtc_tts_paced_plc": None, "tts.moq_tts_burst_opus@moqx": None},
              extra_meta={"sessions": ["tts"], "synthetic": True})
    write_manifest(root)
    return root

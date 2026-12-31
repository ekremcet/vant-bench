"""Receiver jitter-buffer policies for the Opus arms, run on the record of packet arrivals.

The WebRTC receiver of ``voicebench`` records the arrival time of each RTP packet. The
sender has no retransmission and no rate adaptation, thus the playout policy has no
effect on the packets. Each policy below is a deterministic function of the arrival
record, and all policies see the same packets.

Terms
    capture time c(i)   scheduled send time of frame ``i`` (20 ms grid)
    base                smallest network delay of the last 10 s (a receiver tracks it; see ``rolling_base``)
    playout time P(i)   time at which the receiver must give frame ``i`` to the decoder
    repair              frame ``i`` rebuilt from a later packet ``k`` of the same clip:
                        LBRR (``k = i + 1``, and packet ``k`` has LBRR data), RED (``k = i + 1``),
                        DRED (the DRED data of packet ``k`` reaches back to frame ``i``)

Policies
    jb_strict (target D)
        P(i) = c(i) + base + D, with D fixed (40 ms or 60 ms: the range of a conferencing
        jitter buffer). A frame is decoded if its packet is there at P(i), repaired if a
        repair packet is there at P(i), and concealed (PLC) if not. A late packet is
        dropped. The playout delay never grows.
    jb_dred_adaptive (target D0, largest wait W, catch-up rate a)
        P(i) = c(i) + base + D0 + E(i). When frame ``i`` is not there at P(i), the buffer
        holds the playout until the frame or a repair packet arrives, if that is not later
        than W after P(i). The hold time is added to the extra delay E. E then decreases by
        ``a`` seconds for each second of audio (time compression of the playout). A frame
        that nothing brings inside W is concealed and adds no delay.
    ideal
        The Stage 0 assumption: a repair from any later packet counts, with no limit of
        the wait. It gives the wait that each repair needs.

Status of a frame: 0 decoded, 1 LBRR, 2 RED, 3 DRED, 4 concealed, 5 decoded after a hold
(late packet inside W).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

OK, LBRR, RED, DRED, PLC, LATE_OK = range(6)
STATUS_NAMES = ("ok", "lbrr", "red", "dred", "plc", "held")
FRAME_MS = 20.0
SAMPLES_PER_FRAME = 480  # 24 kHz


@dataclass
class Features:
    """Redundancy of each packet of an Opus pack."""

    clip: np.ndarray  # clip of each frame
    lbrr: np.ndarray  # packet i has LBRR data for frame i - 1
    red: np.ndarray  # packet i carries frame i - 1 (RFC 2198)
    dred_frames: np.ndarray  # frames before packet i that its DRED data covers


def repair_times(arrival_ms: np.ndarray, features: Features) -> tuple[np.ndarray, np.ndarray]:
    """Earliest time at which a later packet can repair each frame, and the kind of that repair.

    ``arrival_ms``: arrival of each packet, NaN = lost. Returns (time, kind); time is inf if
    no packet can repair the frame. With equal times, LBRR and RED come before DRED.
    """
    n = len(arrival_ms)
    arrival = np.where(np.isnan(arrival_ms), np.inf, arrival_ms)
    best = np.full(n, np.inf)
    kind = np.full(n, PLC, dtype=np.int8)
    if n < 2:
        return best, kind
    same = features.clip[1:] == features.clip[:-1]
    for flag, code in ((features.red, RED), (features.lbrr, LBRR)):
        t = np.where(flag[1:] & same, arrival[1:], np.inf)
        better = t < best[:-1]
        best[:-1][better] = t[better]
        kind[:-1][better] = code
    for distance in range(1, min(int(features.dred_frames.max()), n - 1) + 1):
        covers = (features.dred_frames[distance:] >= distance) & (features.clip[distance:] == features.clip[:-distance])
        t = np.where(covers, arrival[distance:], np.inf)
        better = t < best[:-distance]
        best[:-distance][better] = t[better]
        kind[:-distance][better] = DRED
    return best, kind


def rolling_base(capture_ms: np.ndarray, arrival_ms: np.ndarray, window_ms: float = 10_000.0) -> np.ndarray:
    """Base delay that a receiver knows at each frame: the smallest delay of the packets of the last ``window_ms``.

    A receiver sees only delay differences. With a queue that stays full (a congested link), the base delay
    moves with the queue, and the playout delay of a policy is counted from it. On a path with no queue this is
    the smallest delay of the run. A frame before the first arrival gets the first known value.
    """
    n = len(capture_ms)
    delay = arrival_ms - capture_ms
    out = np.full(n, np.nan)
    from collections import deque

    window: deque[tuple[float, float]] = deque()  # (capture time, delay), delays increasing
    for i in range(n):
        d = delay[i]
        if not np.isnan(d):
            while window and window[-1][1] >= d:
                window.pop()
            window.append((capture_ms[i], d))
        while window and window[0][0] < capture_ms[i] - window_ms:
            window.popleft()
        if window:
            out[i] = window[0][1]
    known = np.flatnonzero(~np.isnan(out))
    if not len(known):
        return np.zeros(n)
    out[: known[0]] = out[known[0]]
    for i in np.flatnonzero(np.isnan(out)):
        out[i] = out[i - 1]
    return out


def strict(capture_ms: np.ndarray, arrival_ms: np.ndarray, features: Features, base_ms, target_ms: float) -> dict:
    playout = capture_ms + base_ms + target_ms
    repair_at, repair_kind = repair_times(arrival_ms, features)
    on_time = arrival_ms <= playout  # NaN compares false
    status = np.where(on_time, OK, np.where(repair_at <= playout, repair_kind, PLC)).astype(np.int8)
    late = (~np.isnan(arrival_ms)) & ~on_time
    return {"status": status, "delay_ms": np.full(len(status), target_ms), "late_dropped": int(late.sum())}


def adaptive(capture_ms: np.ndarray, arrival_ms: np.ndarray, features: Features, base_ms,
             target_ms: float = 40.0, max_wait_ms: float = 1000.0, catch_up: float = 0.15) -> dict:
    repair_at, repair_kind = repair_times(arrival_ms, features)
    n = len(capture_ms)
    base_ms = np.broadcast_to(np.asarray(base_ms, dtype=float), (n,))
    status = np.zeros(n, dtype=np.int8)
    delay = np.zeros(n)
    extra = 0.0
    previous = None
    for i in range(n):
        if previous is not None:
            extra = max(0.0, extra - catch_up * max(0.0, capture_ms[i] - previous))
        previous = capture_ms[i]
        playout = capture_ms[i] + base_ms[i] + target_ms + extra
        own = arrival_ms[i]
        if own <= playout:
            status[i] = OK
        else:
            ready = min(own if not np.isnan(own) else np.inf, repair_at[i])
            own_first = not np.isnan(own) and own <= repair_at[i]
            if ready <= playout:
                status[i] = repair_kind[i]
            elif ready - playout <= max_wait_ms:
                extra += ready - playout
                status[i] = LATE_OK if own_first else repair_kind[i]
            else:
                status[i] = PLC
        delay[i] = target_ms + extra
    return {"status": status, "delay_ms": delay, "late_dropped": 0}


def ideal(capture_ms: np.ndarray, arrival_ms: np.ndarray, features: Features, base_ms) -> dict:
    """Repairs with no limit of the wait, and the wait of each repair after the on-time arrival."""
    repair_at, repair_kind = repair_times(arrival_ms, features)
    lost = np.isnan(arrival_ms)
    status = np.where(~lost, OK, np.where(np.isfinite(repair_at), repair_kind, PLC)).astype(np.int8)
    wait = np.where(lost & np.isfinite(repair_at), repair_at - (capture_ms + base_ms), np.nan)
    return {"status": status, "repair_wait_ms": wait}


def counts(status: np.ndarray) -> dict:
    return {name: int((status == value).sum()) for value, name in enumerate(STATUS_NAMES)}

"""Deterministic packet-loss and quantization simulator.

Every codec is packetized at its native frame rate (one frame = one packet):

    Opus    20 ms      50 Hz
    Mimi    80 ms      12.5 Hz
    Haru    133.3 ms   7.5 Hz

Loss regimes
    clean                         no loss
    rand_1 ... rand_20            independent loss for each packet
    burst_5_100ms, burst_10_240ms 2-state Gilbert-Elliott channel

The Gilbert-Elliott channel is simulated in time (1 ms ticks), not in packets:
the channel is Good or Bad, the mean Bad sojourn is the burst length and the
stationary Bad probability is the average loss. A packet is lost when the
channel is Bad at its send instant. All codecs therefore see the same outages
(same seed) and the same average loss, whatever their packet rate.

All randomness comes from SHA-256 of ``(seed, regime, clip, ...)``; results do
not depend on call order or on the process.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

OPUS_MS = 20.0
MIMI_MS = 80.0
HARU_MS = 3200 / 24000 * 1000  # 133.33 ms

MIMI_BITS_PER_CODEBOOK = 11  # 2048 entries
MIMI_FRAME_RATE = 12.5
HARU_FRAME_RATE = 7.5
HARU_DIM = 64


@dataclass(frozen=True)
class Regime:
    name: str
    kind: str  # "none", "bernoulli", "gilbert"
    loss: float = 0.0
    burst_ms: float = 0.0


REGIMES: dict[str, Regime] = {
    r.name: r
    for r in (
        Regime("clean", "none"),
        Regime("rand_1", "bernoulli", 0.01),
        Regime("rand_3", "bernoulli", 0.03),
        Regime("rand_5", "bernoulli", 0.05),
        Regime("rand_10", "bernoulli", 0.10),
        Regime("rand_20", "bernoulli", 0.20),
        Regime("burst_5_100ms", "gilbert", 0.05, 100.0),
        Regime("burst_10_240ms", "gilbert", 0.10, 240.0),
    )
}
LOSSY = [name for name in REGIMES if name != "clean"]


def rng_for(*key) -> np.random.Generator:
    digest = hashlib.sha256("|".join(str(k) for k in key).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "little"))


def gilbert_states(regime: Regime, duration_ms: int, rng: np.random.Generator) -> np.ndarray:
    """Channel state for each 1 ms tick (True = Bad)."""
    r = 1.0 / regime.burst_ms  # Bad -> Good for each tick
    q = regime.loss * r / (1.0 - regime.loss)  # Good -> Bad for each tick
    states = np.zeros(duration_ms, dtype=bool)
    bad = rng.random() < regime.loss
    t = 0
    while t < duration_ms:
        length = int(rng.geometric(r if bad else q))
        if bad:
            states[t : t + length] = True
        t += length
        bad = not bad
    return states


def loss_mask(
    regime: str | Regime,
    num_packets: int,
    packet_ms: float,
    clip: str,
    seed: int = 0,
    start_packet: int = 0,
) -> np.ndarray:
    """Loss flag for each packet (True = lost). Packets before ``start_packet`` always arrive."""
    reg = REGIMES[regime] if isinstance(regime, str) else regime
    mask = np.zeros(num_packets, dtype=bool)
    if reg.kind == "none" or num_packets == 0:
        return mask
    if reg.kind == "bernoulli":
        rng = rng_for("bernoulli", seed, reg.name, clip, f"{packet_ms:.3f}")
        mask = rng.random(num_packets) < reg.loss
    elif reg.kind == "gilbert":
        duration = int(np.ceil(num_packets * packet_ms)) + 1
        states = gilbert_states(reg, duration, rng_for("gilbert", seed, reg.name, clip))
        instants = np.floor(np.arange(num_packets) * packet_ms).astype(np.int64)
        mask = states[instants]
    else:
        raise ValueError(reg.kind)
    mask = mask.copy()
    mask[:start_packet] = False
    return mask


def mask_stats(mask: np.ndarray, packet_ms: float) -> dict:
    """Loss rate and mean burst length of one mask."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return {"loss": 0.0, "bursts": 0, "mean_burst_ms": 0.0}
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return {"loss": float(mask.mean()), "bursts": int(len(lengths)), "mean_burst_ms": float(lengths.mean() * packet_ms)}


# ----------------------------------------------------------------------- Mimi

ERASED = -1  # token value of a lost codebook entry


@dataclass(frozen=True)
class MimiArm:
    name: str
    codebooks: int  # codebooks on the wire
    protected: int  # leading codebooks on a protected track (never lost)
    fill: str  # "repeat" or "zero"

    @property
    def kbps(self) -> float:
        return self.codebooks * MIMI_BITS_PER_CODEBOOK * MIMI_FRAME_RATE / 1000

    @property
    def protected_kbps(self) -> float:
        return self.protected * MIMI_BITS_PER_CODEBOOK * MIMI_FRAME_RATE / 1000


def _mimi_arms() -> dict[str, MimiArm]:
    arms = []
    for n, splits in ((32, (1, 4, 8)), (8, (1, 4))):
        for fill in ("repeat", "zero"):
            arms.append(MimiArm(f"mimi_{n}_uniform_{fill}", n, 0, fill))
            for k in splits:
                label = "cb0" if k == 1 else f"cb0_{k - 1}"
                arms.append(MimiArm(f"mimi_{n}_split_{label}_{fill}", n, k, fill))
    return {a.name: a for a in arms}


MIMI_ARMS = _mimi_arms()


def apply_mimi_loss(codes: np.ndarray, lost: np.ndarray, arm: MimiArm) -> np.ndarray:
    """Apply frame loss to ``codes [T, n_q]`` (int).

    Codebooks ``< arm.protected`` always arrive. On a lost frame the other
    codebooks are concealed: ``repeat`` holds the last value of each codebook,
    ``zero`` marks them :data:`ERASED` (the decoder adds nothing for them and a
    token language model gets a zero embedding).
    """
    codes = np.asarray(codes)[:, : arm.codebooks].astype(np.int32).copy()
    lost = np.asarray(lost, dtype=bool)
    assert len(lost) == len(codes)
    k = arm.protected
    for t in np.flatnonzero(lost):
        if arm.fill == "repeat" and t > 0:
            codes[t, k:] = codes[t - 1, k:]
        else:
            codes[t, k:] = ERASED
    return codes


# ----------------------------------------------------------------------- Haru

HARU_QUANT = ("fp16", "int8", "int4")
HARU_CONCEAL = ("zero", "repeat", "lerp")
SCALE_BITS = 16  # per-frame scale of the integer formats, sent as float16


def haru_bits_per_frame(quant: str) -> int:
    if quant == "fp16":
        return HARU_DIM * 16
    bits = {"int8": 8, "int4": 4}[quant]
    return HARU_DIM * bits + SCALE_BITS


def haru_kbps(quant: str) -> float:
    return haru_bits_per_frame(quant) * HARU_FRAME_RATE / 1000


def quantize_latents(latents: np.ndarray, quant: str) -> np.ndarray:
    """Wire round trip of ``latents [T, 64]`` (float32): quantize, then dequantize.

    ``int8`` / ``int4`` are symmetric uniform quantizers with one scale for each
    frame (the largest magnitude of the frame, sent as float16).
    """
    x = np.asarray(latents, dtype=np.float32)
    if quant == "fp32":
        return x.copy()
    if quant == "fp16":
        return x.astype(np.float16).astype(np.float32)
    bits = {"int8": 8, "int4": 4}[quant]
    levels = 2 ** (bits - 1) - 1
    scale = np.abs(x).max(axis=-1, keepdims=True).astype(np.float16).astype(np.float32)
    scale = np.maximum(scale, 1e-8)
    q = np.clip(np.rint(x / scale * levels), -levels, levels)
    return (q * scale / levels).astype(np.float32)


def conceal_latents(latents: np.ndarray, lost: np.ndarray, method: str) -> np.ndarray:
    """Conceal lost frames of ``latents [T, 64]``.

    ``zero``    zero vector
    ``repeat``  hold the last output frame
    ``lerp``    one frame of look-ahead: when the next frame arrived, the mean of
                the last output frame and the next frame; otherwise hold. The
                receiver must delay the stream by one frame (133 ms) for this.
    """
    x = np.asarray(latents, dtype=np.float32).copy()
    lost = np.asarray(lost, dtype=bool)
    assert len(lost) == len(x)
    n = len(x)
    for t in np.flatnonzero(lost):
        prev = x[t - 1] if t > 0 else np.zeros_like(x[0])
        if method == "zero":
            x[t] = 0.0
        elif method == "repeat":
            x[t] = prev
        elif method == "lerp":
            x[t] = 0.5 * (prev + x[t + 1]) if t + 1 < n and not lost[t + 1] else prev
        else:
            raise ValueError(method)
    return x

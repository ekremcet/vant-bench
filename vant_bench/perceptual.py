"""Objective perceptual speech quality metrics (STOI, ESTOI, SI-SDR, wideband LSD).

Runs on any CPU host without importing neural models or MLX so
``vant-bench eval-codec`` and ``vant-bench score-perceptual`` stay lightweight.
"""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np

DEFAULT_SAMPLE_RATE = 24_000
EVAL_RATE = 16_000


def load_waveform(path: str | Path, target_sr: int = DEFAULT_SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Load mono float32 audio from WAV/FLAC using soundfile when available, else stdlib wave."""
    p = Path(path)
    try:
        import soundfile as sf

        audio, sr = sf.read(str(p), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
    except ImportError:
        if p.suffix.lower() != ".wav":
            raise ImportError(
                f"reading {p.suffix} requires soundfile; install with `pip install -e \".[perceptual]\"`"
            ) from None
        with wave.open(str(p), "rb") as wf:
            sr = wf.getframerate()
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if width != 2:
            raise ValueError(f"stdlib WAV fallback supports 16-bit PCM only (got {width * 8}-bit); install soundfile")
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            audio = audio.reshape(-1, channels).mean(axis=1)

    if sr != target_sr:
        audio = resample_audio(audio, sr, target_sr)
        sr = target_sr
    return np.ascontiguousarray(audio, dtype=np.float32), sr


def resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample 1D float32 audio using polyphase filtering (scipy) or linear interpolation fallback."""
    if src_sr == dst_sr or len(audio) == 0:
        return np.asarray(audio, dtype=np.float32)
    try:
        from scipy.signal import resample_poly

        g = math.gcd(src_sr, dst_sr)
        return resample_poly(audio.astype(np.float32), dst_sr // g, src_sr // g).astype(np.float32)
    except ImportError:
        n_out = max(1, int(round(len(audio) * dst_sr / src_sr)))
        x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        return np.interp(x_new, x_old, audio).astype(np.float32)


def synthesize_speech_like(duration_s: float = 4.0, sample_rate: int = DEFAULT_SAMPLE_RATE, seed: int = 0) -> np.ndarray:
    """Deterministic voiced-formant speech-band test signal (no external dataset required)."""
    n = int(round(duration_s * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    # Modulated pitch trajectory (115-165 Hz) with speech-like harmonic formants + syllabic envelope
    f0 = 135.0 + 22.0 * np.sin(2.0 * np.pi * 0.75 * t) + 10.0 * np.cos(2.0 * np.pi * 1.9 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate
    sig = np.zeros(n, dtype=np.float64)
    for k, amp in ((1, 0.45), (2, 0.35), (3, 0.28), (4, 0.22), (5, 0.16), (6, 0.11), (8, 0.08), (11, 0.05)):
        sig += amp * np.sin(k * phase + 0.3 * k)
    # Syllabic amplitude envelope (~4 Hz syllables with short pauses)
    syllables = 0.55 + 0.45 * np.sin(2.0 * np.pi * 3.8 * t + 0.4)
    gate = (np.sin(2.0 * np.pi * 0.6 * t) > -0.75).astype(np.float64)
    rng = np.random.default_rng(seed)
    aspiration = rng.normal(0.0, 0.015, size=n)
    out = (sig * syllables * gate) + aspiration * gate
    peak = float(np.max(np.abs(out))) or 1.0
    return (0.45 * out / peak).astype(np.float32)


def align_signals(
    ref: np.ndarray,
    deg: np.ndarray,
    sr: int = EVAL_RATE,
    max_shift_ms: float = 50.0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Align degraded waveform to reference within +/- max_shift_ms via FFT cross-correlation."""
    from scipy import signal

    n = min(len(ref), len(deg))
    r = ref[:n].astype(np.float64)
    d = deg[:n].astype(np.float64)
    max_lag = int(sr * max_shift_ms / 1000.0)
    mid = min(n, sr * 4)
    r_seg = r[:mid] - np.mean(r[:mid])
    d_seg = d[:mid] - np.mean(d[:mid])
    corr = signal.correlate(d_seg, r_seg, mode="full")
    lags = signal.correlation_lags(len(d_seg), len(r_seg), mode="full")
    win = np.abs(lags) <= max_lag
    best_lag = int(lags[win][int(np.argmax(corr[win]))])
    if best_lag > 0:
        r_al, d_al = r[: n - best_lag], d[best_lag:n]
    elif best_lag < 0:
        shift = -best_lag
        r_al, d_al = r[shift:n], d[: n - shift]
    else:
        r_al, d_al = r, d
    return r_al, d_al, best_lag


def compute_perceptual_metrics(
    ref: np.ndarray,
    deg: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    require_pystoi: bool = False,
) -> dict[str, float | int | None]:
    """Compute STOI, ESTOI, SI-SDR (dB), and wideband LSD (dB) on 16 kHz lag-aligned audio."""
    from scipy import signal

    ref_16 = resample_audio(np.asarray(ref, dtype=np.float32), sample_rate, EVAL_RATE)
    deg_16 = resample_audio(np.asarray(deg, dtype=np.float32), sample_rate, EVAL_RATE)
    r, d, lag = align_signals(ref_16, deg_16, EVAL_RATE)

    if np.std(d) < 1e-7 or np.std(r) < 1e-7:
        return {"stoi": 0.0, "estoi": 0.0, "si_sdr_db": -30.0, "lsd_db": 30.0, "align_lag_samples": int(lag)}

    s_val: float | None = None
    es_val: float | None = None
    try:
        from pystoi import stoi

        s_val = round(float(stoi(r, d, EVAL_RATE, extended=False)), 5)
        es_val = round(float(stoi(r, d, EVAL_RATE, extended=True)), 5)
    except ImportError:
        if require_pystoi:
            raise ImportError(
                "pystoi is required for STOI/ESTOI; install with `pip install -e \".[perceptual]\"`"
            ) from None

    # Scale-Invariant SDR (dB)
    r0 = r - np.mean(r)
    d0 = d - np.mean(d)
    alpha = float(np.dot(d0, r0) / (np.dot(r0, r0) + 1e-12))
    s_target = alpha * r0
    e_noise = d0 - s_target
    si_sdr = float(10.0 * np.log10((np.dot(s_target, s_target) + 1e-12) / (np.dot(e_noise, e_noise) + 1e-12)))

    # Wideband Log-Spectral Distance (LSD, dB) over 0..8 kHz (32 ms Hann window, 16 ms hop)
    _, _, Zr = signal.stft(r, fs=EVAL_RATE, nperseg=512, noverlap=256)
    _, _, Zd = signal.stft(d, fs=EVAL_RATE, nperseg=512, noverlap=256)
    Pr = np.maximum(np.abs(Zr) ** 2, 1e-10)
    Pd = np.maximum(np.abs(Zd) ** 2, 1e-10)
    frame_e = Pr.sum(axis=0)
    active = frame_e >= np.percentile(frame_e, 15)
    diff_log = 10.0 * (np.log10(Pr[:, active]) - np.log10(Pd[:, active]))
    lsd = float(np.mean(np.sqrt(np.mean(diff_log ** 2, axis=0))))

    return {
        "stoi": s_val,
        "estoi": es_val,
        "si_sdr_db": round(si_sdr, 4),
        "lsd_db": round(lsd, 4),
        "align_lag_samples": int(lag),
    }


__all__ = [
    "DEFAULT_SAMPLE_RATE",
    "EVAL_RATE",
    "align_signals",
    "compute_perceptual_metrics",
    "load_waveform",
    "resample_audio",
    "synthesize_speech_like",
]

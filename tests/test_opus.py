"""Tests of the native libopus 1.6.1 wrapper (DRED + Deep PLC) on synthetic speech-band waveforms."""

from __future__ import annotations

import numpy as np
import pytest

from vant_bench import opus_codec as oc
from vant_bench.perceptual import synthesize_speech_like

SAMPLE_RATE = oc.SAMPLE_RATE
FRAME = SAMPLE_RATE * oc.FRAME_MS // 1000

pytestmark = pytest.mark.skipif(not oc.OPUS_LIB.exists(), reason="libopus is not built (sh scripts/build_opus.sh)")


def _speech(duration_s: float = 12.0, seed: int = 0) -> np.ndarray:
    return synthesize_speech_like(duration_s=duration_s, sample_rate=SAMPLE_RATE, seed=seed)


def _voiced_bursts(audio: np.ndarray, packets: int, count: int) -> list[int]:
    frames = len(audio) // FRAME
    energy = np.mean(audio[: frames * FRAME].reshape(frames, FRAME) ** 2, axis=1)
    active = energy > 0.1 * np.percentile(energy, 90)
    starts, cursor = [], 25
    while cursor + packets + 5 < frames and len(starts) < count:
        if active[cursor : cursor + packets].mean() > 0.8:
            starts.append(cursor)
            cursor += packets + 25
        else:
            cursor += 1
    return starts


def test_version_is_1_6():
    assert "1.6" in oc.version()


def test_round_trip_is_aligned():
    """The decoded signal has the exact length of the input with bounded alignment offset."""
    from scipy.signal import chirp, correlate

    t = np.arange(SAMPLE_RATE * 2) / SAMPLE_RATE
    sweep = (0.3 * chirp(t, f0=200, f1=2000, t1=2.0)).astype(np.float32)
    for mode in oc.MODES + oc.EXTRA_MODES:
        encoded = oc.encode(sweep, mode)
        decoded, counts = oc.decode(encoded)
        assert len(decoded) == len(sweep)
        assert counts["missing"] == 0
        body = slice(SAMPLE_RATE // 2, SAMPLE_RATE * 3 // 2)
        lags = np.arange(-240, 241)
        scores = correlate(decoded[body.start - 240 : body.stop + 240], sweep[body], mode="valid")
        assert abs(int(lags[np.argmax(scores)])) <= 12, (mode, int(lags[np.argmax(scores)]))


def test_wire_rates():
    speech = _speech()
    stats = {mode: oc.wire_stats(oc.encode(speech, mode)) for mode in oc.MODES}
    assert 12 < stats["opus_plc"]["payload_kbps"] < 28
    assert stats["opus_plc"]["extension_kbps"] == 0
    assert stats["opus_lbrr"]["lbrr_packet_fraction"] > 0.2
    expected = 2 * stats["opus_plc"]["payload_kbps"] + 5 * 8 * 50 / 1000
    assert abs(stats["opus_red1"]["payload_kbps"] - expected) < 0.3
    assert stats["opus_dred"]["extension_kbps"] > 2.0


def test_red1_repairs_single_losses():
    speech = _speech(duration_s=6.0)
    encoded = oc.encode(speech, "opus_red1")
    lost = np.zeros(len(encoded.packets), dtype=bool)
    lost[10::7] = True
    repaired, counts = oc.decode(encoded, lost)
    clean, _ = oc.decode(encoded)
    assert counts["missing"] == 0 and counts["plc"] == 0
    np.testing.assert_allclose(repaired, clean, atol=1e-6)


def test_deep_plc_is_active():
    speech = _speech(duration_s=6.0)
    encoded = oc.encode(speech, "opus_plc")
    start = _voiced_bursts(speech, 5, 1)[0]
    lost = np.zeros(len(encoded.packets), dtype=bool)
    lost[start : start + 5] = True
    deep, _ = oc.decode(encoded, lost, deep_plc=True)
    classic, _ = oc.decode(encoded, lost, deep_plc=False)
    gap = slice(start * FRAME, (start + 5) * FRAME)
    assert np.max(np.abs(deep[gap] - classic[gap])) > 1e-3


def test_dred_repairs_200ms_burst():
    """A burst of 10 packets (200 ms) is repaired via DRED/LBRR while PLC must conceal every frame."""
    speech = _speech(duration_s=12.0)
    burst = 10
    starts = _voiced_bursts(speech, burst, 4)
    assert len(starts) >= 2
    lost_frames = burst * len(starts)

    for mode in ("opus_plc", "opus_dred"):
        encoded = oc.encode(speech, mode)
        lost = np.zeros(len(encoded.packets), dtype=bool)
        for start in starts:
            lost[start : start + burst] = True
        _, counts = oc.decode(encoded, lost)
        if mode == "opus_dred":
            assert counts["lbrr"] + counts["dred"] >= 0.90 * lost_frames, counts
        else:
            assert counts["plc"] == lost_frames, counts

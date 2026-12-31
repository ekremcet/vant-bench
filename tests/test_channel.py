"""Tests of the loss and quantization simulator (no model, no data)."""

from __future__ import annotations

import numpy as np
import pytest

from vant_bench import channel, text


def test_clean_has_no_loss():
    assert not channel.loss_mask("clean", 500, 20.0, "clip").any()


def test_masks_are_reproducible_and_depend_on_the_key():
    a = channel.loss_mask("rand_10", 2000, 20.0, "clip-a", seed=0)
    b = channel.loss_mask("rand_10", 2000, 20.0, "clip-a", seed=0)
    c = channel.loss_mask("rand_10", 2000, 20.0, "clip-b", seed=0)
    d = channel.loss_mask("rand_10", 2000, 20.0, "clip-a", seed=1)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c) and not np.array_equal(a, d)


@pytest.mark.parametrize("name,rate", [("rand_1", 0.01), ("rand_3", 0.03), ("rand_5", 0.05), ("rand_10", 0.10), ("rand_20", 0.20)])
def test_random_loss_rate(name, rate):
    mask = channel.loss_mask(name, 200_000, 20.0, "clip")
    assert abs(mask.mean() - rate) < 0.1 * rate + 0.001


@pytest.mark.parametrize("name,rate,burst", [("burst_5_100ms", 0.05, 100.0), ("burst_10_240ms", 0.10, 240.0)])
@pytest.mark.parametrize("packet_ms", [channel.OPUS_MS, channel.MIMI_MS, channel.HARU_MS])
def test_gilbert_elliott_loss_rate_is_the_same_at_every_packet_rate(name, rate, burst, packet_ms):
    packets = int(4_000_000 / packet_ms)
    mask = channel.loss_mask(name, packets, packet_ms, "clip")
    assert abs(mask.mean() - rate) < 0.15 * rate


@pytest.mark.parametrize("name,burst", [("burst_5_100ms", 100.0), ("burst_10_240ms", 240.0)])
def test_gilbert_elliott_burst_length_at_20ms(name, burst):
    mask = channel.loss_mask(name, 400_000, channel.OPUS_MS, "clip")
    stats = channel.mask_stats(mask, channel.OPUS_MS)
    # A Bad sojourn of mean ``burst`` ms covers burst / 20 packet instants on average.
    # Sojourns that contain no instant are not seen, so the observed mean is a little longer.
    assert burst * 0.95 < stats["mean_burst_ms"] < burst * 1.25


def test_all_codecs_see_the_same_outages():
    opus = channel.loss_mask("burst_10_240ms", 5000, channel.OPUS_MS, "clip")
    mimi = channel.loss_mask("burst_10_240ms", 1250, channel.MIMI_MS, "clip")
    assert np.array_equal(mimi, opus[::4])


def test_start_packet_protects_the_prefix():
    mask = channel.loss_mask("rand_20", 1000, 20.0, "clip", start_packet=400)
    assert not mask[:400].any() and mask[400:].any()


def test_mimi_arms():
    names = set(channel.MIMI_ARMS)
    for expected in (
        "mimi_32_uniform_repeat", "mimi_32_uniform_zero", "mimi_32_split_cb0_repeat", "mimi_32_split_cb0_3_zero",
        "mimi_32_split_cb0_7_repeat", "mimi_8_uniform_zero", "mimi_8_split_cb0_repeat", "mimi_8_split_cb0_3_zero",
    ):
        assert expected in names
    assert channel.MIMI_ARMS["mimi_32_uniform_zero"].kbps == pytest.approx(4.4)
    assert channel.MIMI_ARMS["mimi_8_uniform_zero"].kbps == pytest.approx(1.1)
    assert channel.MIMI_ARMS["mimi_32_split_cb0_repeat"].protected_kbps == pytest.approx(0.1375)
    assert channel.MIMI_ARMS["mimi_32_split_cb0_3_repeat"].protected_kbps == pytest.approx(0.55)
    assert channel.MIMI_ARMS["mimi_32_split_cb0_7_repeat"].protected_kbps == pytest.approx(1.1)


def test_mimi_loss_fill():
    codes = np.arange(6 * 32).reshape(6, 32)
    lost = np.array([False, True, True, False, False, True])
    zero = channel.apply_mimi_loss(codes, lost, channel.MIMI_ARMS["mimi_32_split_cb0_3_zero"])
    assert np.array_equal(zero[1, :4], codes[1, :4]) and (zero[1, 4:] == channel.ERASED).all()
    assert np.array_equal(zero[3], codes[3])
    repeat = channel.apply_mimi_loss(codes, lost, channel.MIMI_ARMS["mimi_32_uniform_repeat"])
    assert np.array_equal(repeat[1], codes[0]) and np.array_equal(repeat[2], codes[0])
    assert np.array_equal(repeat[5], codes[4])
    eight = channel.apply_mimi_loss(codes, lost, channel.MIMI_ARMS["mimi_8_split_cb0_repeat"])
    assert eight.shape == (6, 8) and eight[1, 0] == codes[1, 0] and np.array_equal(eight[1, 1:], codes[0, 1:8])


def test_haru_wire_rates():
    assert channel.haru_kbps("fp16") == pytest.approx(7.68)
    assert channel.haru_kbps("int8") == pytest.approx(3.84 + 0.12)
    assert channel.haru_kbps("int4") == pytest.approx(1.92 + 0.12)


def test_haru_quantization_error_grows_with_fewer_bits():
    rng = np.random.default_rng(0)
    latents = (rng.standard_normal((200, 64)) * 4).astype(np.float32)
    error = {q: float(np.mean((latents - channel.quantize_latents(latents, q)) ** 2)) for q in channel.HARU_QUANT}
    assert error["fp16"] < 1e-5 < error["int8"] < error["int4"]
    assert np.abs(channel.quantize_latents(latents, "int4")).max() <= np.abs(latents).max() * 1.001


def test_haru_concealment():
    latents = np.arange(6, dtype=np.float32)[:, None] * np.ones((1, 64), dtype=np.float32)
    lost = np.array([False, True, False, True, True, False])
    zero = channel.conceal_latents(latents, lost, "zero")
    assert (zero[1] == 0).all() and (zero[2] == 2).all()
    repeat = channel.conceal_latents(latents, lost, "repeat")
    assert (repeat[1] == 0).all() and (repeat[3] == 2).all() and (repeat[4] == 2).all()
    lerp = channel.conceal_latents(latents, lost, "lerp")
    assert (lerp[1] == 1).all()  # mean of frames 0 and 2
    assert (lerp[3] == 2).all()  # next frame is lost too: hold
    assert (lerp[4] == 3.5).all()  # mean of the held frame (2) and frame 5


def test_entity_matching():
    reference = "The order ID is A-B-C-1-2-3 and I leave on July 15th with 500 US dollars."
    hits = text.critical_token_hits(reference, "the order id is ABC123, leaving July fifteenth with $500", ["ABC123", "July 15", "500", "EUR"])
    assert [(h["entity"], h["hit"]) for h in hits] == [
        ("ABC123", True), ("July 15", True), ("500", True),
    ]
    miss = text.critical_token_hits(reference, "the order id is AVC123 with 1500", ["ABC123", "500"])
    assert [h["hit"] for h in miss] == [False, False]

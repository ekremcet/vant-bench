#!/usr/bin/env python3
"""Bring your own closed-loop steering policy: subclass ``SteeringPolicy`` and benchmark it.

    python examples/custom_steering_policy.py
    vant-bench steer-sim --scenario composite_120s \
        --policy examples.custom_steering_policy:LatencyFirstSteeringPolicy \
        --policy steering_casc_multicodec --policy gcc_adaptive_opus

This example implements a simple WebRTC-first policy that stays on 20 ms Opus during clean/random
loss, switches to 20 ms DRED on burst outages or shared-FIFO queues, and only steps down to 40 ms
adapted Opus when a tight byte cap is confirmed.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow running from a checkout

from vant_bench.steering import (  # noqa: E402
    BottleneckRegime,
    OperatingMode,
    SteeringDecision,
    SteeringPolicy,
    TelemetryWindow,
)


class LatencyFirstSteeringPolicy(SteeringPolicy):
    """Low-latency WebRTC policy that prefers 20 ms framing unless a tight byte cap is active."""

    def __init__(self, queue_ms: float = 45.0, loss_thresh: float = 0.05):
        self.queue_ms = queue_ms
        self.loss_thresh = loss_thresh
        self._mode = OperatingMode.WEBRTC_OPUS_20MS_LBRR
        self._regime = BottleneckRegime.CLEAN

    @property
    def mode(self) -> OperatingMode:
        return self._mode

    def observe(self, obs: TelemetryWindow) -> SteeringDecision:
        prev = self._mode
        congested = obs.rtt_inflation_ms >= self.queue_ms
        low_rate = obs.offered_kbps <= 28.0

        if congested and low_rate and obs.loss_rate >= 0.08:
            # Queue persists even at low rate -> shared packet FIFO -> switch to 20 ms DRED
            self._regime = BottleneckRegime.SHARED_PFIFO
            self._mode = OperatingMode.WEBRTC_OPUS_DRED_ADAPTIVE
            reason = "pfifo_detected_use_dred"
        elif congested and (obs.loss_rate >= self.loss_thresh or obs.delivered_ratio < 0.85):
            # Step down to 40 ms 12 kbps (shorter framing than 60 ms) to test queue drain
            self._regime = BottleneckRegime.BYTE_CAP
            self._mode = OperatingMode.WEBRTC_OPUS_12K_40MS
            reason = "probe_byte_cap_40ms"
        elif not congested and obs.burst_run_ms >= 80.0 and obs.loss_rate >= self.loss_thresh:
            self._regime = BottleneckRegime.BURST_LOSS
            self._mode = OperatingMode.WEBRTC_OPUS_DRED_ADAPTIVE
            reason = "burst_use_dred"
        elif obs.rtt_inflation_ms < 25.0 and obs.loss_rate < 0.02 and obs.burst_run_ms < 40.0:
            self._regime = BottleneckRegime.CLEAN
            self._mode = OperatingMode.WEBRTC_OPUS_20MS_LBRR
            reason = "path_clean"
        else:
            reason = "hold"
        return SteeringDecision(obs.time_s, self._regime, self._mode, self._mode != prev, reason)


if __name__ == "__main__":
    policy = LatencyFirstSteeringPolicy()
    windows = [
        TelemetryWindow(0.0, rtt_inflation_ms=1.0, loss_rate=0.0, burst_run_ms=0.0, offered_kbps=43.6, delivered_kbps=43.6),
        TelemetryWindow(1.0, rtt_inflation_ms=120.0, loss_rate=0.25, burst_run_ms=60.0, offered_kbps=43.6, delivered_kbps=32.5),
        TelemetryWindow(2.0, rtt_inflation_ms=130.0, loss_rate=0.35, burst_run_ms=60.0, offered_kbps=22.3, delivered_kbps=14.5),
        TelemetryWindow(3.0, rtt_inflation_ms=2.0, loss_rate=0.10, burst_run_ms=240.0, offered_kbps=63.5, delivered_kbps=57.1),
        TelemetryWindow(4.0, rtt_inflation_ms=1.0, loss_rate=0.0, burst_run_ms=0.0, offered_kbps=63.5, delivered_kbps=63.5),
    ]
    for w in windows:
        dec = policy.observe(w)
        print(f"t={dec.time_s:4.1f}s  regime={dec.regime.value:<13}  mode={dec.mode.value:<26}  switched={str(dec.switched):<5}  ({dec.reason})")

"""Closed-loop bottleneck-aware voice-AI transport steering controller.

Observes sliding-window transport telemetry every 0.5-1.0 s (RTT inflation above baseline,
packet loss rate, burst outage run length, offered/delivered wire rates) and selects the
transport/codec operating mode with hysteresis, dwell timers, and closed-loop queue-drain
verification to distinguish byte-capped links from shared packet-FIFO bottlenecks.

Also provides a GCC-style WebRTC adaptive Opus baseline that reduces bitrate and lengthens
packet duration under congestion without queue-type awareness.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import importlib


class BottleneckRegime(str, Enum):
    CLEAN = "clean"
    RANDOM_LOSS = "rand_loss"
    BURST_LOSS = "burst_loss"
    BYTE_CAP = "byte_cap"
    SHARED_PFIFO = "shared_pfifo"


class OperatingMode(str, Enum):
    WEBRTC_OPUS_20MS_LBRR = "webrtc_opus_20ms_lbrr"
    WEBRTC_OPUS_12K_40MS = "webrtc_opus_12k_40ms"
    WEBRTC_OPUS_16K_60MS = "webrtc_opus_16k_60ms"
    WEBRTC_OPUS_DRED_ADAPTIVE = "webrtc_opus_dred_adaptive"
    MOQ_OPUS_1500 = "moq_opus_1500"
    MOQ_MIMI32_SPLIT = "moq_mimi32_split"
    MOQ_HARU_REL = "moq_haru_rel"


MODE_OFFERED_KBPS: dict[OperatingMode, float] = {
    OperatingMode.WEBRTC_OPUS_20MS_LBRR: 43.6,
    OperatingMode.WEBRTC_OPUS_12K_40MS: 22.3,
    OperatingMode.WEBRTC_OPUS_16K_60MS: 21.6,
    OperatingMode.WEBRTC_OPUS_DRED_ADAPTIVE: 63.5,
    OperatingMode.MOQ_OPUS_1500: 49.0,
    OperatingMode.MOQ_MIMI32_SPLIT: 12.5,
    OperatingMode.MOQ_HARU_REL: 8.9,
}

MODE_FRAME_MS: dict[OperatingMode, float] = {
    OperatingMode.WEBRTC_OPUS_20MS_LBRR: 20.0,
    OperatingMode.WEBRTC_OPUS_12K_40MS: 40.0,
    OperatingMode.WEBRTC_OPUS_16K_60MS: 60.0,
    OperatingMode.WEBRTC_OPUS_DRED_ADAPTIVE: 20.0,
    OperatingMode.MOQ_OPUS_1500: 20.0,
    OperatingMode.MOQ_MIMI32_SPLIT: 80.0,
    OperatingMode.MOQ_HARU_REL: 400.0 / 3.0,
}


@dataclass(frozen=True)
class TelemetryWindow:
    """Sliding-window telemetry observation emitted every 0.2-1.0 s."""

    time_s: float
    rtt_inflation_ms: float
    loss_rate: float
    burst_run_ms: float
    offered_kbps: float
    delivered_kbps: float
    window_s: float = 1.0
    payload_kbps: float | None = None

    @property
    def delivered_ratio(self) -> float:
        if self.offered_kbps <= 0.0:
            return 1.0
        return max(0.0, min(1.5, self.delivered_kbps / self.offered_kbps))


@dataclass(frozen=True)
class SteeringDecision:
    time_s: float
    regime: BottleneckRegime
    mode: OperatingMode
    switched: bool
    reason: str


@dataclass
class SteeringConfig:
    """Thresholds, hysteresis, and dwell timers for bottleneck-aware steering."""

    profile: str = "cascaded_multicodec"  # cascaded_multicodec | cascaded_webrtc | fullduplex
    queue_inflation_ms: float = 45.0
    queue_clear_ms: float = 25.0
    loss_enter: float = 0.04
    loss_clear: float = 0.02
    burst_enter_ms: float = 80.0
    low_rate_threshold_kbps: float = 28.0
    pfifo_loss_confirm: float = 0.08
    dwell_windows: int = 2
    recovery_windows: int = 3
    # Periodically probe upward from BYTE_CAP to detect when a rate cap lifts.
    byte_cap_reprobe_windows: int = 12
    # Periodically probe downward from SHARED_PFIFO if delivered throughput looks cap-bound.
    pfifo_reprobe_windows: int = 8


class SteeringPolicy(ABC):
    """Abstract interface for closed-loop voice-AI transport/codec steering policies.

    Subclass ``SteeringPolicy`` and implement :attr:`mode` and :meth:`observe` to
    benchmark your own controller with ``vant-bench steer-sim --policy pkg.mod:Class``.
    """

    @property
    @abstractmethod
    def mode(self) -> OperatingMode:
        """Currently active transport/codec operating mode."""

    @abstractmethod
    def observe(self, obs: TelemetryWindow) -> SteeringDecision:
        """Process one sliding-window telemetry observation and return the next decision."""

    def reset(self) -> None:
        """Optional hook to reset controller state between episodes."""


class StaticPolicy(SteeringPolicy):
    """Fixed operating-mode baseline that ignores telemetry."""

    def __init__(self, fixed_mode: OperatingMode):
        self._mode = fixed_mode
        self.history: list[SteeringDecision] = []

    @property
    def mode(self) -> OperatingMode:
        return self._mode

    def observe(self, obs: TelemetryWindow) -> SteeringDecision:
        dec = SteeringDecision(obs.time_s, BottleneckRegime.CLEAN, self._mode, False, "static")
        self.history.append(dec)
        return dec


class SteeringController(SteeringPolicy):
    """Online bottleneck classifier and hysteresis-guarded mode selector.

    Distinguishes five network states:
    1. CLEAN: low RTT inflation, negligible loss -> 20 ms WebRTC Opus LBRR.
    2. RANDOM_LOSS: low RTT inflation, isolated packet losses (short bursts) -> 20 ms WebRTC Opus LBRR.
    3. BURST_LOSS: low RTT inflation, multi-packet outage runs (>= 80 ms) -> MOQT Mimi split (cascaded)
       or WebRTC DRED adaptive (WebRTC-only / full-duplex).
    4. BYTE_CAP: standing queue + loss that clears immediately once offered rate drops below ~28 kbps ->
       MOQT Mimi split (cascaded) or WebRTC 16k/60ms (WebRTC-only / full-duplex).
    5. SHARED_PFIFO: standing queue + persistent loss EVEN at low offered rate (<= 28 kbps), proving
       cross-traffic dominates a packet-counted queue -> MOQT Opus 1500 (cascaded) or WebRTC DRED adaptive
       (WebRTC-only / full-duplex).
    """

    def __init__(self, config: SteeringConfig | None = None):
        self.cfg = config or SteeringConfig()
        self.regime = BottleneckRegime.CLEAN
        self._mode = self._mode_for(BottleneckRegime.CLEAN)
        self._windows_in_state = 0
        self._pending_regime: BottleneckRegime | None = None
        self._pending_count = 0
        self._byte_cap_probe_active = False
        self._reprobing_from_cap = False
        self._reprobing_from_pfifo = False
        self._reprobe_countdown = self.cfg.byte_cap_reprobe_windows
        self._pfifo_reprobe_countdown = self.cfg.pfifo_reprobe_windows
        self.history: list[SteeringDecision] = []

    @property
    def mode(self) -> OperatingMode:
        return self._mode

    @mode.setter
    def mode(self, value: OperatingMode) -> None:
        self._mode = value

    def _mode_for(self, regime: BottleneckRegime) -> OperatingMode:
        p = self.cfg.profile
        if p == "cascaded_multicodec":
            return {
                BottleneckRegime.CLEAN: OperatingMode.WEBRTC_OPUS_20MS_LBRR,
                BottleneckRegime.RANDOM_LOSS: OperatingMode.WEBRTC_OPUS_20MS_LBRR,
                BottleneckRegime.BURST_LOSS: OperatingMode.MOQ_MIMI32_SPLIT,
                BottleneckRegime.BYTE_CAP: OperatingMode.MOQ_MIMI32_SPLIT,
                BottleneckRegime.SHARED_PFIFO: OperatingMode.MOQ_OPUS_1500,
            }[regime]
        if p == "cascaded_webrtc":
            return {
                BottleneckRegime.CLEAN: OperatingMode.WEBRTC_OPUS_20MS_LBRR,
                BottleneckRegime.RANDOM_LOSS: OperatingMode.WEBRTC_OPUS_20MS_LBRR,
                BottleneckRegime.BURST_LOSS: OperatingMode.WEBRTC_OPUS_DRED_ADAPTIVE,
                BottleneckRegime.BYTE_CAP: OperatingMode.WEBRTC_OPUS_16K_60MS,
                BottleneckRegime.SHARED_PFIFO: OperatingMode.WEBRTC_OPUS_DRED_ADAPTIVE,
            }[regime]
        if p == "fullduplex":
            return {
                BottleneckRegime.CLEAN: OperatingMode.WEBRTC_OPUS_20MS_LBRR,
                BottleneckRegime.RANDOM_LOSS: OperatingMode.WEBRTC_OPUS_20MS_LBRR,
                BottleneckRegime.BURST_LOSS: OperatingMode.WEBRTC_OPUS_DRED_ADAPTIVE,
                BottleneckRegime.BYTE_CAP: OperatingMode.WEBRTC_OPUS_16K_60MS,
                BottleneckRegime.SHARED_PFIFO: OperatingMode.WEBRTC_OPUS_DRED_ADAPTIVE,
            }[regime]
        raise ValueError(f"unknown steering profile: {p}")

    def _classify_instant(self, obs: TelemetryWindow) -> tuple[BottleneckRegime, str]:
        c = self.cfg
        congested = obs.rtt_inflation_ms >= c.queue_inflation_ms
        low_rate_now = obs.offered_kbps <= c.low_rate_threshold_kbps

        # Queue-drain verification: if we are sending at a low rate (<= 28 kbps) and
        # STILL experiencing a standing queue + packet loss, the queue is driven by
        # competing traffic in a shared packet FIFO, not by our own byte rate.
        if congested and low_rate_now and obs.loss_rate >= c.pfifo_loss_confirm:
            return BottleneckRegime.SHARED_PFIFO, "queue_and_loss_persist_at_low_rate"

        # If we already confirmed SHARED_PFIFO and queue inflation + loss remain elevated
        # while we are in the high-rate PFIFO recovery mode (MOQT Opus or DRED), stay in SHARED_PFIFO.
        if self.regime == BottleneckRegime.SHARED_PFIFO and congested and obs.loss_rate >= c.loss_enter:
            return BottleneckRegime.SHARED_PFIFO, "pfifo_congestion_persists"

        # Congestion with a standing queue while sending > 28 kbps:
        # Initially hypothesize BYTE_CAP (step down to low-rate mode to verify queue drain).
        if congested and (obs.loss_rate >= c.loss_enter or obs.delivered_ratio < 0.85):
            return BottleneckRegime.BYTE_CAP, "standing_queue_step_down_probe"

        # Non-congestive burst loss: low queue inflation, long outage runs.
        if not congested and obs.burst_run_ms >= c.burst_enter_ms and obs.loss_rate >= c.loss_enter:
            return BottleneckRegime.BURST_LOSS, "non_congestive_burst_outage"

        # Non-congestive random loss: low queue inflation, short bursts.
        if not congested and obs.loss_rate >= c.loss_enter:
            return BottleneckRegime.RANDOM_LOSS, "non_congestive_random_loss"

        # Clean window while already in BYTE_CAP: queue drained because our rate fits under 32 kbps!
        if self.regime == BottleneckRegime.BYTE_CAP and low_rate_now and not congested and obs.loss_rate < c.loss_clear:
            return BottleneckRegime.BYTE_CAP, "byte_cap_queue_drained"

        if obs.rtt_inflation_ms < c.queue_clear_ms and obs.loss_rate < c.loss_clear and obs.burst_run_ms < 40.0:
            return BottleneckRegime.CLEAN, "path_clean"

        return self.regime, "hysteresis_hold"

    def observe(self, obs: TelemetryWindow) -> SteeringDecision:
        """Process one telemetry window and return the selected operating mode."""
        c = self.cfg
        self._windows_in_state += 1
        prev_mode = self.mode
        prev_regime = self.regime

        # If we just ran a 1-window upward reprobe from BYTE_CAP to check if the cap lifted:
        if self._reprobing_from_cap:
            self._reprobing_from_cap = False
            if obs.rtt_inflation_ms >= c.queue_inflation_ms or obs.loss_rate >= c.loss_enter:
                # Cap is still active -> snap right back to BYTE_CAP immediately.
                self.regime = BottleneckRegime.BYTE_CAP
                self.mode = self._mode_for(self.regime)
                self._windows_in_state = 0
                self._pending_regime = None
                self._pending_count = 0
                self._reprobe_countdown = c.byte_cap_reprobe_windows
                dec = SteeringDecision(obs.time_s, self.regime, self.mode, self.mode != prev_mode, "reprobe_confirmed_byte_cap")
                self.history.append(dec)
                return dec
            # Cap lifted -> transition to CLEAN!
            self.regime = BottleneckRegime.CLEAN
            self.mode = self._mode_for(self.regime)
            self._windows_in_state = 0
            self._pending_regime = None
            self._pending_count = 0
            dec = SteeringDecision(obs.time_s, self.regime, self.mode, self.mode != prev_mode, "reprobe_cap_lifted")
            self.history.append(dec)
            return dec

        # If we just ran a 1-window downward probe from SHARED_PFIFO to test if the link became BYTE_CAP:
        if self._reprobing_from_pfifo:
            self._reprobing_from_pfifo = False
            if obs.rtt_inflation_ms < c.queue_clear_ms and obs.loss_rate < c.loss_clear:
                # Queue drained at low rate -> confirmed transition to BYTE_CAP!
                self.regime = BottleneckRegime.BYTE_CAP
                self.mode = self._mode_for(self.regime)
                self._windows_in_state = 0
                self._pending_regime = None
                self._pending_count = 0
                self._reprobe_countdown = c.byte_cap_reprobe_windows
                dec = SteeringDecision(obs.time_s, self.regime, self.mode, self.mode != prev_mode, "pfifo_reprobe_confirmed_byte_cap")
                self.history.append(dec)
                return dec
            # Queue persisted -> still SHARED_PFIFO!
            self.regime = BottleneckRegime.SHARED_PFIFO
            self.mode = self._mode_for(self.regime)
            self._windows_in_state = 0
            self._pfifo_reprobe_countdown = c.pfifo_reprobe_windows
            dec = SteeringDecision(obs.time_s, self.regime, self.mode, self.mode != prev_mode, "pfifo_reprobe_still_pfifo")
            self.history.append(dec)
            return dec

        candidate, reason = self._classify_instant(obs)

        # Trigger immediate downward probe from SHARED_PFIFO if delivered throughput collapses to a tight
        # byte-cap ceiling (<= 34 kbps while offering >= 48 kbps and loss >= 35%) or periodically.
        if self.regime == BottleneckRegime.SHARED_PFIFO and candidate == BottleneckRegime.SHARED_PFIFO:
            self._pfifo_reprobe_countdown -= 1
            tight_cap_signature = obs.offered_kbps >= 48.0 and obs.delivered_kbps <= 34.0 and obs.loss_rate >= 0.35
            if tight_cap_signature or self._pfifo_reprobe_countdown <= 0:
                self._reprobing_from_pfifo = True
                self.mode = self._mode_for(BottleneckRegime.BYTE_CAP)
                dec = SteeringDecision(obs.time_s, self.regime, self.mode, self.mode != prev_mode, "pfifo_downward_cap_probe")
                self.history.append(dec)
                return dec

        # Fast-escape rule: if we hypothesized BYTE_CAP and the very next window at low rate
        # STILL shows a standing queue + loss, immediately promote to SHARED_PFIFO without waiting
        # out the normal dwell timer (avoids staying in 60 ms / low-rate mode under a packet FIFO!).
        if (
            self.regime == BottleneckRegime.BYTE_CAP
            and candidate == BottleneckRegime.SHARED_PFIFO
            and reason == "queue_and_loss_persist_at_low_rate"
        ):
            self.regime = BottleneckRegime.SHARED_PFIFO
            self.mode = self._mode_for(self.regime)
            self._windows_in_state = 0
            self._pending_regime = None
            self._pending_count = 0
            dec = SteeringDecision(obs.time_s, self.regime, self.mode, self.mode != prev_mode, "fast_escape_pfifo_confirmed")
            self.history.append(dec)
            return dec

        # Periodic upward reprobe when sitting cleanly in BYTE_CAP to detect cap release.
        if self.regime == BottleneckRegime.BYTE_CAP and candidate == BottleneckRegime.BYTE_CAP:
            self._reprobe_countdown -= 1
            if self._reprobe_countdown <= 0:
                self._reprobing_from_cap = True
                self.mode = OperatingMode.WEBRTC_OPUS_20MS_LBRR
                dec = SteeringDecision(obs.time_s, self.regime, self.mode, self.mode != prev_mode, "byte_cap_upward_reprobe")
                self.history.append(dec)
                return dec
            self._pending_regime = None
            self._pending_count = 0
            dec = SteeringDecision(obs.time_s, self.regime, self.mode, False, reason)
            self.history.append(dec)
            return dec

        if candidate == self.regime:
            self._pending_regime = None
            self._pending_count = 0
            dec = SteeringDecision(obs.time_s, self.regime, self.mode, False, reason)
            self.history.append(dec)
            return dec

        # Apply dwell and confirmation counters to prevent flapping.
        if candidate == self._pending_regime:
            self._pending_count += 1
        else:
            self._pending_regime = candidate
            self._pending_count = 1

        if candidate == BottleneckRegime.CLEAN:
            needed = c.recovery_windows
        elif candidate == BottleneckRegime.BYTE_CAP and prev_regime in (BottleneckRegime.CLEAN, BottleneckRegime.RANDOM_LOSS):
            needed = 1  # react rapidly to congestion onset
        elif candidate == BottleneckRegime.BURST_LOSS and prev_regime in (BottleneckRegime.CLEAN, BottleneckRegime.RANDOM_LOSS):
            needed = 1  # react rapidly to burst outages
        else:
            needed = c.dwell_windows

        can_switch = self._pending_count >= needed and (self._windows_in_state >= c.dwell_windows or needed == 1)
        if can_switch:
            self.regime = candidate
            self.mode = self._mode_for(self.regime)
            self._windows_in_state = 0
            self._pending_regime = None
            self._pending_count = 0
            if self.regime == BottleneckRegime.BYTE_CAP:
                self._reprobe_countdown = c.byte_cap_reprobe_windows
            dec = SteeringDecision(obs.time_s, self.regime, self.mode, self.mode != prev_mode, f"switch:{reason}")
            self.history.append(dec)
            return dec

        dec = SteeringDecision(obs.time_s, self.regime, self.mode, False, f"pending:{candidate.value}({self._pending_count}/{needed})")
        self.history.append(dec)
        return dec


@dataclass
class FastGatedSteeringConfig(SteeringConfig):
    """Sub-second (200 ms / 5 Hz) VBR-silence-gated steering configuration (Stage 8 S2b)."""

    window_ms: int = 200
    vbr_silence_kbps: float = 14.0
    post_switch_settle_windows: int = 2
    dwell_windows: int = 2
    recovery_windows: int = 5
    burst_recovery_windows: int = 15
    byte_cap_reprobe_windows: int = 40
    cap_reprobe_eval_windows: int = 6
    pfifo_reprobe_windows: int = 20


MODE_NOMINAL_PAYLOAD_KBPS: dict[OperatingMode, float] = {
    OperatingMode.WEBRTC_OPUS_20MS_LBRR: 24.0,
    OperatingMode.WEBRTC_OPUS_12K_40MS: 12.0,
    OperatingMode.WEBRTC_OPUS_16K_60MS: 16.0,
    OperatingMode.WEBRTC_OPUS_DRED_ADAPTIVE: 48.0,
    OperatingMode.MOQ_OPUS_1500: 24.0,
    OperatingMode.MOQ_MIMI32_SPLIT: 12.0,
    OperatingMode.MOQ_HARU_REL: 8.0,
}


class FastGatedSteeringController(SteeringController):
    """5 Hz (200 ms) VBR-silence-gated bottleneck-aware steering controller (Stage 8 S2b).

    Fixes the 1 Hz RTCP XR limitation where VBR silence pauses drain byte-capped queues
    and corrupt upward/downward queue-drain probes:
    1. Runs at 5 Hz (200 ms feedback cadence) for sub-second onset and fast-escape reaction.
    2. Applies a post-switch settle window so pre-switch packets drain before probe evaluation.
    3. Gates queue-drain probes and clean-recovery timers during VBR silence/DTX pauses
       (sender payload bitrate below mode-adjusted ``vbr_silence_kbps`` threshold).
    4. Uses a burst-specific clean recovery hysteresis (``burst_recovery_windows``) so
       inter-burst clean gaps do not cause regime flapping at 5 Hz.
    """

    def __init__(self, config: FastGatedSteeringConfig | None = None):
        self.fast_cfg = config or FastGatedSteeringConfig()
        super().__init__(self.fast_cfg)
        self._settle_remaining = 0
        self._cap_reprobe_clean_count = 0
        self.skipped_silence_windows = 0

    def reset(self) -> None:
        super().__init__(self.fast_cfg)
        self._settle_remaining = 0
        self._cap_reprobe_clean_count = 0
        self.skipped_silence_windows = 0

    def _silence_threshold_kbps(self) -> float:
        nom = MODE_NOMINAL_PAYLOAD_KBPS.get(self.mode, 24.0)
        return min(self.fast_cfg.vbr_silence_kbps, 0.65 * nom)

    def _is_vbr_silence(self, obs: TelemetryWindow) -> bool:
        if obs.payload_kbps is None:
            return False
        return obs.payload_kbps < self._silence_threshold_kbps()

    def observe(self, obs: TelemetryWindow) -> SteeringDecision:
        c = self.fast_cfg
        prev_mode = self.mode
        prev_regime = self.regime

        if self._settle_remaining > 0:
            self._settle_remaining -= 1
            dec = SteeringDecision(obs.time_s, self.regime, self.mode, False, "post_switch_settle")
            self.history.append(dec)
            return dec

        is_silence = self._is_vbr_silence(obs)
        if is_silence:
            active_congested = obs.rtt_inflation_ms >= c.queue_inflation_ms and obs.loss_rate >= c.loss_enter
            active_burst = obs.burst_run_ms >= c.burst_enter_ms and obs.loss_rate >= c.loss_enter
            if not active_congested and not active_burst:
                self.skipped_silence_windows += 1
                dec = SteeringDecision(obs.time_s, self.regime, self.mode, False, "vbr_silence_gated")
                self.history.append(dec)
                return dec

        # Multi-window upward reprobe evaluation so TBF burst buckets fully drain before declaring CLEAN.
        if self._reprobing_from_cap:
            if obs.rtt_inflation_ms >= c.queue_inflation_ms or obs.loss_rate >= c.loss_enter:
                self._cap_reprobe_clean_count = 0
                dec = super().observe(obs)
                if dec.switched or self.mode != prev_mode:
                    self._settle_remaining = c.post_switch_settle_windows
                return dec
            self._cap_reprobe_clean_count += 1
            if self._cap_reprobe_clean_count < max(1, c.cap_reprobe_eval_windows):
                dec = SteeringDecision(obs.time_s, self.regime, self.mode, False, "cap_reprobe_eval")
                self.history.append(dec)
                return dec
            self._cap_reprobe_clean_count = 0
            dec = super().observe(obs)
            if dec.switched or self.mode != prev_mode:
                self._settle_remaining = c.post_switch_settle_windows
            return dec

        # Apply burst-specific clean recovery window count when exiting BURST_LOSS.
        saved_recovery = c.recovery_windows
        if prev_regime == BottleneckRegime.BURST_LOSS:
            c.recovery_windows = c.burst_recovery_windows
        try:
            # Pause upward/downward reprobe triggers during silence even if active_congested/active_burst fired.
            if is_silence:
                saved_cap_cd = self._reprobe_countdown
                saved_pfifo_cd = self._pfifo_reprobe_countdown
                self._reprobe_countdown = max(2, self._reprobe_countdown)
                self._pfifo_reprobe_countdown = max(2, self._pfifo_reprobe_countdown)
                dec = super().observe(obs)
                if not dec.switched:
                    self._reprobe_countdown = saved_cap_cd
                    self._pfifo_reprobe_countdown = saved_pfifo_cd
            else:
                dec = super().observe(obs)
        finally:
            c.recovery_windows = saved_recovery

        if dec.switched or self.mode != prev_mode:
            self._settle_remaining = c.post_switch_settle_windows
        return dec


class NaiveGCCController(SteeringPolicy):
    """Closed-loop GCC-style WebRTC adaptive Opus baseline (queue-type blind).

    Under delay inflation or packet loss, steps down bitrate and lengthens packet duration
    (24k/20ms -> 12k/40ms -> 16k/60ms). Under clean windows, steps back up with hysteresis.
    Cannot distinguish a byte-capped link from a shared packet-FIFO bottleneck.
    """

    LADDER = (
        OperatingMode.WEBRTC_OPUS_20MS_LBRR,
        OperatingMode.WEBRTC_OPUS_12K_40MS,
        OperatingMode.WEBRTC_OPUS_16K_60MS,
    )

    def __init__(self, recovery_windows: int = 3):
        self.level = 0
        self.recovery_windows = recovery_windows
        self._clean_streak = 0
        self.history: list[SteeringDecision] = []

    @property
    def mode(self) -> OperatingMode:
        return self.LADDER[self.level]

    def observe(self, obs: TelemetryWindow) -> SteeringDecision:
        prev = self.mode
        congested = obs.rtt_inflation_ms >= 45.0 or obs.loss_rate >= 0.08
        clean = obs.rtt_inflation_ms < 25.0 and obs.loss_rate < 0.02 and obs.burst_run_ms < 40.0
        reason = "hold"
        if congested:
            self._clean_streak = 0
            if self.level < len(self.LADDER) - 1:
                self.level += 1
                reason = "gcc_step_down"
            else:
                reason = "gcc_at_floor"
        elif clean:
            self._clean_streak += 1
            if self._clean_streak >= self.recovery_windows and self.level > 0:
                self.level -= 1
                self._clean_streak = 0
                reason = "gcc_step_up"
        else:
            self._clean_streak = 0

        inferred = BottleneckRegime.CLEAN if self.level == 0 else BottleneckRegime.BYTE_CAP
        dec = SteeringDecision(obs.time_s, inferred, self.mode, self.mode != prev, reason)
        self.history.append(dec)
        return dec


BUILTIN_POLICIES: dict[str, tuple[str, object]] = {
    "steering_casc_multicodec": (
        "Queue-drain bottleneck-aware steering (WebRTC Opus / MOQT Mimi split / MOQT Opus)",
        lambda: SteeringController(SteeringConfig(profile="cascaded_multicodec")),
    ),
    "steering_casc_webrtc": (
        "Queue-drain bottleneck-aware steering (WebRTC-only: 20ms LBRR / 60ms / DRED adaptive)",
        lambda: SteeringController(SteeringConfig(profile="cascaded_webrtc")),
    ),
    "steering_casc_webrtc_200ms_gated": (
        "5 Hz (200 ms) VBR-silence-gated steering (WebRTC-only: 20ms LBRR / 60ms / DRED adaptive)",
        lambda: FastGatedSteeringController(FastGatedSteeringConfig(profile="cascaded_webrtc")),
    ),
    "steering_casc_multicodec_200ms_gated": (
        "5 Hz (200 ms) VBR-silence-gated steering (WebRTC Opus / MOQT Mimi split / MOQT Opus)",
        lambda: FastGatedSteeringController(FastGatedSteeringConfig(profile="cascaded_multicodec")),
    ),
    "steering_fullduplex": (
        "Queue-drain bottleneck-aware steering for full-duplex 240 ms latency budgets",
        lambda: SteeringController(SteeringConfig(profile="fullduplex")),
    ),
    "gcc_adaptive_opus": (
        "Queue-blind GCC-style adaptive WebRTC Opus ladder (20ms -> 40ms -> 60ms)",
        NaiveGCCController,
    ),
    "static_webrtc_opus_20ms": (
        "Static 20 ms WebRTC Opus (24 kbit/s, Deep PLC / LBRR)",
        lambda: StaticPolicy(OperatingMode.WEBRTC_OPUS_20MS_LBRR),
    ),
    "static_webrtc_opus_12k_40ms": (
        "Static 40 ms adapted WebRTC Opus (12 kbit/s)",
        lambda: StaticPolicy(OperatingMode.WEBRTC_OPUS_12K_40MS),
    ),
    "static_webrtc_opus_16k_60ms": (
        "Static 60 ms adapted WebRTC Opus (16 kbit/s)",
        lambda: StaticPolicy(OperatingMode.WEBRTC_OPUS_16K_60MS),
    ),
    "static_webrtc_opus_dred_adaptive": (
        "Static 20 ms WebRTC Opus DRED (48 kbit/s, adaptive jitter buffer)",
        lambda: StaticPolicy(OperatingMode.WEBRTC_OPUS_DRED_ADAPTIVE),
    ),
    "static_moq_opus_1500": (
        "Static MOQT per-frame Opus stream (1500 ms reset budget)",
        lambda: StaticPolicy(OperatingMode.MOQ_OPUS_1500),
    ),
    "static_moq_mimi32_split": (
        "Static MOQT Mimi 32-cb split (CB0-3 reliable stream + CB4-31 datagrams)",
        lambda: StaticPolicy(OperatingMode.MOQ_MIMI32_SPLIT),
    ),
    "static_moq_haru_rel": (
        "Static MOQT Haru-4B int8 reliable stream (1500 ms reset budget)",
        lambda: StaticPolicy(OperatingMode.MOQ_HARU_REL),
    ),
}


def load_policy(spec: str, *args, **kwargs) -> SteeringPolicy:
    """Instantiate a built-in steering policy by name or a custom ``module:Class``."""
    import os
    import sys

    if spec in BUILTIN_POLICIES and not args and not kwargs:
        factory = BUILTIN_POLICIES[spec][1]
        return factory()  # type: ignore[operator]
    module_name, _, class_name = spec.partition(":")
    if not module_name or not class_name:
        known = ", ".join(sorted(BUILTIN_POLICIES))
        raise ValueError(f"unknown steering policy {spec!r}; use module:Class or one of: {known}")
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    cls = getattr(importlib.import_module(module_name), class_name)
    obj = cls(*args, **kwargs)
    if not isinstance(obj, SteeringPolicy) and not (hasattr(obj, "observe") and hasattr(obj, "mode")):
        raise TypeError(f"{spec!r} must implement SteeringPolicy (mode property and observe() method)")
    return obj


# --------------------------------------------------------------------------------------------------------------------
# From-scratch closed-loop trajectory simulator (zero dependency on pre-computed CSV tables)
# --------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ScenarioSegment:
    regime: BottleneckRegime
    duration_s: int


SCENARIOS: dict[str, list[ScenarioSegment]] = {
    "composite_120s": [
        ScenarioSegment(BottleneckRegime.CLEAN, 20),
        ScenarioSegment(BottleneckRegime.BYTE_CAP, 30),
        ScenarioSegment(BottleneckRegime.SHARED_PFIFO, 30),
        ScenarioSegment(BottleneckRegime.BURST_LOSS, 20),
        ScenarioSegment(BottleneckRegime.CLEAN, 20),
    ],
    "mobile_commuter_120s": [
        ScenarioSegment(BottleneckRegime.CLEAN, 15),
        ScenarioSegment(BottleneckRegime.BURST_LOSS, 25),
        ScenarioSegment(BottleneckRegime.RANDOM_LOSS, 20),
        ScenarioSegment(BottleneckRegime.BYTE_CAP, 25),
        ScenarioSegment(BottleneckRegime.BURST_LOSS, 20),
        ScenarioSegment(BottleneckRegime.CLEAN, 15),
    ],
    "office_wifi_pfifo_120s": [
        ScenarioSegment(BottleneckRegime.CLEAN, 20),
        ScenarioSegment(BottleneckRegime.SHARED_PFIFO, 35),
        ScenarioSegment(BottleneckRegime.CLEAN, 20),
        ScenarioSegment(BottleneckRegime.SHARED_PFIFO, 30),
        ScenarioSegment(BottleneckRegime.CLEAN, 15),
    ],
    "cap_to_pfifo_flip_120s": [
        ScenarioSegment(BottleneckRegime.BYTE_CAP, 30),
        ScenarioSegment(BottleneckRegime.SHARED_PFIFO, 30),
        ScenarioSegment(BottleneckRegime.BYTE_CAP, 25),
        ScenarioSegment(BottleneckRegime.BURST_LOSS, 20),
        ScenarioSegment(BottleneckRegime.CLEAN, 15),
    ],
}


def expand_schedule(segments: list[ScenarioSegment]) -> list[BottleneckRegime]:
    out: list[BottleneckRegime] = []
    for seg in segments:
        out.extend([seg.regime] * int(seg.duration_s))
    return out


def _effective_loss(regime: BottleneckRegime, mode: OperatingMode) -> tuple[float, float, float, float]:
    """Return analytical (rtt_inflation_ms, raw_loss, burst_run_ms, unrecovered_loss) for a channel/mode pair.

    Models the physical interaction between link bottleneck, packet rate, framing interval,
    FEC/DRED redundancy, and reliable stream recovery without reading pre-computed tables.
    """
    offered = MODE_OFFERED_KBPS[mode]
    frame_ms = MODE_FRAME_MS[mode]
    is_reliable_moq = mode in (OperatingMode.MOQ_OPUS_1500, OperatingMode.MOQ_MIMI32_SPLIT, OperatingMode.MOQ_HARU_REL)
    has_dred = mode == OperatingMode.WEBRTC_OPUS_DRED_ADAPTIVE

    if regime == BottleneckRegime.CLEAN:
        return (1.5, 0.0, 0.0, 0.0)
    if regime == BottleneckRegime.RANDOM_LOSS:
        rtt_inf = 8.0 if is_reliable_moq else 2.0
        unrec = 0.0 if (is_reliable_moq or has_dred) else 0.015
        return (rtt_inf, 0.10, 20.0, unrec)
    if regime == BottleneckRegime.BURST_LOSS:
        rtt_inf = 22.0 if is_reliable_moq else 3.0
        if is_reliable_moq:
            unrec = 0.005
        elif has_dred:
            unrec = 0.025
        else:
            unrec = 0.12 if frame_ms == 20 else 0.16
        return (rtt_inf, 0.10, 240.0, unrec)
    if regime == BottleneckRegime.BYTE_CAP:
        cap_kbps = 32.0
        if offered <= cap_kbps * 0.90:
            return (12.0, 0.005, 0.0, 0.005)
        overload = min(0.85, max(0.05, (offered - cap_kbps) / offered))
        rtt_inf = 140.0 + 180.0 * overload
        unrec = 0.04 if (has_dred and overload < 0.55) else min(0.80, overload * (0.45 if is_reliable_moq else 1.0))
        return (rtt_inf, overload, 60.0 if overload > 0.15 else 20.0, unrec)
    # BottleneckRegime.SHARED_PFIFO: packet-counting tail-drop queue shared with a competing flow
    if is_reliable_moq:
        return (135.0, 0.18, 40.0, 0.01)
    # Longer frames pack more audio into each dropped packet -> worse unrecovered loss
    raw_loss = 0.48 if frame_ms == 20 else (0.52 if frame_ms == 40 else 0.58)
    unrec = 0.03 if has_dred else min(0.85, raw_loss * (frame_ms / 20.0) * 0.55)
    return (145.0, raw_loss, 80.0, unrec)


def sample_telemetry(
    regime: BottleneckRegime,
    mode: OperatingMode,
    time_s: float,
    rng: "np.random.Generator",
) -> tuple[TelemetryWindow, float]:
    """Generate one 1-second telemetry observation and unrecovered media loss fraction."""
    import numpy as np

    rtt_inf, raw_loss, burst_ms, unrec = _effective_loss(regime, mode)
    offered = MODE_OFFERED_KBPS[mode]
    rtt_sample = max(0.0, float(rtt_inf + rng.normal(0.0, max(1.0, 0.05 * rtt_inf))))
    loss_sample = float(np.clip(raw_loss + rng.normal(0.0, 0.01 if raw_loss > 0 else 0.0), 0.0, 0.95))
    burst_sample = max(0.0, float(burst_ms + (rng.normal(0.0, 10.0) if burst_ms >= 60.0 else 0.0)))
    delivered = max(0.0, offered * (1.0 - loss_sample))
    window = TelemetryWindow(
        time_s=time_s,
        rtt_inflation_ms=rtt_sample,
        loss_rate=loss_sample,
        burst_run_ms=burst_sample,
        offered_kbps=offered,
        delivered_kbps=delivered,
    )
    return window, unrec


def simulate_policy(
    policy_spec: str,
    segments: list[ScenarioSegment],
    *,
    sessions: int = 16,
    seed: int = 0,
) -> dict:
    """Run a steering policy across ``sessions`` seeded trials of a dynamic trajectory."""
    import numpy as np

    schedule = expand_schedule(segments)
    n_sec = len(schedule)
    regime_accs: list[float] = []
    conv_latencies: list[float] = []
    switches_list: list[int] = []
    wire_rates: list[float] = []
    unrec_losses: list[float] = []
    in_budget: list[float] = []

    for idx in range(sessions):
        rng = np.random.default_rng(10_000 + seed * 997 + idx * 131)
        policy = load_policy(policy_spec)
        correct = 0
        switches = 0
        sess_wire = 0.0
        sess_unrec = 0.0
        sess_budget = 0

        # Track transition indices for convergence latency
        transitions = [t for t in range(1, n_sec) if schedule[t] != schedule[t - 1]]
        next_tr_idx = 0
        waiting_since: int | None = None
        waiting_target: BottleneckRegime | None = None

        for t, true_regime in enumerate(schedule):
            current_mode = policy.mode
            obs, unrec = sample_telemetry(true_regime, current_mode, float(t), rng)
            dec = policy.observe(obs)

            if dec.regime == true_regime:
                correct += 1
            if dec.switched:
                switches += 1
            sess_wire += MODE_OFFERED_KBPS[current_mode]
            sess_unrec += unrec
            if MODE_FRAME_MS[current_mode] + obs.rtt_inflation_ms <= 240.0 and unrec <= 0.10:
                sess_budget += 1

            if next_tr_idx < len(transitions) and t == transitions[next_tr_idx]:
                waiting_since = t
                waiting_target = true_regime
                next_tr_idx += 1
            if waiting_since is not None and waiting_target is not None:
                if dec.regime == waiting_target:
                    conv_latencies.append(float(t - waiting_since))
                    waiting_since = None
                    waiting_target = None
                elif t + 1 < n_sec and schedule[t + 1] != waiting_target:
                    conv_latencies.append(float(t - waiting_since + 1))
                    waiting_since = None
                    waiting_target = None

        regime_accs.append(correct / max(1, n_sec))
        switches_list.append(switches)
        wire_rates.append(sess_wire / max(1, n_sec))
        unrec_losses.append(sess_unrec / max(1, n_sec))
        in_budget.append(sess_budget / max(1, n_sec))

    return {
        "policy": policy_spec,
        "sessions": sessions,
        "duration_s": n_sec,
        "regime_acc": round(float(np.mean(regime_accs)), 4),
        "conv_latency_s": round(float(np.mean(conv_latencies)), 2) if conv_latencies else 0.0,
        "switches_per_session": round(float(np.mean(switches_list)), 2),
        "wire_kbps": round(float(np.mean(wire_rates)), 2),
        "unrecovered_loss": round(float(np.mean(unrec_losses)), 4),
        "in_240ms_budget": round(float(np.mean(in_budget)), 4),
    }


__all__ = [
    "BUILTIN_POLICIES",
    "BottleneckRegime",
    "FastGatedSteeringConfig",
    "FastGatedSteeringController",
    "MODE_FRAME_MS",
    "MODE_NOMINAL_PAYLOAD_KBPS",
    "MODE_OFFERED_KBPS",
    "NaiveGCCController",
    "OperatingMode",
    "SCENARIOS",
    "ScenarioSegment",
    "StaticPolicy",
    "SteeringConfig",
    "SteeringController",
    "SteeringDecision",
    "SteeringPolicy",
    "TelemetryWindow",
    "expand_schedule",
    "load_policy",
    "sample_telemetry",
    "simulate_policy",
]

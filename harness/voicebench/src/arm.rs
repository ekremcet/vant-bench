//! One arm: the send schedule of the pack on one carrier, and the record of what arrives.
//!
//! `uplink` mode: the client sends each frame at its scheduled time; the server records.
//!
//! `tts` mode (downlink): the server sends each frame at its generation time. The client
//! records, and at the barge-in time of an utterance (counted from the arrival of its
//! first frame) it sends 2 s of user speech frames. The first of these frames that
//! arrives at the server is the barge-in detection: the server stops the utterance, and
//! on carriers that can do it, it tells the client to drop the buffered audio.

use crate::carrier::{Carrier, Inbound};
use crate::moq::{LocalTrack, MoqCarrier, RemoteKind, RemoteTrack};
use crate::rtc::{RtcCarrier, RtxResult};
use crate::util::{
  ArmSpec, EventLog, Job, NO_UTT, Pack, RtpClock, SteeringSpec, TrackSpec, kind, now_ns, resolve_relay_url, rtp_ticks,
  seek_pack_index, sleep_until_ns,
};
use crate::ws::WsCarrier;
use anyhow::{Context, Result, bail};
use serde::Serialize;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

/// User speech of a barge-in: 2 s of frames. An outage that is shorter does not hide all of them.
const MIC_FRAMES: u32 = 100;
const MIC_FRAME_NS: u64 = 20_000_000;
const MIC_DEADLINE_MS: u64 = 500;
/// The sender closes this time before the receiver stops its record.
const CLOSE_LEAD_NS: u64 = 1_000_000_000;

#[derive(Debug, Default, Serialize)]
pub struct Summary {
  pub arm: String,
  pub role: String,
  pub ready_ns: u64,
  pub sent: u64,
  pub send_failed: u64,
  pub received: u64,
  pub cancelled: u64,
  pub nack_sent: u64,
  pub rtx_sent: u64,
  pub rtx_expired: u64,
  pub error: Option<String>,
}

fn special(name: &str, priority: u8, deadline_ms: u64) -> TrackSpec {
  TrackSpec {
    name: name.to_string(),
    priority,
    delivery: "stream".to_string(),
    deadline_ms,
    group: "frame".to_string(),
    group_frames: 1,
  }
}

async fn open_carrier(
  job: &Job,
  arm: &ArmSpec,
  pack: &Pack,
  events: UnboundedSender<Inbound>,
  log: Arc<EventLog>,
) -> Result<Carrier> {
  let client = job.role == "client";
  let tts = job.mode == "tts";
  let bind: SocketAddr = arm.bind.parse().with_context(|| format!("bind address {}", arm.bind))?;
  // An arm that is not connected a short time after the start of the session has failed.
  let give_up_ns = job.start_at_ns + 5_000_000_000;
  match arm.carrier.as_str() {
    "moq" => {
      let (down, up) = if tts {
        (format!("{}/down", arm.namespace), format!("{}/up", arm.namespace))
      } else {
        (arm.namespace.clone(), arm.namespace.clone())
      };
      let data_local = |namespace: &str| -> Vec<LocalTrack> {
        pack
          .header
          .tracks
          .iter()
          .map(|spec| LocalTrack {
            namespace: namespace.to_string(),
            spec: spec.clone(),
          })
          .collect()
      };
      let data_remote = |namespace: &str| -> Vec<RemoteTrack> {
        pack
          .header
          .tracks
          .iter()
          .enumerate()
          .map(|(index, spec)| RemoteTrack {
            namespace: namespace.to_string(),
            name: spec.name.clone(),
            kind: RemoteKind::Data(index as u8),
            group_is_utt: spec.group == "utt",
            group_frames: spec.group_frames.max(1),
          })
          .collect()
      };
      let (local, remote) = match (tts, client) {
        (false, true) => (data_local(&down), vec![]),
        (false, false) => (vec![], data_remote(&down)),
        (true, false) => {
          let mut local = data_local(&down);
          local.push(LocalTrack {
            namespace: down.clone(),
            spec: special("ctl", 0, 0),
          });
          let remote = vec![RemoteTrack {
            namespace: up.clone(),
            name: "mic".to_string(),
            kind: RemoteKind::Mic,
            group_is_utt: false,
            group_frames: 1,
          }];
          (local, remote)
        }
        (true, true) => {
          let local = vec![LocalTrack {
            namespace: up.clone(),
            spec: special("mic", 1, MIC_DEADLINE_MS),
          }];
          let mut remote = data_remote(&down);
          remote.push(RemoteTrack {
            namespace: down.clone(),
            name: "ctl".to_string(),
            kind: RemoteKind::Ctl,
            group_is_utt: false,
            group_frames: 1,
          });
          (local, remote)
        }
      };
      let relay_url = resolve_relay_url(arm, &job.role, &job.mode)?;
      let carrier = MoqCarrier::connect(
        &relay_url,
        bind,
        &arm.cc,
        &arm.quic,
        &arm.moq_subscriber,
        local,
        remote,
        events,
        log,
        give_up_ns,
      )
      .await?;
      Ok(Carrier::Moq(Box::new(carrier)))
    }
    "ws" => {
      let carrier = if client {
        let peer: SocketAddr = arm.peer.parse().context("peer address")?;
        WsCarrier::connect(bind, peer, events, give_up_ns).await?
      } else {
        WsCarrier::accept(bind, events).await?
      };
      Ok(Carrier::Ws(Box::new(carrier)))
    }
    "webrtc" => {
      let signalling: SocketAddr = arm.peer.parse().context("signalling address")?;
      let mime = pack.header.rtp_mime.as_str();
      // The frames of the pack go from the client (uplink) or from the server (downlink).
      let inbound_is_mic = tts && !client;
      let ticks = rtp_ticks(pack.header.frame_us);
      let dynamic_rtp = arm.dynamic_rtp
        || !arm.switch_schedule.is_empty()
        || arm.adaptive.is_some()
        || arm.steering.is_some();
      let carrier = if client {
        RtcCarrier::offer(
          bind,
          signalling,
          mime,
          ticks,
          events,
          inbound_is_mic,
          dynamic_rtp,
          arm.xr_interval_ms,
          arm.nack.clone(),
          give_up_ns,
        )
        .await?
      } else {
        RtcCarrier::answer(
          bind,
          signalling,
          mime,
          ticks,
          events,
          inbound_is_mic,
          dynamic_rtp,
          arm.xr_interval_ms,
          arm.nack.clone(),
          give_up_ns,
        )
        .await?
      };
      Ok(Carrier::Rtc(Box::new(carrier)))
    }
    other => bail!("unknown carrier {other}"),
  }
}

const REGIME_CLEAN: u8 = 0;
const REGIME_RANDOM_LOSS: u8 = 1;
const REGIME_BURST_LOSS: u8 = 2;
const REGIME_BYTE_CAP: u8 = 3;
const REGIME_SHARED_PFIFO: u8 = 4;

struct LiveSteeringState {
  spec: SteeringSpec,
  regime: u8,
  /// 0 = base pack, 1.. = spec.modes[i - 1]
  active_mode: usize,
  windows_in_state: u32,
  pending_regime: Option<u8>,
  pending_count: u32,
  reprobing_from_cap: bool,
  cap_reprobe_clean_count: u32,
  reprobing_from_pfifo: bool,
  reprobe_countdown: u32,
  pfifo_reprobe_countdown: u32,
  clean_streak: u32,
  window_idx: u32,
  /// Post-switch settle countdown (skips fast-escape / reprobe evaluation while pre-switch packets drain).
  settle_remaining: u32,
  /// Pack index offset in `Run.alt_packs` where `spec.modes[0]` begins.
  alt_offset: usize,
}

impl LiveSteeringState {
  fn new(spec: SteeringSpec, alt_offset: usize) -> Self {
    let reprobe = spec.byte_cap_reprobe_windows;
    let pfifo_reprobe = spec.pfifo_reprobe_windows;
    Self {
      spec,
      regime: REGIME_CLEAN,
      active_mode: 0,
      windows_in_state: 0,
      pending_regime: None,
      pending_count: 0,
      reprobing_from_cap: false,
      cap_reprobe_clean_count: 0,
      reprobing_from_pfifo: false,
      reprobe_countdown: reprobe,
      pfifo_reprobe_countdown: pfifo_reprobe,
      clean_streak: 0,
      window_idx: 0,
      settle_remaining: 0,
      alt_offset,
    }
  }

  fn is_vbr_gated(&self) -> bool {
    self.spec.kind == "steering_webrtc_gated"
  }

  fn nominal_payload_kbps(&self) -> f64 {
    if self.active_mode == 0 {
      24.0
    } else {
      self
        .spec
        .modes
        .get(self.active_mode - 1)
        .map_or(24.0, |m| m.bitrate_bps as f64 / 1000.0)
    }
  }

  fn silence_threshold_kbps(&self) -> f64 {
    self.spec.vbr_silence_kbps.min(0.65 * self.nominal_payload_kbps())
  }

  fn mark_switched(&mut self, prev_mode: usize) -> bool {
    let switched = self.active_mode != prev_mode;
    if switched {
      self.settle_remaining = self.spec.post_switch_settle_windows;
    }
    switched
  }

  fn offered_kbps(&self) -> f64 {
    if self.active_mode == 0 {
      self.spec.base_offered_kbps
    } else {
      self
        .spec
        .modes
        .get(self.active_mode - 1)
        .map_or(self.spec.base_offered_kbps, |m| m.offered_kbps)
    }
  }

  fn mode_for_regime(&self, regime: u8) -> usize {
    match regime {
      REGIME_CLEAN | REGIME_RANDOM_LOSS => 0,
      REGIME_BYTE_CAP => 1.min(self.spec.modes.len()),
      REGIME_BURST_LOSS | REGIME_SHARED_PFIFO => 2.min(self.spec.modes.len()),
      _ => 0,
    }
  }

  fn mode_params(&self, mode_idx: usize, base_frame_ms: u32) -> (usize, u32, u32) {
    if mode_idx == 0 {
      (0, 24_000, base_frame_ms)
    } else {
      let m = &self.spec.modes[mode_idx - 1];
      (self.alt_offset + mode_idx, m.bitrate_bps, m.frame_ms)
    }
  }

  fn classify_instant(&self, queue_delay_ms: f64, loss_rate: f64, max_burst_ms: f64, offered_kbps: f64) -> (u8, bool) {
    let c = &self.spec;
    let congested = queue_delay_ms >= c.queue_inflation_ms;
    let low_rate_now = offered_kbps <= c.low_rate_threshold_kbps;
    let delivered_ratio = (1.0 - loss_rate).clamp(0.0, 1.0);

    if congested && low_rate_now && loss_rate >= c.pfifo_loss_confirm {
      return (REGIME_SHARED_PFIFO, true);
    }
    if self.regime == REGIME_SHARED_PFIFO && congested && loss_rate >= c.loss_enter {
      return (REGIME_SHARED_PFIFO, false);
    }
    if congested && (loss_rate >= c.loss_enter || delivered_ratio < 0.85 || (self.is_vbr_gated() && queue_delay_ms >= 70.0)) {
      return (REGIME_BYTE_CAP, false);
    }
    if !congested && max_burst_ms >= c.burst_enter_ms && loss_rate >= c.loss_enter {
      return (REGIME_BURST_LOSS, false);
    }
    if !congested && loss_rate >= c.loss_enter {
      return (REGIME_RANDOM_LOSS, false);
    }
    if self.regime == REGIME_BYTE_CAP && low_rate_now && !congested && loss_rate < c.loss_clear {
      return (REGIME_BYTE_CAP, false);
    }
    if queue_delay_ms < c.queue_clear_ms && loss_rate < c.loss_clear && max_burst_ms < 40.0 {
      return (REGIME_CLEAN, false);
    }
    (self.regime, false)
  }

  /// Observe one telemetry window; returns `(inferred_regime, new_mode_idx, switched)`.
  /// `sender_payload_kbps`: measured VBR sender payload bitrate during the recent window
  /// (`None` disables VBR silence gating, preserving exact Stage 6B 1 Hz behavior).
  fn observe(
    &mut self,
    queue_delay_ms: f64,
    loss_rate: f64,
    max_burst_ms: f64,
    rx_delivered_kbps: f64,
    sender_payload_kbps: Option<f64>,
  ) -> (u8, usize, bool) {
    self.window_idx += 1;
    let prev_mode = self.active_mode;
    let prev_regime = self.regime;
    let offered_kbps = self.offered_kbps();
    let delivered_kbps = (offered_kbps * (1.0 - loss_rate)).min(if rx_delivered_kbps > 0.1 {
      rx_delivered_kbps
    } else {
      offered_kbps * (1.0 - loss_rate)
    });

    if self.spec.kind == "gcc_naive" {
      let max_level = self.spec.modes.len();
      let congested = queue_delay_ms >= self.spec.queue_inflation_ms || loss_rate >= 0.08;
      let clean = queue_delay_ms < self.spec.queue_clear_ms && loss_rate < self.spec.loss_clear && max_burst_ms < 40.0;
      if congested {
        self.clean_streak = 0;
        if self.active_mode < max_level {
          self.active_mode += 1;
        }
      } else if clean {
        self.clean_streak += 1;
        if self.clean_streak >= self.spec.recovery_windows && self.active_mode > 0 {
          self.active_mode -= 1;
          self.clean_streak = 0;
        }
      } else {
        self.clean_streak = 0;
      }
      self.regime = if self.active_mode == 0 {
        REGIME_CLEAN
      } else {
        REGIME_BYTE_CAP
      };
      return (self.regime, self.active_mode, self.active_mode != prev_mode);
    }

    // Queue-drain bottleneck-aware steering (`steering_webrtc` or 5 Hz VBR-gated `steering_webrtc_gated`).
    let is_silence = self.is_vbr_gated()
      && sender_payload_kbps.is_some_and(|kbps| kbps < self.silence_threshold_kbps());

    // Wait for pre-switch in-flight packets to clear the bottleneck queue before evaluating probes.
    if self.settle_remaining > 0 {
      self.settle_remaining -= 1;
      return (self.regime, self.active_mode, false);
    }

    // During VBR silence pauses in gated mode: hold current regime and pause queue-drain probes,
    // preventing silence from triggering false BYTE_CAP -> CLEAN or PFIFO -> BYTE_CAP transitions.
    // Still allow immediate detection of active impairment (burst outage or persistent PFIFO queue+loss).
    if is_silence {
      let active_congested = queue_delay_ms >= self.spec.queue_inflation_ms && loss_rate >= self.spec.loss_enter;
      let active_burst = max_burst_ms >= self.spec.burst_enter_ms && loss_rate >= self.spec.loss_enter;
      if !active_congested && !active_burst {
        return (self.regime, self.active_mode, false);
      }
    }

    self.windows_in_state += 1;

    if self.reprobing_from_cap {
      if queue_delay_ms >= self.spec.queue_inflation_ms || loss_rate >= self.spec.loss_enter {
        self.reprobing_from_cap = false;
        self.cap_reprobe_clean_count = 0;
        self.regime = REGIME_BYTE_CAP;
        self.active_mode = self.mode_for_regime(self.regime);
        self.windows_in_state = 0;
        self.pending_regime = None;
        self.pending_count = 0;
        self.reprobe_countdown = self.spec.byte_cap_reprobe_windows;
        let sw = self.mark_switched(prev_mode);
        return (self.regime, self.active_mode, sw);
      }
      self.cap_reprobe_clean_count += 1;
      if self.cap_reprobe_clean_count < self.spec.cap_reprobe_eval_windows.max(1) {
        return (self.regime, self.active_mode, false);
      }
      self.reprobing_from_cap = false;
      self.cap_reprobe_clean_count = 0;
      self.regime = REGIME_CLEAN;
      self.active_mode = self.mode_for_regime(self.regime);
      self.windows_in_state = 0;
      self.pending_regime = None;
      self.pending_count = 0;
      let sw = self.mark_switched(prev_mode);
      return (self.regime, self.active_mode, sw);
    }

    if self.reprobing_from_pfifo {
      self.reprobing_from_pfifo = false;
      if queue_delay_ms < self.spec.queue_clear_ms && loss_rate < self.spec.loss_clear {
        self.regime = REGIME_BYTE_CAP;
        self.active_mode = self.mode_for_regime(self.regime);
        self.windows_in_state = 0;
        self.pending_regime = None;
        self.pending_count = 0;
        self.reprobe_countdown = self.spec.byte_cap_reprobe_windows;
        let sw = self.mark_switched(prev_mode);
        return (self.regime, self.active_mode, sw);
      }
      self.regime = REGIME_SHARED_PFIFO;
      self.active_mode = self.mode_for_regime(self.regime);
      self.windows_in_state = 0;
      self.pfifo_reprobe_countdown = self.spec.pfifo_reprobe_windows;
      let sw = self.mark_switched(prev_mode);
      return (self.regime, self.active_mode, sw);
    }

    let (candidate, pfifo_persists_low) = self.classify_instant(queue_delay_ms, loss_rate, max_burst_ms, offered_kbps);

    if self.regime == REGIME_SHARED_PFIFO && candidate == REGIME_SHARED_PFIFO {
      self.pfifo_reprobe_countdown = self.pfifo_reprobe_countdown.saturating_sub(1);
      let tight_cap = offered_kbps >= 48.0 && delivered_kbps <= 34.0 && loss_rate >= 0.35;
      if !is_silence && (tight_cap || self.pfifo_reprobe_countdown == 0) {
        self.reprobing_from_pfifo = true;
        self.active_mode = self.mode_for_regime(REGIME_BYTE_CAP);
        let sw = self.mark_switched(prev_mode);
        return (self.regime, self.active_mode, sw);
      }
    }

    if self.regime == REGIME_BYTE_CAP && candidate == REGIME_SHARED_PFIFO && pfifo_persists_low {
      self.regime = REGIME_SHARED_PFIFO;
      self.active_mode = self.mode_for_regime(self.regime);
      self.windows_in_state = 0;
      self.pending_regime = None;
      self.pending_count = 0;
      self.pfifo_reprobe_countdown = self.spec.pfifo_reprobe_windows;
      let sw = self.mark_switched(prev_mode);
      return (self.regime, self.active_mode, sw);
    }

    if self.regime == REGIME_BYTE_CAP && candidate == REGIME_BYTE_CAP {
      self.reprobe_countdown = self.reprobe_countdown.saturating_sub(1);
      if !is_silence && self.reprobe_countdown == 0 {
        self.reprobing_from_cap = true;
        self.cap_reprobe_clean_count = 0;
        self.active_mode = 0;
        let sw = self.mark_switched(prev_mode);
        return (self.regime, self.active_mode, sw);
      }
      self.pending_regime = None;
      self.pending_count = 0;
      return (self.regime, self.active_mode, false);
    }

    if candidate == self.regime {
      self.pending_regime = None;
      self.pending_count = 0;
      return (self.regime, self.active_mode, false);
    }

    if Some(candidate) == self.pending_regime {
      self.pending_count += 1;
    } else {
      self.pending_regime = Some(candidate);
      self.pending_count = 1;
    }

    let needed = if candidate == REGIME_CLEAN {
      if prev_regime == REGIME_BURST_LOSS {
        self.spec.burst_recovery_windows.unwrap_or(self.spec.recovery_windows)
      } else {
        self.spec.recovery_windows
      }
    } else if (candidate == REGIME_BYTE_CAP || candidate == REGIME_BURST_LOSS)
      && (prev_regime == REGIME_CLEAN || prev_regime == REGIME_RANDOM_LOSS)
    {
      1
    } else {
      self.spec.dwell_windows
    };

    let can_switch = self.pending_count >= needed && (self.windows_in_state >= self.spec.dwell_windows || needed == 1);
    if can_switch {
      self.regime = candidate;
      self.active_mode = self.mode_for_regime(self.regime);
      self.windows_in_state = 0;
      self.pending_regime = None;
      self.pending_count = 0;
      if self.regime == REGIME_BYTE_CAP {
        self.reprobe_countdown = self.spec.byte_cap_reprobe_windows;
      } else if self.regime == REGIME_SHARED_PFIFO {
        self.pfifo_reprobe_countdown = self.spec.pfifo_reprobe_windows;
      }
      let sw = self.mark_switched(prev_mode);
      return (self.regime, self.active_mode, sw);
    }

    (self.regime, self.active_mode, false)
  }
}

struct Run<'a> {
  job: &'a Job,
  pack: &'a Pack,
  log: Arc<EventLog>,
  carrier: Carrier,
  events: UnboundedReceiver<Inbound>,
  summary: &'a mut Summary,
  utt_of_seq: Vec<u16>,
  // Server of the downlink.
  cancelled: HashSet<u16>,
  sent_in_utt: HashMap<u16, u32>,
  // Client of the downlink.
  seen_utt: HashSet<u16>,
  mic_due: BinaryHeap<Reverse<(u64, u16, u32)>>,
  // Dynamic WebRTC adaptation (Stage 6B).
  arm: &'a ArmSpec,
  alt_packs: Vec<Pack>,
  active_pack: usize, // 0 = base pack, 1.. = alt_packs[i - 1]
  next_sched_idx: usize,
  rtp_clock: RtpClock,
  clean_rtcp_streak: u32,
  rtcp_low_active: bool,
  pending_rtcp_switch: Option<(usize, u32, u32, u16)>, // (pack_idx, bitrate_bps, frame_ms, regime_tag)
  steering: Option<LiveSteeringState>,
  /// Rolling sender payload history `(send_ns, payload_bytes)` for VBR speech activity gating.
  recent_sends: VecDeque<(u64, u32)>,
}

impl Run<'_> {
  fn record_sent_bytes(&mut self, send_ns: u64, bytes: u32) {
    self.recent_sends.push_back((send_ns, bytes));
    let keep_ns = 1_000_000_000u64;
    while let Some(&(t, _)) = self.recent_sends.front() {
      if send_ns.saturating_sub(t) > keep_ns {
        self.recent_sends.pop_front();
      } else {
        break;
      }
    }
  }

  fn recent_payload_kbps(&self, now_ns: u64, window_ms: u64) -> f64 {
    let win_ns = window_ms.max(200) * 1_000_000;
    let cutoff = now_ns.saturating_sub(win_ns);
    let mut sum_bytes: u64 = 0;
    for &(t, b) in self.recent_sends.iter().rev() {
      if t < cutoff {
        break;
      }
      sum_bytes += b as u64;
    }
    (sum_bytes as f64 * 8.0) / (win_ns as f64 / 1e9) / 1000.0
  }
  fn current_pack(&self) -> &Pack {
    if self.active_pack == 0 {
      self.pack
    } else {
      &self.alt_packs[self.active_pack - 1]
    }
  }

  fn is_dynamic_webrtc(&self) -> bool {
    self.arm.carrier == "webrtc"
      && (self.arm.dynamic_rtp
        || !self.arm.switch_schedule.is_empty()
        || self.arm.adaptive.is_some()
        || self.arm.steering.is_some())
  }

  async fn inbound(&mut self, event: Inbound) {
    match event {
      Inbound::Frame {
        track,
        utt,
        seq,
        size,
        crc,
        recv_ns,
        rtp_ts,
      } => {
        self.summary.received += 1;
        self.log.ev(kind::RECV, track, utt, seq, recv_ns, rtp_ts as u64, size, crc);
        if self.job.mode == "tts" && track == 0 {
          let utt = if utt != NO_UTT {
            utt
          } else {
            self.utt_of_seq.get(seq as usize).copied().unwrap_or(NO_UTT)
          };
          if utt != NO_UTT && self.seen_utt.insert(utt) {
            let bargein_ms = self.pack.header.utts.get(utt as usize).map_or(-1, |u| u.bargein_ms);
            if bargein_ms >= 0 {
              let first = recv_ns + bargein_ms as u64 * 1_000_000;
              for k in 0..MIC_FRAMES {
                self.mic_due.push(Reverse((first + k as u64 * MIC_FRAME_NS, utt, k)));
              }
            }
          }
        }
      }
      Inbound::Flush { utt, recv_ns } => self.log.ev(kind::FLUSH_RECV, 0, utt, 0, recv_ns, 0, 0, 0),
      Inbound::Reset { utt, recv_ns } => self.log.ev(kind::RESET_RECV, 0, utt, 0, recv_ns, 0, 0, 0),
      Inbound::Mic { utt, seq, recv_ns } => {
        self.log.ev(kind::MIC_RECV, 0, utt, seq, recv_ns, 0, 0, 0);
        if utt != NO_UTT && self.cancelled.insert(utt) {
          let sent = self.sent_in_utt.get(&utt).copied().unwrap_or(0);
          self.log.ev(kind::CANCEL, 0, utt, seq, now_ns(), recv_ns, sent, 0);
          self.summary.cancelled += 1;
          let _ = self.carrier.cancel(utt).await;
        }
      }
      Inbound::Rtcp { fraction_lost, .. } => {
        if let Some(policy) = &self.arm.adaptive {
          if !self.rtcp_low_active && fraction_lost >= policy.high_loss {
            self.rtcp_low_active = true;
            self.clean_rtcp_streak = 0;
            // alt_packs[0] holds the adaptive low-rate pack when adaptive is enabled
            let low_pack_idx = self.arm.switch_schedule.len() + 1;
            self.pending_rtcp_switch = Some((low_pack_idx, policy.low_bitrate_bps, policy.low_frame_ms, NO_UTT));
          } else if self.rtcp_low_active && fraction_lost <= policy.low_loss {
            self.clean_rtcp_streak += 1;
            if self.clean_rtcp_streak >= policy.recover_reports {
              self.rtcp_low_active = false;
              self.clean_rtcp_streak = 0;
              let base_ms = (self.pack.header.frame_us / 1000.0).round() as u32;
              self.pending_rtcp_switch = Some((0, 24_000, base_ms, NO_UTT));
            }
          } else if self.rtcp_low_active {
            self.clean_rtcp_streak = 0;
          }
        }
      }
      Inbound::XrTelemetry {
        loss_rate,
        queue_delay_ms,
        max_burst_ms,
        delivered_kbps,
        recv_ns,
      } => {
        let win_ms = self.arm.xr_interval_ms.max(400);
        let sender_kbps = self.recent_payload_kbps(recv_ns, win_ms);
        if let Some(ctrl) = &mut self.steering {
          let offered_kbps = ctrl.offered_kbps();
          let gated_input = if ctrl.is_vbr_gated() { Some(sender_kbps) } else { None };
          let (regime, new_mode, switched) =
            ctrl.observe(queue_delay_ms, loss_rate, max_burst_ms, delivered_kbps, gated_input);
          let q_x10 = (queue_delay_ms * 10.0).round().clamp(0.0, u32::MAX as f64) as u64;
          let loss_ppm = (loss_rate * 1_000_000.0).round().clamp(0.0, 1_000_000.0) as u64;
          let packed_t2 = (q_x10 << 32) | loss_ppm;
          let off_x10 = (offered_kbps * 10.0).round().clamp(0.0, u32::MAX as f64) as u32;
          let burst_u32 = max_burst_ms.round().clamp(0.0, u32::MAX as f64) as u32;
          self.log.ev(
            kind::TELEMETRY,
            regime,
            new_mode as u16,
            ctrl.window_idx,
            recv_ns,
            packed_t2,
            off_x10,
            burst_u32,
          );
          if switched {
            let base_ms = (self.pack.header.frame_us / 1000.0).round() as u32;
            let (pack_idx, bitrate_bps, frame_ms) = ctrl.mode_params(new_mode, base_ms);
            self.pending_rtcp_switch = Some((pack_idx, bitrate_bps, frame_ms, regime as u16));
          }
        }
      }
      Inbound::Nack { seqs, recv_ns } => {
        self.log.ev(kind::NACK_RECV, 0, NO_UTT, seqs.first().copied().unwrap_or(0) as u32, recv_ns, 0, seqs.len() as u32, 0);
        for seq_u16 in seqs {
          match self.carrier.retransmit_rtp(seq_u16, recv_ns).await {
            Ok(RtxResult::Sent {
              unwrapped_seq,
              first_send_ns,
              size,
              attempt,
            }) => {
              self.summary.rtx_sent += 1;
              self
                .log
                .ev(kind::RTX_SEND, 0, NO_UTT, unwrapped_seq, first_send_ns, now_ns(), size, attempt);
            }
            Ok(RtxResult::ExpiredDeadline) => {
              self.summary.rtx_expired += 1;
              self.log.ev(kind::RTX_EXPIRED, 0, NO_UTT, seq_u16 as u32, recv_ns, 0, 1, 0);
            }
            Ok(RtxResult::MaxRetries) => {
              self.summary.rtx_expired += 1;
              self.log.ev(kind::RTX_EXPIRED, 0, NO_UTT, seq_u16 as u32, recv_ns, 0, 2, 0);
            }
            Ok(RtxResult::NotFound) => {
              self.summary.rtx_expired += 1;
              self.log.ev(kind::RTX_EXPIRED, 0, NO_UTT, seq_u16 as u32, recv_ns, 0, 3, 0);
            }
            Ok(RtxResult::NoOp) | Err(_) => {}
          }
        }
      }
      Inbound::NackSent {
        first_seq,
        count,
        send_ns,
      } => {
        self.summary.nack_sent += 1;
        self
          .log
          .ev(kind::NACK_SEND, 0, NO_UTT, first_seq as u32, send_ns, 0, count, 0);
      }
    }
  }

  /// Sends the frames of the pack at their scheduled times (with optional dynamic WebRTC switching).
  async fn send_all(&mut self) {
    let start = self.job.start_at_ns;
    let dynamic = self.is_dynamic_webrtc();
    let mut failures_in_a_row = 0u32;
    let mut index = 0;
    loop {
      let rec_len = self.current_pack().recs.len();
      if index >= rec_len {
        break;
      }
      // Apply scheduled or RTCP-driven mid-session switches before sending the next frame.
      if dynamic {
        let cur_t_us = self.current_pack().recs[index].t_us;
        let mut switch_target: Option<(usize, u32, u32, u16)> = self.pending_rtcp_switch.take();
        if switch_target.is_none() && self.next_sched_idx < self.arm.switch_schedule.len() {
          let sp = &self.arm.switch_schedule[self.next_sched_idx];
          if cur_t_us >= sp.at_ms * 1000 {
            switch_target = Some((self.next_sched_idx + 1, sp.bitrate_bps, sp.frame_ms, NO_UTT));
            self.next_sched_idx += 1;
          }
        }
        if let Some((new_pack_idx, bitrate_bps, frame_ms, regime_tag)) = switch_target {
          if new_pack_idx != self.active_pack && new_pack_idx <= self.alt_packs.len() {
            self.active_pack = new_pack_idx;
            let new_frame_us = self.current_pack().header.frame_us;
            self.rtp_clock.set_frame_us(new_frame_us);
            self.carrier.set_rtp_ticks(rtp_ticks(new_frame_us));
            index = seek_pack_index(self.current_pack(), cur_t_us);
            let seq = self.rtp_clock.total_seq;
            self.log.ev(
              kind::MODE_SWITCH,
              new_pack_idx as u8,
              regime_tag,
              seq,
              now_ns(),
              cur_t_us,
              bitrate_bps,
              frame_ms,
            );
            continue;
          }
        }
      }
      let rec = self.current_pack().recs[index].clone();
      if self.cancelled.contains(&rec.utt) {
        self.log.ev(kind::SKIP, rec.track, rec.utt, rec.seq, now_ns(), 0, 0, 0);
        index += 1;
        continue;
      }
      let due = start + rec.t_us * 1000;
      if due + CLOSE_LEAD_NS > self.job.end_at_ns {
        break; // a run that is shorter than the pack
      }
      tokio::select! {
        biased;
        Some(event) = self.events.recv() => {
          self.inbound(event).await;
          continue;
        }
        _ = sleep_until_ns(due) => {}
      }
      let size = rec.payload.len() as u32;
      let (result, log_track, log_seq) = if dynamic {
        let (rtp_seq, total_seq, rtp_ts) = self.rtp_clock.step_at_t_us(rec.t_us);
        let res = self
          .carrier
          .send_frame_dynamic(rtp_seq, rtp_ts, rec.first_in_utt, rec.payload.clone())
          .await;
        (res, self.active_pack as u8, total_seq)
      } else {
        let res = self
          .carrier
          .send_frame(
            rec.track,
            rec.utt,
            rec.seq,
            rec.idx,
            rec.first_in_utt,
            rec.last_in_utt,
            rec.payload.clone(),
            due,
          )
          .await;
        (res, rec.track, rec.seq)
      };
      let crc = crate::util::crc32(&rec.payload);
      match result {
        Ok(()) => {
          let sent_at = now_ns();
          self.log.ev(kind::SEND, log_track, rec.utt, log_seq, due, sent_at, size, crc);
          self.record_sent_bytes(sent_at, size);
          self.summary.sent += 1;
          *self.sent_in_utt.entry(rec.utt).or_insert(0) += 1;
          failures_in_a_row = 0;
        }
        Err(error) => {
          self.log.ev(kind::SEND_FAIL, log_track, rec.utt, log_seq, due, now_ns(), size, crc);
          self.summary.send_failed += 1;
          failures_in_a_row += 1;
          if failures_in_a_row == 200 {
            self.summary.error = Some(format!("200 failed sends in a row: {error:#}"));
            return;
          }
        }
      }
      index += 1;
    }
  }

  /// Records what arrives until `end_ns`, and sends the user speech frames that are due.
  async fn receive_until(&mut self, end_ns: u64) {
    loop {
      let next_mic = self.mic_due.peek().map(|Reverse((due, _, _))| *due);
      tokio::select! {
        biased;
        _ = sleep_until_ns(end_ns) => break,
        _ = sleep_until_ns(next_mic.unwrap_or(u64::MAX)), if next_mic.is_some() => {
          if let Some(Reverse((_, utt, k))) = self.mic_due.pop() {
            if k == 0 && self.arm.moq_subscriber.stop_sending_on_cancel {
              self.carrier.stop_utt(utt);
            }
            let result = self.carrier.send_mic(utt, k).await;
            self.log.ev(kind::MIC_SEND, 0, utt, k, now_ns(), 0, result.is_err() as u32, 0);
          }
        }
        event = self.events.recv() => match event {
          Some(event) => self.inbound(event).await,
          None => {
            sleep_until_ns(end_ns).await;
            break;
          }
        },
      }
    }
  }
}

pub async fn run_arm(job: &Job, arm: &ArmSpec) -> Summary {
  let mut summary = Summary {
    arm: arm.name.clone(),
    role: job.role.clone(),
    ..Default::default()
  };
  if let Err(error) = run(job, arm, &mut summary).await {
    summary.error = Some(format!("{error:#}"));
  }
  summary
}

async fn run(job: &Job, arm: &ArmSpec, summary: &mut Summary) -> Result<()> {
  let pack = Pack::load(&arm.pack)?;
  let log = Arc::new(EventLog::create(&format!("{}/{}.{}.evt", job.out_dir, arm.name, job.role))?);
  let (tx, rx) = unbounded_channel();
  let carrier = match open_carrier(job, arm, &pack, tx, log.clone()).await {
    Ok(carrier) => carrier,
    Err(error) => {
      log.flush();
      return Err(error);
    }
  };
  summary.ready_ns = now_ns();
  log.ev(kind::READY, 0, 0, 0, summary.ready_ns, job.start_at_ns, 0, 0);

  let sends_pack = (job.role == "client") != (job.mode == "tts");
  let mut alt_packs = Vec::new();
  let mut steering_state = None;
  if sends_pack && arm.carrier == "webrtc" {
    for sp in &arm.switch_schedule {
      alt_packs.push(Pack::load(&sp.pack)?);
    }
    if let Some(policy) = &arm.adaptive {
      alt_packs.push(Pack::load(&policy.low_pack)?);
    }
    if let Some(steering) = &arm.steering {
      let alt_offset = alt_packs.len();
      for mode in &steering.modes {
        alt_packs.push(Pack::load(&mode.pack)?);
      }
      steering_state = Some(LiveSteeringState::new(steering.clone(), alt_offset));
    }
  }
  let rtp_clock = RtpClock::new(pack.header.frame_us);
  let utt_of_seq = pack.utt_of_seq();
  let mut run = Run {
    job,
    pack: &pack,
    log: log.clone(),
    carrier,
    events: rx,
    summary,
    utt_of_seq,
    cancelled: HashSet::new(),
    sent_in_utt: HashMap::new(),
    seen_utt: HashSet::new(),
    mic_due: BinaryHeap::new(),
    arm,
    alt_packs,
    active_pack: 0,
    next_sched_idx: 0,
    rtp_clock,
    clean_rtcp_streak: 0,
    rtcp_low_active: false,
    pending_rtcp_switch: None,
    steering: steering_state,
    recent_sends: VecDeque::new(),
  };
  if sends_pack {
    run.send_all().await;
    run.receive_until(job.end_at_ns.saturating_sub(CLOSE_LEAD_NS)).await;
  } else {
    run.receive_until(job.end_at_ns).await;
  }
  let Run { carrier, .. } = run;
  carrier.close().await;
  log.flush();
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::util::SteeringModePack;

  fn steering_spec(kind: &str) -> SteeringSpec {
    let json = if kind == "gcc_naive" {
      r#"{
        "kind": "gcc_naive",
        "modes": [
          {"name": "12k_40ms", "pack": "p40.vbp", "bitrate_bps": 12000, "frame_ms": 40, "offered_kbps": 22.3},
          {"name": "16k_60ms", "pack": "p60.vbp", "bitrate_bps": 16000, "frame_ms": 60, "offered_kbps": 21.6}
        ]
      }"#
    } else {
      r#"{
        "kind": "steering_webrtc",
        "modes": [
          {"name": "16k_60ms", "pack": "p60.vbp", "bitrate_bps": 16000, "frame_ms": 60, "offered_kbps": 21.6},
          {"name": "48k_dred", "pack": "pdred.vbp", "bitrate_bps": 48000, "frame_ms": 20, "offered_kbps": 63.5}
        ]
      }"#
    };
    let s: SteeringSpec = serde_json::from_str(json).unwrap();
    let _ = SteeringModePack {
      name: String::new(),
      pack: String::new(),
      bitrate_bps: 0,
      frame_ms: 20,
      offered_kbps: 0.0,
    };
    s
  }

  #[test]
  fn steering_distinguishes_byte_cap_from_shared_pfifo() {
    let mut ctrl = LiveSteeringState::new(steering_spec("steering_webrtc"), 0);
    // Clean start
    let (reg, mode, sw) = ctrl.observe(1.0, 0.0, 0.0, 43.6, None);
    assert_eq!((reg, mode, sw), (REGIME_CLEAN, 0, false));
    // Congestion hits: hypothesizes BYTE_CAP -> steps down to 16k/60ms (mode 1)
    let (reg, mode, sw) = ctrl.observe(120.0, 0.25, 40.0, 32.0, None);
    assert_eq!((reg, mode, sw), (REGIME_BYTE_CAP, 1, true));
    // Queue persists at 16k/60ms -> fast-escape confirms SHARED_PFIFO -> switches to DRED (mode 2)
    let (reg, mode, sw) = ctrl.observe(140.0, 0.25, 60.0, 16.0, None);
    assert_eq!((reg, mode, sw), (REGIME_SHARED_PFIFO, 2, true));
    // Tight cap signature while in DRED -> downward probe to 16k/60ms (mode 1)
    let (reg, mode, sw) = ctrl.observe(130.0, 0.48, 40.0, 32.0, None);
    assert_eq!((reg, mode, sw), (REGIME_SHARED_PFIFO, 1, true));
    // Queue drains at 16k/60ms -> confirms BYTE_CAP (mode 1)
    let (reg, mode, sw) = ctrl.observe(2.0, 0.0, 0.0, 21.6, None);
    assert_eq!((reg, mode, sw), (REGIME_BYTE_CAP, 1, false));
  }

  #[test]
  fn gcc_naive_steps_down_blindly_on_congestion() {
    let mut ctrl = LiveSteeringState::new(steering_spec("gcc_naive"), 0);
    let (_, m1, sw1) = ctrl.observe(130.0, 0.25, 60.0, 32.0, None);
    assert_eq!((m1, sw1), (1, true));
    let (_, m2, sw2) = ctrl.observe(140.0, 0.25, 60.0, 16.0, None);
    assert_eq!((m2, sw2), (2, true));
    // Stays trapped at 16k/60ms under shared pfifo
    let (_, m3, sw3) = ctrl.observe(140.0, 0.25, 60.0, 16.0, None);
    assert_eq!((m3, sw3), (2, false));
  }

  #[test]
  fn vbr_gated_steering_ignores_silence_and_settles_post_switch() {
    let spec: SteeringSpec = serde_json::from_str(
      r#"{
        "kind": "steering_webrtc_gated",
        "vbr_silence_kbps": 14.0,
        "post_switch_settle_windows": 1,
        "byte_cap_reprobe_windows": 3,
        "modes": [
          {"name": "16k_60ms", "pack": "p60.vbp", "bitrate_bps": 16000, "frame_ms": 60, "offered_kbps": 21.6},
          {"name": "48k_dred", "pack": "pdred.vbp", "bitrate_bps": 48000, "frame_ms": 20, "offered_kbps": 63.5}
        ]
      }"#,
    )
    .unwrap();
    let mut ctrl = LiveSteeringState::new(spec, 0);
    // Congestion during active speech (24 kbps payload) -> switches to BYTE_CAP (mode 1)
    let (reg, mode, sw) = ctrl.observe(120.0, 0.25, 40.0, 32.0, Some(24.0));
    assert_eq!((reg, mode, sw), (REGIME_BYTE_CAP, 1, true));
    // First 200 ms window right after switch still sees stale queue -> settle guard prevents false PFIFO!
    let (reg, mode, sw) = ctrl.observe(110.0, 0.20, 40.0, 21.0, Some(15.0));
    assert_eq!((reg, mode, sw), (REGIME_BYTE_CAP, 1, false));
    // Queue drains during active speech at 16k/60ms -> stays BYTE_CAP
    let (reg, mode, sw) = ctrl.observe(2.0, 0.0, 0.0, 21.6, Some(15.0));
    assert_eq!((reg, mode, sw), (REGIME_BYTE_CAP, 1, false));
    // VBR silence pauses (3 kbps payload) -> reprobe countdown is NOT exhausted and never flips to CLEAN!
    for _ in 0..10 {
      let (reg, mode, sw) = ctrl.observe(1.0, 0.0, 0.0, 8.0, Some(3.0));
      assert_eq!((reg, mode, sw), (REGIME_BYTE_CAP, 1, false));
    }
  }
}

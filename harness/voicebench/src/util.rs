//! Clock, event log, payload pack, and job description.
//!
//! All times are nanoseconds of `CLOCK_REALTIME`. The two endpoints of a run are on one
//! host (network namespaces), thus one kernel clock gives the send time and the receive
//! time of each frame.

use anyhow::{Context, Result, bail};
use bytes::Bytes;
use serde::Deserialize;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::sync::Mutex;
use std::time::Duration;

pub fn now_ns() -> u64 {
  let mut ts = libc::timespec {
    tv_sec: 0,
    tv_nsec: 0,
  };
  // SAFETY: `ts` is a valid timespec, and CLOCK_REALTIME is always available.
  unsafe { libc::clock_gettime(libc::CLOCK_REALTIME, &mut ts) };
  ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

pub async fn sleep_until_ns(target: u64) {
  let now = now_ns();
  if target > now {
    tokio::time::sleep(Duration::from_nanos(target - now)).await;
  }
}

/// Record kinds of the event log.
pub mod kind {
  /// Sender: one frame given to the carrier. t1 = scheduled time, t2 = time after the write.
  pub const SEND: u8 = 1;
  /// Receiver: one complete frame. t1 = receive time, a = payload bytes, b = CRC-32.
  pub const RECV: u8 = 2;
  /// MOQT publisher: end of one stream. t1 = time, a = 0 acknowledged, 1 reset at the
  /// deadline, 2 write error, 3 stopped by the peer.
  pub const STREAM_DONE: u8 = 3;
  /// Downlink client: flush message received for an utterance.
  pub const FLUSH_RECV: u8 = 4;
  /// Downlink client: the stream of an utterance was reset by the sender.
  pub const RESET_RECV: u8 = 5;
  /// Downlink client: one frame of user speech (the barge-in) sent.
  pub const MIC_SEND: u8 = 6;
  /// Downlink server: one frame of user speech received.
  pub const MIC_RECV: u8 = 7;
  /// Downlink server: the utterance is cancelled. a = frames of the utterance sent before.
  pub const CANCEL: u8 = 8;
  /// Downlink server: one frame not sent because its utterance is cancelled.
  pub const SKIP: u8 = 9;
  /// The carrier is connected and all tracks are set up. t1 = time.
  pub const READY: u8 = 10;
  /// Sender: the carrier refused one frame. a = payload bytes.
  pub const SEND_FAIL: u8 = 12;
  /// Dynamic sender: mid-session bitrate/packet-duration switch. a = bitrate_bps, b = frame_ms.
  pub const MODE_SWITCH: u8 = 13;
  /// Dynamic sender: closed-loop RTCP XR telemetry & controller state snapshot.
  pub const TELEMETRY: u8 = 14;
  /// WebRTC NACK receiver: sent RFC 4585 RTCP NACK. seq = first seq, a = packet count.
  pub const NACK_SEND: u8 = 15;
  /// WebRTC NACK sender: received RFC 4585 RTCP NACK. a = requested packet count.
  pub const NACK_RECV: u8 = 16;
  /// WebRTC NACK sender: retransmitted RTP packet. t1 = first send ns, t2 = rtx ns, a = bytes, b = attempt.
  pub const RTX_SEND: u8 = 17;
  /// WebRTC NACK sender: suppressed RTX (a: 1 = deadline expired, 2 = max retries, 3 = evicted/not found).
  pub const RTX_EXPIRED: u8 = 18;
}

/// Fixed records of 32 bytes: kind u8, track u8, utt u16, seq u32, t1 u64, t2 u64, a u32, b u32
/// (little endian).
pub struct EventLog {
  writer: Mutex<BufWriter<File>>,
}

impl EventLog {
  pub fn create(path: &str) -> Result<Self> {
    let file = File::create(path).with_context(|| format!("create {path}"))?;
    Ok(Self {
      writer: Mutex::new(BufWriter::with_capacity(1 << 16, file)),
    })
  }

  #[allow(clippy::too_many_arguments)]
  pub fn ev(&self, kind: u8, track: u8, utt: u16, seq: u32, t1: u64, t2: u64, a: u32, b: u32) {
    let mut record = [0u8; 32];
    record[0] = kind;
    record[1] = track;
    record[2..4].copy_from_slice(&utt.to_le_bytes());
    record[4..8].copy_from_slice(&seq.to_le_bytes());
    record[8..16].copy_from_slice(&t1.to_le_bytes());
    record[16..24].copy_from_slice(&t2.to_le_bytes());
    record[24..28].copy_from_slice(&a.to_le_bytes());
    record[28..32].copy_from_slice(&b.to_le_bytes());
    let _ = self.writer.lock().expect("log lock").write_all(&record);
  }

  pub fn flush(&self) {
    let _ = self.writer.lock().expect("log lock").flush();
  }
}

pub const NO_UTT: u16 = 0xFFFF;

#[derive(Debug, Clone, Deserialize)]
pub struct TrackSpec {
  pub name: String,
  /// MOQT publisher priority (0 is the highest).
  #[serde(default = "default_priority")]
  pub priority: u8,
  /// `stream`: one QUIC stream for each group. `datagram`: one QUIC datagram for each frame.
  #[serde(default = "default_delivery")]
  pub delivery: String,
  /// Largest age of a frame of a `stream` track. The publisher resets the stream of a
  /// frame that is not acknowledged at this age. 0 = no limit.
  #[serde(default)]
  pub deadline_ms: u64,
  /// `frame`: each frame is one group. `utt`: each utterance is one group and each frame
  /// is one object of it.
  #[serde(default = "default_group")]
  pub group: String,
  /// Frames in one group of a `stream` track with `group = frame`. 1: each frame is one
  /// group on its own stream. K > 1: K frames in sequence are one group on one stream
  /// (`group_object`); the deadline counts from the first frame of the stream.
  #[serde(default = "default_group_frames")]
  pub group_frames: usize,
}

fn default_priority() -> u8 {
  128
}
fn default_delivery() -> String {
  "stream".to_string()
}
fn default_group() -> String {
  "frame".to_string()
}
fn default_group_frames() -> usize {
  1
}

/// MOQT (group ID, object ID) of frame `seq` of a track with `group_frames` frames in each group.
pub fn group_object(seq: u32, group_frames: usize) -> (u64, u64) {
  let frames = group_frames.max(1) as u64;
  (seq as u64 / frames, seq as u64 % frames)
}

/// Frame number of a received object: the inverse of `group_object`.
pub fn seq_of(group: u64, object: u64, group_frames: usize) -> u32 {
  (group * group_frames.max(1) as u64 + object) as u32
}

/// RTP timestamp ticks (48 kHz clock) of one frame of `frame_us` microseconds.
pub fn rtp_ticks(frame_us: f64) -> u32 {
  ((frame_us * 48.0 / 1000.0).round() as u32).max(1)
}

#[derive(Debug, Clone, Deserialize)]
pub struct UttSpec {
  /// Time of the barge-in after the first frame of the utterance arrives at the client.
  /// Negative: no barge-in.
  #[serde(default = "no_bargein")]
  pub bargein_ms: i64,
}

fn no_bargein() -> i64 {
  -1
}

#[derive(Debug, Clone, Deserialize)]
pub struct PackHeader {
  pub tracks: Vec<TrackSpec>,
  #[serde(default)]
  pub utts: Vec<UttSpec>,
  /// RTP payload format of the WebRTC carrier: `audio/opus` or `audio/red`.
  #[serde(default = "default_mime")]
  pub rtp_mime: String,
  /// Time of one frame of the pack in microseconds (the packet time of an Opus pack).
  #[serde(default = "default_frame_us")]
  pub frame_us: f64,
}

fn default_mime() -> String {
  "audio/opus".to_string()
}
fn default_frame_us() -> f64 {
  20_000.0
}

#[derive(Debug, Clone)]
pub struct Rec {
  pub track: u8,
  pub utt: u16,
  /// Number of the frame in its track, for the full session.
  pub seq: u32,
  /// Number of the frame in its utterance (and track).
  pub idx: u32,
  pub first_in_utt: bool,
  pub last_in_utt: bool,
  /// Scheduled send time after the start of the session.
  pub t_us: u64,
  pub payload: Bytes,
}

pub struct Pack {
  pub header: PackHeader,
  pub recs: Vec<Rec>,
}

impl Pack {
  /// File format: `VBP1`, u32 length of the JSON header, the header, then records of
  /// track u8, flags u8, utt u16, seq u32, t_us u64, len u32, payload (little endian).
  pub fn load(path: &str) -> Result<Self> {
    let mut data = Vec::new();
    File::open(path)
      .with_context(|| format!("open {path}"))?
      .read_to_end(&mut data)?;
    if data.len() < 8 || &data[..4] != b"VBP1" {
      bail!("{path} is not a payload pack");
    }
    let header_len = u32::from_le_bytes(data[4..8].try_into()?) as usize;
    let header: PackHeader = serde_json::from_slice(&data[8..8 + header_len]).context("pack header")?;
    let data = Bytes::from(data);
    let mut at = 8 + header_len;
    let mut recs: Vec<Rec> = Vec::new();
    while at + 20 <= data.len() {
      let track = data[at];
      let utt = u16::from_le_bytes(data[at + 2..at + 4].try_into()?);
      let seq = u32::from_le_bytes(data[at + 4..at + 8].try_into()?);
      let t_us = u64::from_le_bytes(data[at + 8..at + 16].try_into()?);
      let len = u32::from_le_bytes(data[at + 16..at + 20].try_into()?) as usize;
      at += 20;
      if at + len > data.len() {
        bail!("{path}: record past the end of the file");
      }
      recs.push(Rec {
        track,
        utt,
        seq,
        idx: 0,
        first_in_utt: false,
        last_in_utt: false,
        t_us,
        payload: data.slice(at..at + len),
      });
      at += len;
    }
    // Index of each frame in its utterance, for each track.
    let tracks = header.tracks.len().max(1);
    let mut last: Vec<Option<usize>> = vec![None; tracks];
    for i in 0..recs.len() {
      let track = recs[i].track as usize;
      if track >= tracks {
        bail!("{path}: record for track {track}, but the header has {tracks} tracks");
      }
      match last[track] {
        Some(p) if recs[p].utt == recs[i].utt => recs[i].idx = recs[p].idx + 1,
        Some(p) => {
          recs[p].last_in_utt = true;
          recs[i].first_in_utt = true;
        }
        None => recs[i].first_in_utt = true,
      }
      last[track] = Some(i);
    }
    for p in last.into_iter().flatten() {
      recs[p].last_in_utt = true;
    }
    Ok(Self { header, recs })
  }

  /// Utterance of each frame of track 0, by frame number.
  pub fn utt_of_seq(&self) -> Vec<u16> {
    let mut out = Vec::new();
    for rec in self.recs.iter().filter(|r| r.track == 0) {
      let seq = rec.seq as usize;
      if out.len() <= seq {
        out.resize(seq + 1, NO_UTT);
      }
      out[seq] = rec.utt;
    }
    out
  }
}

/// Scheduled mid-session codec/packet-duration switch point (Stage 6B live dynamic WebRTC).
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct DynamicSwitchPoint {
  /// Elapsed time from `start_at_ns` in milliseconds when the switch activates.
  pub at_ms: u64,
  /// Path to the pre-encoded payload pack for the target operating mode.
  pub pack: String,
  /// Nominal codec bitrate in bits/s (logged in `MODE_SWITCH`).
  pub bitrate_bps: u32,
  /// Packet duration in milliseconds (20, 40, or 60).
  pub frame_ms: u32,
  #[serde(default)]
  pub label: String,
}

/// RTCP-feedback-driven closed-loop WebRTC switching rule (Stage 6B).
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct AdaptivePolicySpec {
  /// Path to the low-rate / longer-packet pack used when congestion triggers.
  pub low_pack: String,
  pub low_bitrate_bps: u32,
  pub low_frame_ms: u32,
  /// Fraction lost (0.0..1.0) threshold to step down.
  #[serde(default = "default_high_loss")]
  pub high_loss: f64,
  /// Fraction lost threshold below which clean recovery windows are counted.
  #[serde(default = "default_low_loss")]
  pub low_loss: f64,
  /// Consecutive clean RTCP reports required before stepping back up (hysteresis).
  #[serde(default = "default_recover_reports")]
  pub recover_reports: u32,
}

fn default_high_loss() -> f64 {
  0.08
}
fn default_low_loss() -> f64 {
  0.02
}
fn default_recover_reports() -> u32 {
  3
}

/// One selectable operating mode (pre-encoded payload pack) for closed-loop dynamic WebRTC steering.
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct SteeringModePack {
  pub name: String,
  pub pack: String,
  pub bitrate_bps: u32,
  pub frame_ms: u32,
  /// Nominal wire offered rate (kbit/s) for bottleneck queue-drain classification.
  pub offered_kbps: f64,
}

/// Bounded RTP NACK/RTX retransmission policy for WebRTC (RFC 4585).
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct NackSpec {
  /// Maximum age (ms) after first send / expected arrival within which NACK/RTX is permitted.
  pub deadline_ms: u64,
  /// Maximum retransmission attempts per lost RTP packet.
  #[serde(default = "default_nack_max_retries")]
  pub max_retries: u32,
  /// Minimum interval (ms) between consecutive NACK requests for the same sequence number.
  #[serde(default = "default_nack_retry_interval_ms")]
  pub retry_interval_ms: u64,
}

fn default_nack_max_retries() -> u32 {
  6
}
fn default_nack_retry_interval_ms() -> u64 {
  75
}
fn default_xr_interval_ms() -> u64 {
  1000
}
fn default_vbr_silence_kbps() -> f64 {
  14.0
}

fn default_sub_priority() -> u8 {
  128
}
fn default_group_order() -> String {
  "ascending".to_string()
}
fn default_location_filter() -> String {
  "next_object".to_string()
}

/// Configurable MOQT subscriber parameters (defaults match historical voicebench baselines).
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct MoqSubscriberSpec {
  /// MOQT `SubscriberPriority` wire parameter (0 = highest, 128 = default).
  #[serde(default = "default_sub_priority")]
  pub subscriber_priority: u8,
  /// MOQT `GroupOrder`: `"ascending"` (default) or `"descending"`.
  #[serde(default = "default_group_order")]
  pub group_order: String,
  /// MOQT `LocationFilter`: `"next_object"` (default), `"none"`, `"latest_group"`, or `"current_group"`.
  #[serde(default = "default_location_filter")]
  pub location_filter: String,
  /// Optional MOQT `ObjectDeliveryTimeout` wire parameter on `SUBSCRIBE` (milliseconds).
  #[serde(default)]
  pub delivery_timeout_ms: Option<u64>,
  /// Optional receiver-side deadline (ms) after stream open to send QUIC `STOP_SENDING`.
  #[serde(default)]
  pub stop_sending_after_ms: Option<u64>,
  /// When true, downlink subscriber immediately sends QUIC `STOP_SENDING` on open utterance
  /// streams upon local barge-in trigger (in addition to sending uplink `mic` frames).
  #[serde(default)]
  pub stop_sending_on_cancel: bool,
}

impl Default for MoqSubscriberSpec {
  fn default() -> Self {
    Self {
      subscriber_priority: default_sub_priority(),
      group_order: default_group_order(),
      location_filter: default_location_filter(),
      delivery_timeout_ms: None,
      stop_sending_after_ms: None,
      stop_sending_on_cancel: false,
    }
  }
}

fn default_max_uni_streams() -> u32 {
  100_000
}
fn default_max_bidi_streams() -> u32 {
  1_000
}
fn default_keep_alive_ms() -> u64 {
  2_000
}
fn default_max_idle_timeout_ms() -> u64 {
  30_000
}

/// Configurable QUIC (`quinn`) transport parameters for MOQT publisher and subscriber endpoints.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct QuicSpec {
  #[serde(default = "default_max_uni_streams")]
  pub max_concurrent_uni_streams: u32,
  #[serde(default = "default_max_bidi_streams")]
  pub max_concurrent_bidi_streams: u32,
  #[serde(default = "default_keep_alive_ms")]
  pub keep_alive_ms: u64,
  #[serde(default = "default_max_idle_timeout_ms")]
  pub max_idle_timeout_ms: u64,
  /// Optional initial RTT estimate in ms (None uses Quinn default 333 ms).
  #[serde(default)]
  pub initial_rtt_ms: Option<u64>,
  /// Optional QUIC datagram receive buffer size in bytes (None uses Quinn default).
  #[serde(default)]
  pub datagram_receive_buffer_size: Option<usize>,
  /// Optional QUIC datagram send buffer size in bytes (None uses Quinn default 1 MiB).
  #[serde(default)]
  pub datagram_send_buffer_size: Option<usize>,
}

impl Default for QuicSpec {
  fn default() -> Self {
    Self {
      max_concurrent_uni_streams: default_max_uni_streams(),
      max_concurrent_bidi_streams: default_max_bidi_streams(),
      keep_alive_ms: default_keep_alive_ms(),
      max_idle_timeout_ms: default_max_idle_timeout_ms(),
      initial_rtt_ms: None,
      datagram_receive_buffer_size: None,
      datagram_send_buffer_size: None,
    }
  }
}

/// Closed-loop RTCP XR-driven WebRTC controller configuration (Stage 6B / Stage 8 S2b).
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct SteeringSpec {
  /// `"gcc_naive"` (queue-blind 24k/20ms -> 12k/40ms -> 16k/60ms),
  /// `"steering_webrtc"` (Stage 6B 1 Hz queue-drain controller), or
  /// `"steering_webrtc_gated"` (Stage 8 S2b 5 Hz VBR-silence-gated controller).
  pub kind: String,
  /// Alternate packs indexed 1..=modes.len() (index 0 is `ArmSpec.pack`).
  /// For `gcc_naive`: [12k_40ms, 16k_60ms].
  /// For `steering_webrtc` / `steering_webrtc_gated`: [16k_60ms (byte_cap), 48k_20ms_dred (burst/pfifo)].
  pub modes: Vec<SteeringModePack>,
  #[serde(default = "default_base_offered_kbps")]
  pub base_offered_kbps: f64,
  #[serde(default = "default_queue_inflation_ms")]
  pub queue_inflation_ms: f64,
  #[serde(default = "default_queue_clear_ms")]
  pub queue_clear_ms: f64,
  #[serde(default = "default_loss_enter")]
  pub loss_enter: f64,
  #[serde(default = "default_loss_clear")]
  pub loss_clear: f64,
  #[serde(default = "default_burst_enter_ms")]
  pub burst_enter_ms: f64,
  #[serde(default = "default_low_rate_threshold_kbps")]
  pub low_rate_threshold_kbps: f64,
  #[serde(default = "default_pfifo_loss_confirm")]
  pub pfifo_loss_confirm: f64,
  #[serde(default = "default_dwell_windows")]
  pub dwell_windows: u32,
  #[serde(default = "default_recover_reports")]
  pub recovery_windows: u32,
  #[serde(default = "default_byte_cap_reprobe")]
  pub byte_cap_reprobe_windows: u32,
  #[serde(default = "default_pfifo_reprobe")]
  pub pfifo_reprobe_windows: u32,
  /// VBR active-speech payload bitrate threshold (kbit/s) below which queue-drain probes are gated.
  #[serde(default = "default_vbr_silence_kbps")]
  pub vbr_silence_kbps: f64,
  /// Post-switch settle windows (e.g., 1 window at 200 ms cadence) so pre-switch packets drain first.
  #[serde(default)]
  pub post_switch_settle_windows: u32,
  /// Optional longer recovery window count when leaving BURST_LOSS (prevents flapping between bursts).
  #[serde(default)]
  pub burst_recovery_windows: Option<u32>,
  /// Number of active-speech windows to hold an upward BYTE_CAP reprobe so the TBF burst bucket drains (default 1; 6 at 200 ms).
  #[serde(default = "default_cap_reprobe_eval")]
  pub cap_reprobe_eval_windows: u32,
}

fn default_cap_reprobe_eval() -> u32 {
  1
}

fn default_base_offered_kbps() -> f64 {
  43.6
}
fn default_queue_inflation_ms() -> f64 {
  45.0
}
fn default_queue_clear_ms() -> f64 {
  25.0
}
fn default_loss_enter() -> f64 {
  0.04
}
fn default_loss_clear() -> f64 {
  0.02
}
fn default_burst_enter_ms() -> f64 {
  80.0
}
fn default_low_rate_threshold_kbps() -> f64 {
  28.0
}
fn default_pfifo_loss_confirm() -> f64 {
  0.08
}
fn default_dwell_windows() -> u32 {
  2
}
fn default_byte_cap_reprobe() -> u32 {
  12
}
fn default_pfifo_reprobe() -> u32 {
  8
}

#[derive(Debug, Clone, Deserialize)]
pub struct ArmSpec {
  pub name: String,
  /// `ws`, `webrtc`, or `moq`.
  pub carrier: String,
  pub pack: String,
  /// Local address of this endpoint. The client port identifies the arm in the packet counters.
  pub bind: String,
  /// WebSocket: address of the server. WebRTC: address of the signalling server (TCP).
  #[serde(default)]
  pub peer: String,
  /// MOQT: URL of the relay for this endpoint, `moqt://address:port/path`.
  #[serde(default)]
  pub relay: String,
  /// MOQT multi-hop relay chain (`[relay1, relay2, ...]`). When non-empty, publisher binds
  /// to `relay_chain[0]` and subscriber binds to `relay_chain[last]`.
  #[serde(default)]
  pub relay_chain: Vec<String>,
  /// MOQT: track namespace of the arm.
  #[serde(default)]
  pub namespace: String,
  /// MOQT: congestion controller of this endpoint, `bbr` or `cubic`.
  #[serde(default = "default_cc")]
  pub cc: String,
  /// Optional mid-session dynamic WebRTC bitrate/ptime switch schedule.
  #[serde(default)]
  pub switch_schedule: Vec<DynamicSwitchPoint>,
  /// Optional RTCP-feedback-driven adaptive switching policy.
  #[serde(default)]
  pub adaptive: Option<AdaptivePolicySpec>,
  /// Optional Stage 6B closed-loop RTCP XR steering policy (`gcc_naive` or `steering_webrtc`).
  #[serde(default)]
  pub steering: Option<SteeringSpec>,
  /// Enable unwrapped monotonic RTP sequence tracking and RFC 3611 RTCP XR VoIP Metrics
  /// feedback on this WebRTC endpoint (set on both client and server for dynamic arms).
  #[serde(default)]
  pub dynamic_rtp: bool,
  /// RTCP XR VoIP Metrics feedback interval in milliseconds (default 1000 ms; 200 ms for 5 Hz steering).
  #[serde(default = "default_xr_interval_ms")]
  pub xr_interval_ms: u64,
  /// Optional bounded RFC 4585 RTP NACK/RTX retransmission policy (Stage 8 S2a).
  #[serde(default)]
  pub nack: Option<NackSpec>,
  /// Configurable MOQT subscriber parameters (defaults match baseline: priority 128, ascending, next_object).
  #[serde(default)]
  pub moq_subscriber: MoqSubscriberSpec,
  /// Configurable QUIC (`quinn`) transport parameters for MOQT endpoints.
  #[serde(default)]
  pub quic: QuicSpec,
}

/// Resolve the MOQT relay URL for an endpoint, supporting single-hop `relay` and
/// multi-hop `relay_chain` (`relay1 -> relay2`).
pub fn resolve_relay_url(arm: &ArmSpec, role: &str, mode: &str) -> Result<String> {
  if arm.relay_chain.is_empty() {
    if arm.relay.is_empty() {
      bail!("arm {}: neither relay nor relay_chain is configured", arm.name);
    }
    return Ok(arm.relay.clone());
  }
  for hop in &arm.relay_chain {
    if !hop.starts_with("moqt://") {
      bail!("arm {}: invalid relay_chain hop (must start with moqt://): {hop}", arm.name);
    }
  }
  let is_publisher = (role == "client") != (mode == "tts");
  if is_publisher {
    Ok(arm.relay_chain[0].clone())
  } else {
    Ok(arm.relay_chain[arm.relay_chain.len() - 1].clone())
  }
}

/// Monotonic RTP timestamp tracker that preserves continuity across mid-session packet-duration switches.
#[derive(Debug, Clone)]
pub struct RtpClock {
  pub next_seq: u16,
  pub total_seq: u32,
  pub next_timestamp: u32,
  pub ticks_per_frame: u32,
  pub last_timestamp: Option<u32>,
}

impl RtpClock {
  pub fn new(frame_us: f64) -> Self {
    Self {
      next_seq: 0,
      total_seq: 0,
      next_timestamp: 0,
      ticks_per_frame: rtp_ticks(frame_us),
      last_timestamp: None,
    }
  }

  /// Switch packet duration cleanly without jumping the RTP timestamp backwards.
  pub fn set_frame_us(&mut self, frame_us: f64) {
    self.ticks_per_frame = rtp_ticks(frame_us);
  }

  /// Return `(sequence_number, timestamp)` for the next packet and advance the clock.
  pub fn step(&mut self) -> (u16, u32) {
    let seq = self.next_seq;
    let ts = self.next_timestamp;
    self.next_seq = self.next_seq.wrapping_add(1);
    self.total_seq = self.total_seq.wrapping_add(1);
    self.next_timestamp = self.next_timestamp.wrapping_add(self.ticks_per_frame);
    self.last_timestamp = Some(ts);
    (seq, ts)
  }

  /// Return `(sequence_number, unwrapped_seq, timestamp)` aligned to exact 48 kHz media time `t_us`.
  /// Preserves strict monotonicity across mid-session 20/40/60 ms switches and inter-clip pauses.
  pub fn step_at_t_us(&mut self, t_us: u64) -> (u16, u32, u32) {
    let seq = self.next_seq;
    let total = self.total_seq;
    let ideal_ts = ((t_us * 48) / 1000) as u32;
    let ts = match self.last_timestamp {
      Some(prev) if ideal_ts <= prev => prev.wrapping_add(self.ticks_per_frame),
      _ => ideal_ts,
    };
    self.next_seq = self.next_seq.wrapping_add(1);
    self.total_seq = self.total_seq.wrapping_add(1);
    self.next_timestamp = ts.wrapping_add(self.ticks_per_frame);
    self.last_timestamp = Some(ts);
    (seq, total, ts)
  }
}

/// Find the first record index in `pack` whose scheduled send time `t_us` is at or after `target_t_us`.
pub fn seek_pack_index(pack: &Pack, target_t_us: u64) -> usize {
  pack.recs.partition_point(|r| r.t_us < target_t_us)
}

fn default_cc() -> String {
  "bbr".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct Job {
  /// `client` (the user side) or `server` (the agent side).
  pub role: String,
  /// `uplink`: the client sends the pack. `tts`: the server sends the pack, and the client
  /// sends the barge-in.
  pub mode: String,
  pub start_at_ns: u64,
  /// The receiver stops its record at this time.
  pub end_at_ns: u64,
  pub out_dir: String,
  pub arms: Vec<ArmSpec>,
}

pub fn crc32(data: &[u8]) -> u32 {
  crc32fast::hash(data)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn one_frame_in_a_group_keeps_the_frame_number_as_the_group() {
    for seq in [0u32, 1, 2, 49, 50, 13_000] {
      assert_eq!(group_object(seq, 1), (seq as u64, 0));
      assert_eq!(seq_of(seq as u64, 0, 1), seq);
    }
  }

  #[test]
  fn frames_of_a_group_are_objects_in_sequence() {
    assert_eq!(group_object(0, 2), (0, 0));
    assert_eq!(group_object(1, 2), (0, 1));
    assert_eq!(group_object(2, 2), (1, 0));
    assert_eq!(group_object(7, 4), (1, 3));
    assert_eq!(group_object(8, 4), (2, 0));
    for frames in [1usize, 2, 4] {
      for seq in 0u32..1000 {
        let (group, object) = group_object(seq, frames);
        assert_eq!(group, seq as u64 / frames as u64);
        assert_eq!(object, seq as u64 % frames as u64);
        assert_eq!(seq_of(group, object, frames), seq);
      }
    }
  }

  #[test]
  fn rtp_ticks_follow_the_packet_time() {
    assert_eq!(rtp_ticks(20_000.0), 960);
    assert_eq!(rtp_ticks(40_000.0), 1920);
    assert_eq!(rtp_ticks(60_000.0), 2880);
  }

  #[test]
  fn old_headers_get_the_defaults() {
    let header: PackHeader = serde_json::from_str(
      r#"{"tracks":[{"name":"audio","priority":128,"delivery":"stream","deadline_ms":1500,"group":"frame"}]}"#,
    )
    .unwrap();
    assert_eq!(header.tracks[0].group_frames, 1);
    assert_eq!(header.frame_us, 20_000.0);
    let header: PackHeader = serde_json::from_str(
      r#"{"frame_us":60000,"tracks":[{"name":"audio","delivery":"stream","deadline_ms":1500,"group_frames":4}]}"#,
    )
    .unwrap();
    assert_eq!(header.tracks[0].group_frames, 4);
    assert_eq!(rtp_ticks(header.frame_us), 2880);
  }

  #[test]
  fn legacy_arm_spec_defaults_empty_dynamic_and_chain_fields() {
    let spec: ArmSpec = serde_json::from_str(
      r#"{"name":"moq_opus_utt_1500","carrier":"moq","pack":"a.vbp","bind":"127.0.0.1:5000","relay":"moqt://10.0.0.2:4433/moq","namespace":"bench"}"#,
    )
    .unwrap();
    assert!(spec.relay_chain.is_empty());
    assert!(spec.switch_schedule.is_empty());
    assert!(spec.adaptive.is_none());
    assert_eq!(resolve_relay_url(&spec, "client", "uplink").unwrap(), "moqt://10.0.0.2:4433/moq");
    assert_eq!(resolve_relay_url(&spec, "server", "uplink").unwrap(), "moqt://10.0.0.2:4433/moq");
  }

  #[test]
  fn multi_hop_relay_chain_resolves_publisher_and_subscriber_hops() {
    let spec: ArmSpec = serde_json::from_str(
      r#"{
        "name":"moq_mimi32_chain",
        "carrier":"moq",
        "pack":"mimi.vbp",
        "bind":"10.0.0.1:5001",
        "relay_chain":["moqt://10.0.1.2:4433/hop1","moqt://10.0.2.2:4433/hop2"],
        "namespace":"bench/chain"
      }"#,
    )
    .unwrap();
    // Uplink: client publishes to hop1, server subscribes at hop2.
    assert_eq!(resolve_relay_url(&spec, "client", "uplink").unwrap(), "moqt://10.0.1.2:4433/hop1");
    assert_eq!(resolve_relay_url(&spec, "server", "uplink").unwrap(), "moqt://10.0.2.2:4433/hop2");
    // TTS downlink: server publishes to hop1, client subscribes at hop2.
    assert_eq!(resolve_relay_url(&spec, "server", "tts").unwrap(), "moqt://10.0.1.2:4433/hop1");
    assert_eq!(resolve_relay_url(&spec, "client", "tts").unwrap(), "moqt://10.0.2.2:4433/hop2");
  }

  #[test]
  fn multi_hop_relay_chain_rejects_invalid_scheme() {
    let spec: ArmSpec = serde_json::from_str(
      r#"{
        "name":"bad_chain",
        "carrier":"moq",
        "pack":"mimi.vbp",
        "bind":"10.0.0.1:5001",
        "relay_chain":["https://10.0.1.2:4433/bad"]
      }"#,
    )
    .unwrap();
    assert!(resolve_relay_url(&spec, "client", "uplink").is_err());
  }

  #[test]
  fn rtp_clock_is_monotonic_across_ptime_switches() {
    let mut clk = RtpClock::new(20_000.0);
    assert_eq!(clk.step(), (0, 0));
    assert_eq!(clk.step(), (1, 960));
    // Switch from 20 ms -> 40 ms -> 60 ms -> 20 ms mid-session
    clk.set_frame_us(40_000.0);
    assert_eq!(clk.step(), (2, 1920));
    assert_eq!(clk.step(), (3, 3840));
    clk.set_frame_us(60_000.0);
    assert_eq!(clk.step(), (4, 5760));
    assert_eq!(clk.step(), (5, 8640));
    clk.set_frame_us(20_000.0);
    assert_eq!(clk.step(), (6, 11520));
    assert_eq!(clk.step(), (7, 12480));
  }

  #[test]
  fn seek_pack_index_finds_matching_session_time() {
    let pack = Pack {
      header: PackHeader {
        tracks: vec![],
        utts: vec![],
        rtp_mime: "audio/opus".to_string(),
        frame_us: 60_000.0,
      },
      recs: (0u32..5)
        .map(|i| Rec {
          track: 0,
          utt: 0,
          seq: i,
          idx: i,
          first_in_utt: i == 0,
          last_in_utt: i == 4,
          t_us: i as u64 * 60_000,
          payload: Bytes::new(),
        })
        .collect(),
    };
    assert_eq!(seek_pack_index(&pack, 0), 0);
    assert_eq!(seek_pack_index(&pack, 100_000), 2); // t_us=120_000
    assert_eq!(seek_pack_index(&pack, 240_000), 4);
    assert_eq!(seek_pack_index(&pack, 300_000), 5);
  }

  #[test]
  fn dynamic_schedule_and_adaptive_policy_deserialize() {
    let spec: ArmSpec = serde_json::from_str(
      r#"{
        "name":"webrtc_opus_dynamic",
        "carrier":"webrtc",
        "pack":"p20.vbp",
        "bind":"10.0.0.1:5002",
        "peer":"10.0.0.2:5002",
        "switch_schedule":[
          {"at_ms":24000,"pack":"p60.vbp","bitrate_bps":16000,"frame_ms":60,"label":"byte_cap"},
          {"at_ms":48000,"pack":"pdred.vbp","bitrate_bps":48000,"frame_ms":20,"label":"pfifo"}
        ],
        "adaptive":{"low_pack":"p60.vbp","low_bitrate_bps":16000,"low_frame_ms":60,"high_loss":0.10}
      }"#,
    )
    .unwrap();
    assert_eq!(spec.switch_schedule.len(), 2);
    assert_eq!(spec.switch_schedule[0].frame_ms, 60);
    assert_eq!(spec.switch_schedule[1].bitrate_bps, 48000);
    let pol = spec.adaptive.unwrap();
    assert_eq!(pol.low_frame_ms, 60);
    assert!((pol.high_loss - 0.10).abs() < 1e-9);
    assert_eq!(pol.recover_reports, 3);
  }

  #[test]
  fn moq_subscriber_and_quic_specs_default_and_override_cleanly() {
    let legacy: ArmSpec = serde_json::from_str(
      r#"{"name":"moq_default","carrier":"moq","pack":"a.vbp","bind":"127.0.0.1:5000","relay":"moqt://10.0.0.2:4433/moq"}"#,
    )
    .unwrap();
    assert_eq!(legacy.moq_subscriber, MoqSubscriberSpec::default());
    assert_eq!(legacy.quic, QuicSpec::default());
    assert_eq!(legacy.moq_subscriber.subscriber_priority, 128);
    assert_eq!(legacy.moq_subscriber.group_order, "ascending");
    assert_eq!(legacy.moq_subscriber.location_filter, "next_object");
    assert!(!legacy.moq_subscriber.stop_sending_on_cancel);
    assert_eq!(legacy.quic.max_concurrent_uni_streams, 100_000);

    let custom: ArmSpec = serde_json::from_str(
      r#"{
        "name":"moq_custom",
        "carrier":"moq",
        "pack":"a.vbp",
        "bind":"127.0.0.1:5000",
        "relay":"moqt://10.0.0.2:4433/moq",
        "moq_subscriber":{
          "subscriber_priority":32,
          "group_order":"descending",
          "location_filter":"latest_group",
          "delivery_timeout_ms":500,
          "stop_sending_after_ms":240,
          "stop_sending_on_cancel":true
        },
        "quic":{
          "max_concurrent_uni_streams":50000,
          "keep_alive_ms":1000,
          "initial_rtt_ms":66,
          "datagram_receive_buffer_size":131072,
          "datagram_send_buffer_size":262144
        }
      }"#,
    )
    .unwrap();
    assert_eq!(custom.moq_subscriber.subscriber_priority, 32);
    assert_eq!(custom.moq_subscriber.group_order, "descending");
    assert_eq!(custom.moq_subscriber.location_filter, "latest_group");
    assert_eq!(custom.moq_subscriber.delivery_timeout_ms, Some(500));
    assert_eq!(custom.moq_subscriber.stop_sending_after_ms, Some(240));
    assert!(custom.moq_subscriber.stop_sending_on_cancel);
    assert_eq!(custom.quic.max_concurrent_uni_streams, 50_000);
    assert_eq!(custom.quic.keep_alive_ms, 1_000);
    assert_eq!(custom.quic.initial_rtt_ms, Some(66));
    assert_eq!(custom.quic.datagram_receive_buffer_size, Some(131_072));
    assert_eq!(custom.quic.datagram_send_buffer_size, Some(262_144));
  }
}

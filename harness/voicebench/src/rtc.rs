//! WebRTC carrier: one audio stream in each direction on DTLS-SRTP over UDP (webrtc-rs).
//!
//! - The payload of each RTP packet comes from the pack: one Opus packet of libopus 1.6.1
//!   (with LBRR or DRED inside, as the arm says), or one RFC 2198 payload (`audio/red`).
//! - RTP: sequence number = frame number, timestamp = frame number * ticks of one frame on the
//!   48 kHz clock (`frame_us` of the pack: 960 for 20 ms, 1920 for 40 ms, 2880 for 60 ms).
//! - No NACK and no retransmission: a lost packet stays lost, as in a real audio call.
//!   RTCP sender and receiver reports are on.
//! - The receiver records each RTP packet when it arrives. The jitter buffer policies run
//!   on this record (`harness/analysis/jitter.py`); they have no effect on the sender.
//! - Signalling: one TCP connection, offer and answer as JSON with a length prefix. Host
//!   candidates only, on the address of the arm.

use crate::carrier::{Inbound, mic_payload, parse_mic};
use crate::util::{NO_UTT, NackSpec, crc32, now_ns};
use anyhow::{Context, Result, anyhow, bail};
use bytes::Bytes;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::watch;
use webrtc::api::APIBuilder;
use webrtc::api::interceptor_registry::configure_rtcp_reports;
use webrtc::api::media_engine::MediaEngine;
use webrtc::api::setting_engine::SettingEngine;
use webrtc::ice::mdns::MulticastDnsMode;
use webrtc::ice::network_type::NetworkType;
use webrtc::ice::udp_network::{EphemeralUDP, UDPNetwork};
use webrtc::interceptor::registry::Registry;
use webrtc::peer_connection::RTCPeerConnection;
use webrtc::peer_connection::configuration::RTCConfiguration;
use webrtc::peer_connection::peer_connection_state::RTCPeerConnectionState;
use webrtc::peer_connection::sdp::session_description::RTCSessionDescription;
use webrtc::rtcp::extended_report::{ExtendedReport, VoIPMetricsReportBlock};
use webrtc::rtcp::transport_feedbacks::transport_layer_nack::{NackPair, TransportLayerNack};
use webrtc::rtp::header::Header;
use webrtc::rtp::packet::Packet;
use webrtc::rtp_transceiver::RTCPFeedback;
use webrtc::rtp_transceiver::rtp_codec::{RTCRtpCodecCapability, RTCRtpCodecParameters, RTPCodecType};
use webrtc::track::track_local::track_local_static_rtp::TrackLocalStaticRTP;
use webrtc::track::track_local::{TrackLocal, TrackLocalWriter};

const OPUS_PT: u8 = 111;
const RED_PT: u8 = 63;
/// Ticks of one frame of user speech (the barge-in of the downlink): 20 ms.
const RTP_TICKS_PER_FRAME: u32 = 960;
/// Sender SSRC tag ("VBT1") identifying RFC 3611 RTCP XR VoIP Metrics telemetry reports.
const XR_TELEMETRY_SSRC: u32 = 0x5642_5431;
/// Sender SSRC tag ("VBN1") identifying RFC 4585 RTCP Transport-Layer NACK reports.
const NACK_SENDER_SSRC: u32 = 0x5642_4E31;
/// Per-packet IP + UDP + RTP + SRTP framing overhead estimate (bytes) for wire-rate telemetry.
const RTP_WIRE_OVERHEAD_BYTES: u32 = 56;
/// Wide SRTP replay protection window when NACK/RTX is enabled (512 packets ~ 10.2 s at 20 ms).
const NACK_SRTP_REPLAY_WINDOW: usize = 512;

/// Outcome of attempting an RFC 4585 RTX retransmission at the sender.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RtxResult {
  NoOp,
  Sent {
    unwrapped_seq: u32,
    first_send_ns: u64,
    size: u32,
    attempt: u32,
  },
  ExpiredDeadline,
  MaxRetries,
  NotFound,
}

/// Encode sorted unwrapped missing sequence numbers into compact RFC 4585 `NackPair` entries.
pub fn pack_nack_pairs(unwrapped_seqs: &[u32]) -> Vec<NackPair> {
  if unwrapped_seqs.is_empty() {
    return Vec::new();
  }
  let mut pairs = Vec::new();
  let mut i = 0;
  while i < unwrapped_seqs.len() {
    let base = unwrapped_seqs[i];
    let mut bitmap: u16 = 0;
    i += 1;
    while i < unwrapped_seqs.len() {
      let diff = unwrapped_seqs[i].saturating_sub(base);
      if (1..=16).contains(&diff) {
        bitmap |= 1u16 << (diff - 1);
        i += 1;
      } else {
        break;
      }
    }
    pairs.push(NackPair {
      packet_id: base as u16,
      lost_packets: bitmap,
    });
  }
  pairs
}

#[derive(Debug, Clone)]
struct MissingPacket {
  expected_ns: u64,
  last_nack_ns: u64,
  retries: u32,
}

/// Receiver-side RTP sequence gap tracker and bounded RFC 4585 NACK scheduler.
pub struct NackTracker {
  deadline_ns: u64,
  max_retries: u32,
  retry_interval_ns: u64,
  frame_ns: u64,
  started: bool,
  highest_u16: u16,
  highest_unwrapped: u32,
  missing: BTreeMap<u32, MissingPacket>,
}

impl NackTracker {
  pub fn new(spec: &NackSpec, ticks: u32) -> Self {
    let frame_ns = ((ticks.max(1) as u64) * 1_000_000) / 48;
    Self {
      deadline_ns: spec.deadline_ms * 1_000_000,
      max_retries: spec.max_retries.max(1),
      retry_interval_ns: spec.retry_interval_ms.max(10) * 1_000_000,
      frame_ns: frame_ns.max(1_000_000),
      started: false,
      highest_u16: 0,
      highest_unwrapped: 0,
      missing: BTreeMap::new(),
    }
  }

  /// Observe one arriving RTP sequence number; returns immediate NACK pairs if new gaps opened.
  pub fn observe(&mut self, seq_u16: u16, now_ns: u64) -> Vec<NackPair> {
    if !self.started {
      self.started = true;
      self.highest_u16 = seq_u16;
      self.highest_unwrapped = seq_u16 as u32;
      return Vec::new();
    }
    let dseq = seq_u16.wrapping_sub(self.highest_u16) as i16;
    if dseq > 0 {
      let step = dseq as u32;
      let mut added = false;
      for k in 1..step {
        let miss_unwrapped = self.highest_unwrapped.wrapping_add(k);
        let packets_behind = (step - k) as u64;
        let expected_ns = now_ns.saturating_sub(packets_behind.saturating_mul(self.frame_ns));
        if now_ns.saturating_sub(expected_ns) <= self.deadline_ns {
          self.missing.insert(
            miss_unwrapped,
            MissingPacket {
              expected_ns,
              last_nack_ns: 0,
              retries: 0,
            },
          );
          added = true;
        }
      }
      self.highest_unwrapped = self.highest_unwrapped.wrapping_add(step);
      self.highest_u16 = seq_u16;
      if added {
        return self.collect_due(now_ns);
      }
      Vec::new()
    } else {
      let arrived_unwrapped = self.highest_unwrapped.wrapping_sub((-dseq) as u32);
      self.missing.remove(&arrived_unwrapped);
      Vec::new()
    }
  }

  /// Prune expired/exhausted entries and collect due NACK pairs (bounded to 64 packets per RTCP packet).
  pub fn collect_due(&mut self, now_ns: u64) -> Vec<NackPair> {
    let deadline_ns = self.deadline_ns;
    let max_retries = self.max_retries;
    self
      .missing
      .retain(|_, m| now_ns.saturating_sub(m.expected_ns) <= deadline_ns && m.retries < max_retries);

    let mut due_seqs = Vec::new();
    for (&seq, entry) in self.missing.iter_mut() {
      let due = entry.retries == 0 || now_ns.saturating_sub(entry.last_nack_ns) >= self.retry_interval_ns;
      if due {
        due_seqs.push(seq);
        entry.last_nack_ns = now_ns;
        entry.retries += 1;
        if due_seqs.len() >= 64 {
          break;
        }
      }
    }
    pack_nack_pairs(&due_seqs)
  }

  #[cfg(test)]
  pub fn pending_len(&self) -> usize {
    self.missing.len()
  }
}

#[derive(Debug, Clone)]
struct RtxEntry {
  unwrapped_seq: u32,
  timestamp: u32,
  marker: bool,
  payload: Bytes,
  first_send_ns: u64,
  rtx_count: u32,
}

#[derive(Debug, Clone)]
enum RtxAction {
  Send {
    unwrapped_seq: u32,
    timestamp: u32,
    marker: bool,
    payload: Bytes,
    first_send_ns: u64,
    attempt: u32,
  },
  ExpiredDeadline,
  MaxRetries,
  NotFound,
}

/// Sender-side bounded RTP ring buffer for RFC 4585 NACK/RTX retransmission.
pub struct RtxBuffer {
  deadline_ns: u64,
  retain_ns: u64,
  max_retries: u32,
  entries: HashMap<u16, RtxEntry>,
  order: VecDeque<(u16, u64)>,
}

impl RtxBuffer {
  pub fn new(spec: &NackSpec) -> Self {
    let deadline_ns = spec.deadline_ms * 1_000_000;
    Self {
      deadline_ns,
      retain_ns: deadline_ns.saturating_add(1_000_000_000),
      max_retries: spec.max_retries.max(1),
      entries: HashMap::new(),
      order: VecDeque::new(),
    }
  }

  pub fn record(
    &mut self,
    seq_u16: u16,
    unwrapped_seq: u32,
    timestamp: u32,
    marker: bool,
    payload: Bytes,
    send_ns: u64,
  ) {
    self.entries.insert(
      seq_u16,
      RtxEntry {
        unwrapped_seq,
        timestamp,
        marker,
        payload,
        first_send_ns: send_ns,
        rtx_count: 0,
      },
    );
    self.order.push_back((seq_u16, send_ns));
    while let Some(&(old_seq, old_ns)) = self.order.front() {
      if send_ns.saturating_sub(old_ns) > self.retain_ns || self.order.len() > 2048 {
        self.order.pop_front();
        if self
          .entries
          .get(&old_seq)
          .is_some_and(|e| e.first_send_ns == old_ns)
        {
          self.entries.remove(&old_seq);
        }
      } else {
        break;
      }
    }
  }

  fn prepare_rtx(&mut self, seq_u16: u16, now_ns: u64) -> RtxAction {
    let Some(entry) = self.entries.get_mut(&seq_u16) else {
      return RtxAction::NotFound;
    };
    if now_ns.saturating_sub(entry.first_send_ns) > self.deadline_ns {
      return RtxAction::ExpiredDeadline;
    }
    if entry.rtx_count >= self.max_retries {
      return RtxAction::MaxRetries;
    }
    entry.rtx_count += 1;
    RtxAction::Send {
      unwrapped_seq: entry.unwrapped_seq,
      timestamp: entry.timestamp,
      marker: entry.marker,
      payload: entry.payload.clone(),
      first_send_ns: entry.first_send_ns,
      attempt: entry.rtx_count,
    }
  }
}

pub struct RtcCarrier {
  pc: Arc<RTCPeerConnection>,
  track: Arc<TrackLocalStaticRTP>,
  mic_seq: u16,
  /// RTP timestamp ticks of one frame of the pack.
  ticks: u32,
  rtx: Option<RtxBuffer>,
}

fn capability(mime: &str, enable_nack: bool) -> RTCRtpCodecCapability {
  let fmtp = if mime == "audio/red" {
    format!("{OPUS_PT}/{OPUS_PT}")
  } else {
    "minptime=10;useinbandfec=1".to_string()
  };
  let rtcp_feedback = if enable_nack {
    vec![RTCPFeedback {
      typ: "nack".to_string(),
      parameter: String::new(),
    }]
  } else {
    vec![]
  };
  RTCRtpCodecCapability {
    mime_type: mime.to_string(),
    clock_rate: 48000,
    channels: 2,
    sdp_fmtp_line: fmtp,
    rtcp_feedback,
  }
}

async fn peer_connection(bind: SocketAddr, enable_nack: bool) -> Result<Arc<RTCPeerConnection>> {
  let mut media = MediaEngine::default();
  for (mime, payload_type) in [("audio/opus", OPUS_PT), ("audio/red", RED_PT)] {
    media.register_codec(
      RTCRtpCodecParameters {
        capability: capability(mime, enable_nack),
        payload_type,
        ..Default::default()
      },
      RTPCodecType::Audio,
    )?;
  }
  let registry = configure_rtcp_reports(Registry::new());
  let mut settings = SettingEngine::default();
  if enable_nack {
    settings.set_srtp_replay_protection_window(NACK_SRTP_REPLAY_WINDOW);
  }
  let ip: IpAddr = bind.ip();
  if ip.is_loopback() {
    settings.set_include_loopback_candidate(true);
  }
  settings.set_ip_filter(Box::new(move |candidate: IpAddr| candidate == ip));
  settings.set_network_types(vec![NetworkType::Udp4]);
  settings.set_ice_multicast_dns_mode(MulticastDnsMode::Disabled);
  settings.set_udp_network(UDPNetwork::Ephemeral(
    EphemeralUDP::new(bind.port(), bind.port()).map_err(|e| anyhow!("UDP port: {e}"))?,
  ));
  let api = APIBuilder::new()
    .with_media_engine(media)
    .with_interceptor_registry(registry)
    .with_setting_engine(settings)
    .build();
  Ok(Arc::new(api.new_peer_connection(RTCConfiguration::default()).await?))
}

async fn write_message(stream: &mut TcpStream, description: &RTCSessionDescription) -> Result<()> {
  let data = serde_json::to_vec(description)?;
  stream.write_u32_le(data.len() as u32).await?;
  stream.write_all(&data).await?;
  Ok(())
}

async fn read_message(stream: &mut TcpStream) -> Result<RTCSessionDescription> {
  let length = stream.read_u32_le().await? as usize;
  if length > 1 << 20 {
    bail!("signalling message of {length} bytes");
  }
  let mut data = vec![0u8; length];
  stream.read_exact(&mut data).await?;
  Ok(serde_json::from_slice(&data)?)
}

#[derive(Default)]
struct RxTelemetry {
  started: bool,
  prev_seq_u16: u16,
  unwrapped_seq: u32,
  prev_ts_u32: u32,
  unwrapped_ts: u64,
  last_frame_ms: f64,
  min_offset_ms: Option<f64>,
  last_rx_ns: u64,
  win_start_ns: u64,
  win_received: u32,
  win_lost: u32,
  win_queue_delays: Vec<f64>,
  win_max_burst_ms: f64,
  win_rx_bytes: u32,
}

impl RxTelemetry {
  fn observe(&mut self, seq_u16: u16, ts_u32: u32, payload_bytes: u32, recv_ns: u64) -> u32 {
    if !self.started {
      self.started = true;
      self.prev_seq_u16 = seq_u16;
      self.unwrapped_seq = seq_u16 as u32;
      self.prev_ts_u32 = ts_u32;
      self.unwrapped_ts = ts_u32 as u64;
      self.last_frame_ms = 20.0;
      self.win_start_ns = recv_ns;
    } else {
      let dseq = seq_u16.wrapping_sub(self.prev_seq_u16) as i16;
      if dseq > 0 {
        let gap = dseq as u32 - 1;
        let dts = ts_u32.wrapping_sub(self.prev_ts_u32) as u64;
        self.unwrapped_seq = self.unwrapped_seq.wrapping_add(dseq as u32);
        self.unwrapped_ts = self.unwrapped_ts.wrapping_add(dts);
        self.prev_seq_u16 = seq_u16;
        self.prev_ts_u32 = ts_u32;
        if gap == 0 {
          let dt_ms = dts as f64 / 48.0;
          if (15.0..=65.0).contains(&dt_ms) {
            self.last_frame_ms = dt_ms;
          }
        } else {
          self.win_lost = self.win_lost.saturating_add(gap);
          let lost_ms = (dts as f64 / 48.0 - self.last_frame_ms).max(gap as f64 * self.last_frame_ms);
          self.win_max_burst_ms = self.win_max_burst_ms.max(lost_ms);
        }
      } else {
        // Out-of-order or duplicate packet: compute unwrapped seq without moving forward edge.
        let ooo_seq = self.unwrapped_seq.wrapping_sub((-dseq) as u32);
        self.win_received = self.win_received.saturating_add(1);
        self.win_rx_bytes = self.win_rx_bytes.saturating_add(payload_bytes + RTP_WIRE_OVERHEAD_BYTES);
        self.last_rx_ns = recv_ns;
        return ooo_seq;
      }
    }

    let recv_ms = recv_ns as f64 / 1_000_000.0;
    let media_ms = self.unwrapped_ts as f64 / 48.0;
    let offset = recv_ms - media_ms;
    let base = match self.min_offset_ms {
      Some(m) => {
        let next = m.min(offset);
        self.min_offset_ms = Some(next);
        next
      }
      None => {
        self.min_offset_ms = Some(offset);
        offset
      }
    };
    let q_delay = (offset - base).max(0.0);
    self.win_queue_delays.push(q_delay);
    self.win_received = self.win_received.saturating_add(1);
    self.win_rx_bytes = self.win_rx_bytes.saturating_add(payload_bytes + RTP_WIRE_OVERHEAD_BYTES);
    self.last_rx_ns = recv_ns;
    self.unwrapped_seq
  }

  /// Drain the current telemetry window into `(loss_rate, queue_delay_ms, max_burst_ms, delivered_kbps)`.
  fn drain_window(&mut self, now: u64, interval_ms: u64) -> Option<(f64, f64, f64, f64)> {
    if !self.started {
      return None;
    }
    let min_dt_s = ((interval_ms as f64) / 2000.0).max(0.05);
    let dt_s = ((now.saturating_sub(self.win_start_ns)) as f64 / 1e9).max(min_dt_s);
    self.win_start_ns = now;

    if self.win_received == 0 && self.win_lost == 0 {
      let silent_ms = now.saturating_sub(self.last_rx_ns) as f64 / 1e6;
      let blackout_ms = (interval_ms as f64 * 1.5).max(400.0);
      if silent_ms >= blackout_ms {
        return Some((1.0, 0.0, silent_ms.min(1000.0), 0.0));
      }
      return None;
    }

    let total = (self.win_received + self.win_lost).max(1) as f64;
    let loss_rate = (self.win_lost as f64 / total).clamp(0.0, 1.0);
    let queue_delay_ms = if self.win_queue_delays.is_empty() {
      0.0
    } else {
      self
        .win_queue_delays
        .sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
      self.win_queue_delays[self.win_queue_delays.len() / 2]
    };
    let max_burst_ms = self.win_max_burst_ms;
    let delivered_kbps = (self.win_rx_bytes as f64 * 8.0) / (dt_s * 1000.0);

    self.win_received = 0;
    self.win_lost = 0;
    self.win_queue_delays.clear();
    self.win_max_burst_ms = 0.0;
    self.win_rx_bytes = 0;
    Some((loss_rate, queue_delay_ms, max_burst_ms, delivered_kbps))
  }
}

/// Records each RTP packet of the remote track, emits RFC 3611 RTCP XR VoIP Metrics reports
/// when `dynamic_rtp` is enabled, and emits RFC 4585 RTCP NACK feedback when `nack` is enabled.
fn on_track(
  pc: &Arc<RTCPeerConnection>,
  events: UnboundedSender<Inbound>,
  inbound_is_mic: bool,
  ticks: u32,
  dynamic_rtp: bool,
  xr_interval_ms: u64,
  nack: Option<NackSpec>,
) {
  let pc_for_tasks = Arc::downgrade(pc);
  pc.on_track(Box::new(move |track, _receiver, _transceiver| {
    let events = events.clone();
    let pc_weak = pc_for_tasks.clone();
    let nack_spec = nack.clone();
    tokio::spawn(async move {
      let ssrc = track.ssrc();
      let telem = Arc::new(Mutex::new(RxTelemetry::default()));
      let xr_handle = if dynamic_rtp && !inbound_is_mic {
        let telem_xr = Arc::clone(&telem);
        let pc_xr = pc_weak.clone();
        let interval_ms = xr_interval_ms.max(50);
        Some(tokio::spawn(async move {
          let mut interval = tokio::time::interval(Duration::from_millis(interval_ms));
          interval.tick().await; // skip immediate tick at t=0
          loop {
            interval.tick().await;
            let Some(pc) = pc_xr.upgrade() else {
              break;
            };
            let snapshot = telem_xr
              .lock()
              .expect("rx telemetry")
              .drain_window(now_ns(), interval_ms);
            if let Some((loss_rate, queue_delay_ms, max_burst_ms, delivered_kbps)) = snapshot {
              let vm = VoIPMetricsReportBlock {
                ssrc,
                loss_rate: (loss_rate * 256.0).round().clamp(0.0, 255.0) as u8,
                burst_duration: max_burst_ms.round().clamp(0.0, 65535.0) as u16,
                round_trip_delay: (queue_delay_ms * 10.0).round().clamp(0.0, 65535.0) as u16,
                end_system_delay: (delivered_kbps * 10.0).round().clamp(0.0, 65535.0) as u16,
                ..Default::default()
              };
              let xr = ExtendedReport {
                sender_ssrc: XR_TELEMETRY_SSRC,
                reports: vec![Box::new(vm)],
              };
              if pc.write_rtcp(&[Box::new(xr)]).await.is_err() {
                break;
              }
            }
          }
        }))
      } else {
        None
      };

      let nack_tracker = if !inbound_is_mic {
        nack_spec
          .as_ref()
          .map(|spec| Arc::new(Mutex::new(NackTracker::new(spec, ticks))))
      } else {
        None
      };
      let nack_handle = if let Some(tracker) = &nack_tracker {
        let tracker_timer = Arc::clone(tracker);
        let pc_nack = pc_weak.clone();
        let ev_nack = events.clone();
        Some(tokio::spawn(async move {
          let mut interval = tokio::time::interval(Duration::from_millis(20));
          interval.tick().await;
          loop {
            interval.tick().await;
            let Some(pc) = pc_nack.upgrade() else {
              break;
            };
            let now = now_ns();
            let pairs = tracker_timer.lock().expect("nack tracker").collect_due(now);
            if !pairs.is_empty() {
              let first_seq = pairs[0].packet_id;
              let count: u32 = pairs.iter().map(|p| 1 + p.lost_packets.count_ones()).sum();
              let pkt = TransportLayerNack {
                sender_ssrc: NACK_SENDER_SSRC,
                media_ssrc: ssrc,
                nacks: pairs,
              };
              if pc.write_rtcp(&[Box::new(pkt)]).await.is_err() {
                break;
              }
              let _ = ev_nack.send(Inbound::NackSent {
                first_seq,
                count,
                send_ns: now,
              });
            }
          }
        }))
      } else {
        None
      };

      while let Ok((packet, _)) = track.read_rtp().await {
        let recv_ns = now_ns();
        if let Some(tracker) = &nack_tracker {
          let pairs = tracker
            .lock()
            .expect("nack tracker")
            .observe(packet.header.sequence_number, recv_ns);
          if !pairs.is_empty() {
            if let Some(pc) = pc_weak.upgrade() {
              let first_seq = pairs[0].packet_id;
              let count: u32 = pairs.iter().map(|p| 1 + p.lost_packets.count_ones()).sum();
              let pkt = TransportLayerNack {
                sender_ssrc: NACK_SENDER_SSRC,
                media_ssrc: ssrc,
                nacks: pairs,
              };
              if pc.write_rtcp(&[Box::new(pkt)]).await.is_ok() {
                let _ = events.send(Inbound::NackSent {
                  first_seq,
                  count,
                  send_ns: recv_ns,
                });
              }
            }
          }
        }
        let event = if inbound_is_mic {
          let (utt, seq) = parse_mic(&packet.payload);
          Inbound::Mic { utt, seq, recv_ns }
        } else if dynamic_rtp {
          let seq = telem.lock().expect("rx telemetry").observe(
            packet.header.sequence_number,
            packet.header.timestamp,
            packet.payload.len() as u32,
            recv_ns,
          );
          Inbound::Frame {
            track: 0,
            utt: NO_UTT,
            seq,
            size: packet.payload.len() as u32,
            crc: crc32(&packet.payload),
            recv_ns,
            rtp_ts: packet.header.timestamp,
          }
        } else {
          Inbound::Frame {
            track: 0,
            utt: NO_UTT,
            seq: packet.header.timestamp / ticks,
            size: packet.payload.len() as u32,
            crc: crc32(&packet.payload),
            recv_ns,
            rtp_ts: 0,
          }
        };
        let _ = events.send(event);
      }
      if let Some(h) = xr_handle {
        h.abort();
      }
      if let Some(h) = nack_handle {
        h.abort();
      }
    });
    Box::pin(async {})
  }));
}

fn connected(pc: &RTCPeerConnection) -> watch::Receiver<bool> {
  let (tx, rx) = watch::channel(false);
  pc.on_peer_connection_state_change(Box::new(move |state| {
    if state == RTCPeerConnectionState::Connected {
      let _ = tx.send(true);
    }
    Box::pin(async {})
  }));
  rx
}

/// Parse the first RTCP Receiver Report (PT=201) or Sender Report with report block (PT=200)
/// inside a (possibly compound) RFC 3550 RTCP datagram.
pub fn parse_rtcp_rr(buf: &[u8]) -> Option<(f64, u32)> {
  let mut off = 0usize;
  while off + 4 <= buf.len() {
    let first = buf[off];
    if (first >> 6) != 2 {
      break;
    }
    let rc = (first & 0x1F) as usize;
    let pt = buf[off + 1];
    let words = u16::from_be_bytes([buf[off + 2], buf[off + 3]]) as usize;
    let pkt_len = (words + 1) * 4;
    if off + pkt_len > buf.len() {
      break;
    }
    let rb_off = match pt {
      201 if rc >= 1 => Some(off + 8),  // RR: 4B header + 4B sender SSRC
      200 if rc >= 1 => Some(off + 28), // SR: 4B header + 4B sender SSRC + 20B sender info
      _ => None,
    };
    if let Some(pos) = rb_off {
      if pos + 24 <= off + pkt_len {
        let fraction_lost = buf[pos + 4] as f64 / 256.0;
        let jitter = u32::from_be_bytes([buf[pos + 12], buf[pos + 13], buf[pos + 14], buf[pos + 15]]);
        return Some((fraction_lost, jitter));
      }
    }
    off += pkt_len;
  }
  None
}

async fn add_track(
  pc: &RTCPeerConnection,
  mime: &str,
  enable_nack: bool,
  rtcp_events: Option<UnboundedSender<Inbound>>,
) -> Result<Arc<TrackLocalStaticRTP>> {
  let track = Arc::new(TrackLocalStaticRTP::new(
    capability(mime, enable_nack),
    "audio".to_string(),
    "voicebench".to_string(),
  ));
  let sender = pc
    .add_track(Arc::clone(&track) as Arc<dyn TrackLocal + Send + Sync>)
    .await?;
  // Read the RTCP of the sender, forwarding RR, RFC 3611 XR, and RFC 4585 NACK reports.
  tokio::spawn(async move {
    let mut buffer = vec![0u8; 1500];
    while let Ok((packets, _)) = sender.read(&mut buffer).await {
      if let Some(tx) = &rtcp_events {
        let mut sent_rr = false;
        for pkt in packets {
          if let Some(tln) = pkt.as_any().downcast_ref::<TransportLayerNack>() {
            let mut seqs = Vec::new();
            for pair in &tln.nacks {
              seqs.extend(pair.packet_list());
            }
            if !seqs.is_empty() {
              let _ = tx.send(Inbound::Nack {
                seqs,
                recv_ns: now_ns(),
              });
            }
            continue;
          }
          if let Some(xr) = pkt.as_any().downcast_ref::<ExtendedReport>() {
            if xr.sender_ssrc == XR_TELEMETRY_SSRC {
              for report in &xr.reports {
                if let Some(vm) = report.as_any().downcast_ref::<VoIPMetricsReportBlock>() {
                  let _ = tx.send(Inbound::XrTelemetry {
                    loss_rate: vm.loss_rate as f64 / 256.0,
                    queue_delay_ms: vm.round_trip_delay as f64 / 10.0,
                    max_burst_ms: vm.burst_duration as f64,
                    delivered_kbps: vm.end_system_delay as f64 / 10.0,
                    recv_ns: now_ns(),
                  });
                }
              }
              continue;
            }
          }
          if !sent_rr {
            if let Ok(raw) = pkt.marshal() {
              if let Some((fraction_lost, jitter_ticks)) = parse_rtcp_rr(&raw) {
                let _ = tx.send(Inbound::Rtcp {
                  fraction_lost,
                  jitter_ticks,
                  recv_ns: now_ns(),
                });
                sent_rr = true;
              }
            }
          }
        }
      }
    }
  });
  Ok(track)
}

async fn wait_connected(mut state: watch::Receiver<bool>, give_up_ns: u64) -> Result<()> {
  let wait = Duration::from_nanos(give_up_ns.saturating_sub(now_ns()).max(1_000_000_000));
  tokio::time::timeout(wait, async {
    while !*state.borrow() {
      if state.changed().await.is_err() {
        break;
      }
    }
  })
  .await
  .map_err(|_| anyhow!("the peer connection is not connected"))
}

impl RtcCarrier {
  /// The client makes the offer. `bind`: address and UDP port of this endpoint.
  #[allow(clippy::too_many_arguments)]
  pub async fn offer(
    bind: SocketAddr,
    signalling: SocketAddr,
    mime: &str,
    ticks: u32,
    events: UnboundedSender<Inbound>,
    inbound_is_mic: bool,
    dynamic_rtp: bool,
    xr_interval_ms: u64,
    nack: Option<NackSpec>,
    give_up_ns: u64,
  ) -> Result<Self> {
    let enable_nack = nack.is_some();
    let pc = peer_connection(bind, enable_nack).await?;
    let state = connected(&pc);
    let rtcp_tx = Some(events.clone());
    on_track(&pc, events, inbound_is_mic, ticks, dynamic_rtp, xr_interval_ms, nack.clone());
    let track = add_track(&pc, mime, enable_nack, rtcp_tx).await?;
    let offer = pc.create_offer(None).await?;
    let mut gathered = pc.gathering_complete_promise().await;
    pc.set_local_description(offer).await?;
    let _ = gathered.recv().await;
    let local = pc.local_description().await.context("no local description")?;
    let mut stream = loop {
      match TcpStream::connect(signalling).await {
        Ok(stream) => break stream,
        Err(_) if now_ns() < give_up_ns => tokio::time::sleep(Duration::from_millis(300)).await,
        Err(e) => bail!("signalling connection to {signalling}: {e}"),
      }
    };
    write_message(&mut stream, &local).await?;
    let answer = read_message(&mut stream).await?;
    pc.set_remote_description(answer).await?;
    wait_connected(state, give_up_ns).await?;
    Ok(Self {
      pc,
      track,
      mic_seq: 0,
      ticks,
      rtx: nack.as_ref().map(RtxBuffer::new),
    })
  }

  /// The server answers. `signalling`: TCP address on which it waits for the offer.
  #[allow(clippy::too_many_arguments)]
  pub async fn answer(
    bind: SocketAddr,
    signalling: SocketAddr,
    mime: &str,
    ticks: u32,
    events: UnboundedSender<Inbound>,
    inbound_is_mic: bool,
    dynamic_rtp: bool,
    xr_interval_ms: u64,
    nack: Option<NackSpec>,
    give_up_ns: u64,
  ) -> Result<Self> {
    let listener = TcpListener::bind(signalling)
      .await
      .with_context(|| format!("listen {signalling}"))?;
    let (mut stream, _) = listener.accept().await?;
    let offer = read_message(&mut stream).await?;
    let enable_nack = nack.is_some();
    let pc = peer_connection(bind, enable_nack).await?;
    let state = connected(&pc);
    let rtcp_tx = Some(events.clone());
    on_track(&pc, events, inbound_is_mic, ticks, dynamic_rtp, xr_interval_ms, nack.clone());
    // The track is added before the offer is applied: its transceiver then takes the
    // audio section of the offer, and the answer is `sendrecv`.
    let track = add_track(&pc, mime, enable_nack, rtcp_tx).await?;
    pc.set_remote_description(offer).await?;
    let answer = pc.create_answer(None).await?;
    let mut gathered = pc.gathering_complete_promise().await;
    pc.set_local_description(answer).await?;
    let _ = gathered.recv().await;
    let local = pc.local_description().await.context("no local description")?;
    write_message(&mut stream, &local).await?;
    wait_connected(state, give_up_ns).await?;
    Ok(Self {
      pc,
      track,
      mic_seq: 0,
      ticks,
      rtx: nack.as_ref().map(RtxBuffer::new),
    })
  }

  async fn write(&self, sequence_number: u16, timestamp: u32, marker: bool, payload: Bytes) -> Result<()> {
    let packet = Packet {
      header: Header {
        version: 2,
        marker,
        payload_type: OPUS_PT,
        sequence_number,
        timestamp,
        ..Default::default()
      },
      payload,
    };
    self.track.write_rtp(&packet).await?;
    Ok(())
  }

  pub async fn send_frame(&mut self, seq: u32, first_in_utt: bool, payload: Bytes) -> Result<()> {
    let seq_u16 = seq as u16;
    let ts = seq.wrapping_mul(self.ticks);
    if let Some(buf) = &mut self.rtx {
      buf.record(seq_u16, seq, ts, first_in_utt, payload.clone(), now_ns());
    }
    self.write(seq_u16, ts, first_in_utt, payload).await
  }

  pub async fn send_frame_dynamic(
    &mut self,
    sequence_number: u16,
    timestamp: u32,
    first_in_utt: bool,
    payload: Bytes,
  ) -> Result<()> {
    if let Some(buf) = &mut self.rtx {
      buf.record(
        sequence_number,
        sequence_number as u32,
        timestamp,
        first_in_utt,
        payload.clone(),
        now_ns(),
      );
    }
    self.write(sequence_number, timestamp, first_in_utt, payload).await
  }

  pub async fn retransmit(&mut self, seq_u16: u16, now_ns: u64) -> Result<RtxResult> {
    let Some(buf) = &mut self.rtx else {
      return Ok(RtxResult::NoOp);
    };
    match buf.prepare_rtx(seq_u16, now_ns) {
      RtxAction::Send {
        unwrapped_seq,
        timestamp,
        marker,
        payload,
        first_send_ns,
        attempt,
      } => {
        let size = payload.len() as u32;
        self.write(seq_u16, timestamp, marker, payload).await?;
        Ok(RtxResult::Sent {
          unwrapped_seq,
          first_send_ns,
          size,
          attempt,
        })
      }
      RtxAction::ExpiredDeadline => Ok(RtxResult::ExpiredDeadline),
      RtxAction::MaxRetries => Ok(RtxResult::MaxRetries),
      RtxAction::NotFound => Ok(RtxResult::NotFound),
    }
  }

  pub fn set_ticks(&mut self, ticks: u32) {
    self.ticks = ticks.max(1);
  }

  pub async fn send_mic(&mut self, utt: u16, seq: u32) -> Result<()> {
    let number = self.mic_seq;
    self.mic_seq = self.mic_seq.wrapping_add(1);
    self
      .write(number, (number as u32).wrapping_mul(RTP_TICKS_PER_FRAME), seq == 0, mic_payload(utt, seq))
      .await
  }

  pub async fn close(self) {
    let _ = tokio::time::timeout(Duration::from_secs(2), self.pc.close()).await;
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  /// Reserve `count` free loopback ports (both TCP for signalling and UDP for RTP).
  fn free_loopback_addrs(count: usize) -> Vec<SocketAddr> {
    let mut addrs = Vec::new();
    let mut held_tcp = Vec::new();
    let mut held_udp = Vec::new();
    while addrs.len() < count {
      let tcp = std::net::TcpListener::bind("127.0.0.1:0").expect("bind ephemeral TCP port");
      let addr = tcp.local_addr().expect("ephemeral TCP address");
      if let Ok(udp) = std::net::UdpSocket::bind(addr) {
        addrs.push(addr);
        held_tcp.push(tcp);
        held_udp.push(udp);
      }
    }
    drop(held_tcp);
    drop(held_udp);
    addrs
  }

  #[test]
  fn parse_rtcp_rr_extracts_fraction_lost_and_jitter() {
    // Minimal RFC 3550 Receiver Report: V=2, P=0, RC=1, PT=201, len=7 words (32 bytes)
    let mut pkt = vec![0u8; 32];
    pkt[0] = (2 << 6) | 1;
    pkt[1] = 201;
    pkt[2..4].copy_from_slice(&7u16.to_be_bytes());
    // Report block starts at byte 8; fraction_lost at byte 8+4 = 12 (64/256 = 0.25)
    pkt[12] = 64;
    // Jitter at bytes 8+12..8+16 = 20..24 (480 ticks = 10 ms at 48 kHz)
    pkt[20..24].copy_from_slice(&480u32.to_be_bytes());
    let (loss, jitter) = parse_rtcp_rr(&pkt).expect("valid RR");
    assert!((loss - 0.25).abs() < 1e-9);
    assert_eq!(jitter, 480);
  }

  #[test]
  fn parse_rtcp_rr_handles_compound_sr_and_rr() {
    // Empty SR (PT=200, RC=0, len=6 words = 28 bytes) followed by RR (PT=201, RC=1, len=7 words = 32 bytes)
    let mut pkt = vec![0u8; 60];
    pkt[0] = 2 << 6;
    pkt[1] = 200;
    pkt[2..4].copy_from_slice(&6u16.to_be_bytes());
    pkt[28] = (2 << 6) | 1;
    pkt[29] = 201;
    pkt[30..32].copy_from_slice(&7u16.to_be_bytes());
    pkt[28 + 12] = 32; // 32/256 = 0.125
    pkt[28 + 20..28 + 24].copy_from_slice(&960u32.to_be_bytes());
    let (loss, jitter) = parse_rtcp_rr(&pkt).expect("compound RR");
    assert!((loss - 0.125).abs() < 1e-9);
    assert_eq!(jitter, 960);
  }

  #[test]
  fn parse_rtcp_rr_rejects_short_or_wrong_version() {
    assert!(parse_rtcp_rr(&[]).is_none());
    assert!(parse_rtcp_rr(&[0u8; 32]).is_none()); // version 0
  }

  #[tokio::test]
  async fn live_webrtc_dynamic_rtp_delivers_xr_voip_metrics() {
    use tokio::sync::mpsc::unbounded_channel;
    let (tx_cli, mut rx_cli) = unbounded_channel();
    let (tx_srv, mut rx_srv) = unbounded_channel();
    let give_up = now_ns() + 10_000_000_000;

    let ports = free_loopback_addrs(3);
    let (sig, srv_bind, cli_bind) = (ports[0], ports[1], ports[2]);

    let srv_task = tokio::spawn(async move {
      RtcCarrier::answer(srv_bind, sig, "audio/opus", 960, tx_srv, false, true, 1000, None, give_up).await
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    let mut cli = RtcCarrier::offer(cli_bind, sig, "audio/opus", 960, tx_cli, false, true, 1000, None, give_up)
      .await
      .expect("client offer");
    let srv = srv_task.await.unwrap().expect("server answer");

    // Send 80 frames across 20ms -> 60ms -> 20ms switch over ~1.6s
    let mut clk = crate::util::RtpClock::new(20_000.0);
    let mut t_us = 0u64;
    for i in 0..75 {
      if i == 30 {
        clk.set_frame_us(60_000.0);
      } else if i == 45 {
        clk.set_frame_us(20_000.0);
      }
      let (seq, _, ts) = clk.step_at_t_us(t_us);
      cli
        .send_frame_dynamic(seq, ts, i == 0, Bytes::from_static(&[0xF8, 0x01, 0x02, 0x03]))
        .await
        .expect("send");
      t_us += if (30..45).contains(&i) { 60_000 } else { 20_000 };
      tokio::time::sleep(Duration::from_millis(20)).await;
    }

    let mut received_seqs = Vec::new();
    let mut received_ts = Vec::new();
    while let Ok(ev) = rx_srv.try_recv() {
      if let Inbound::Frame { seq, rtp_ts, .. } = ev {
        received_seqs.push(seq);
        received_ts.push(rtp_ts);
      }
    }
    assert!(received_seqs.len() >= 70, "got {} frames", received_seqs.len());
    for w in received_seqs.windows(2) {
      assert_eq!(w[1], w[0] + 1, "RTP seq discontinuity: {} -> {}", w[0], w[1]);
    }
    for w in received_ts.windows(2) {
      assert!(w[1] > w[0], "non-monotonic RTP ts: {} -> {}", w[0], w[1]);
    }

    let mut got_xr = false;
    while let Ok(ev) = rx_cli.try_recv() {
      if let Inbound::XrTelemetry { loss_rate, queue_delay_ms, .. } = ev {
        assert!(loss_rate < 0.05);
        assert!(queue_delay_ms < 50.0);
        got_xr = true;
      }
    }
    assert!(got_xr, "expected at least one RFC 3611 RTCP XR VoIP Metrics report at sender");

    cli.close().await;
    srv.close().await;
  }

  #[test]
  fn pack_nack_pairs_roundtrips_scattered_and_burst_losses() {
    let missing = vec![10, 11, 12, 15, 26, 27, 45];
    let pairs = pack_nack_pairs(&missing);
    assert_eq!(pairs.len(), 3);
    let mut decoded: Vec<u16> = Vec::new();
    for p in pairs {
      decoded.extend(p.packet_list());
    }
    let expected: Vec<u16> = missing.into_iter().map(|s| s as u16).collect();
    assert_eq!(decoded, expected);
  }

  #[test]
  fn nack_tracker_generates_on_loss_clears_on_recovery_and_expires_past_deadline() {
    let spec = NackSpec {
      deadline_ms: 240,
      max_retries: 3,
      retry_interval_ms: 75,
    };
    let mut tracker = NackTracker::new(&spec, 960);
    let t0 = 1_000_000_000u64;
    assert!(tracker.observe(0, t0).is_empty());
    assert!(tracker.observe(1, t0 + 20_000_000).is_empty());
    // Packets 2, 3, 4 lost; packet 5 arrives at t0 + 100 ms
    let pairs = tracker.observe(5, t0 + 100_000_000);
    let req: Vec<u16> = pairs.into_iter().flat_map(|p| p.packet_list()).collect();
    assert_eq!(req, vec![2, 3, 4]);
    assert_eq!(tracker.pending_len(), 3);

    // Within retry_interval (50 ms later): no duplicate NACK
    assert!(tracker.collect_due(t0 + 150_000_000).is_empty());

    // Packet 3 recovered via RTX -> removed from missing set
    assert!(tracker.observe(3, t0 + 160_000_000).is_empty());
    assert_eq!(tracker.pending_len(), 2);

    // At t0 + 180 ms (>= 75 ms since last NACK): retries remaining 2 and 4
    let pairs2 = tracker.collect_due(t0 + 180_000_000);
    let req2: Vec<u16> = pairs2.into_iter().flat_map(|p| p.packet_list()).collect();
    assert_eq!(req2, vec![2, 4]);

    // Past 240 ms deadline (t0 + 400 ms): all expired and pruned
    assert!(tracker.collect_due(t0 + 400_000_000).is_empty());
    assert_eq!(tracker.pending_len(), 0);
  }

  #[test]
  fn rtx_buffer_recovers_within_deadline_and_suppresses_expired_and_over_retried() {
    let spec = NackSpec {
      deadline_ms: 240,
      max_retries: 2,
      retry_interval_ms: 75,
    };
    let mut buf = RtxBuffer::new(&spec);
    let t0 = 5_000_000_000u64;
    buf.record(10, 10, 9600, false, Bytes::from_static(&[1, 2, 3]), t0);
    buf.record(11, 11, 10560, false, Bytes::from_static(&[4, 5, 6]), t0 + 20_000_000);

    // Within deadline: attempt 1 & 2 succeed, attempt 3 hits MaxRetries
    assert!(matches!(
      buf.prepare_rtx(10, t0 + 80_000_000),
      RtxAction::Send { attempt: 1, unwrapped_seq: 10, .. }
    ));
    assert!(matches!(
      buf.prepare_rtx(10, t0 + 160_000_000),
      RtxAction::Send { attempt: 2, unwrapped_seq: 10, .. }
    ));
    assert!(matches!(buf.prepare_rtx(10, t0 + 200_000_000), RtxAction::MaxRetries));

    // Past 240 ms deadline: packet 11 suppressed
    assert!(matches!(
      buf.prepare_rtx(11, t0 + 300_000_000),
      RtxAction::ExpiredDeadline
    ));
    // Unknown seq
    assert!(matches!(buf.prepare_rtx(99, t0 + 50_000_000), RtxAction::NotFound));
  }

  #[tokio::test]
  async fn live_webrtc_nack_rtx_recovers_missing_packet_end_to_end() {
    use tokio::sync::mpsc::unbounded_channel;
    let (tx_cli, mut rx_cli) = unbounded_channel();
    let (tx_srv, mut rx_srv) = unbounded_channel();
    let give_up = now_ns() + 10_000_000_000;
    let nack = NackSpec {
      deadline_ms: 1500,
      max_retries: 4,
      retry_interval_ms: 60,
    };

    let ports = free_loopback_addrs(3);
    let (sig, srv_bind, cli_bind) = (ports[0], ports[1], ports[2]);

    let nack_srv = nack.clone();
    let srv_task = tokio::spawn(async move {
      RtcCarrier::answer(srv_bind, sig, "audio/opus", 960, tx_srv, false, false, 1000, Some(nack_srv), give_up).await
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    let mut cli = RtcCarrier::offer(cli_bind, sig, "audio/opus", 960, tx_cli, false, false, 1000, Some(nack), give_up)
      .await
      .expect("client offer");
    let srv = srv_task.await.unwrap().expect("server answer");

    // Send packets 0..10, intentionally withholding packet 4 on the wire while recording it in RTX buffer
    for seq in 0u32..10 {
      let payload = Bytes::from(vec![0xF8, seq as u8, 0xAA, 0xBB]);
      if seq == 4 {
        if let Some(buf) = &mut cli.rtx {
          buf.record(4, 4, 4 * 960, false, payload, now_ns());
        }
      } else {
        cli.send_frame(seq, seq == 0, payload).await.expect("send");
      }
      tokio::time::sleep(Duration::from_millis(20)).await;
    }

    // Service incoming NACK at sender for up to 500 ms
    let mut nack_received = false;
    let mut rtx_sent = false;
    let deadline = tokio::time::Instant::now() + Duration::from_millis(500);
    while tokio::time::Instant::now() < deadline {
      match tokio::time::timeout(Duration::from_millis(50), rx_cli.recv()).await {
        Ok(Some(Inbound::Nack { seqs, recv_ns })) => {
          nack_received = true;
          for s in seqs {
            if let Ok(RtxResult::Sent { unwrapped_seq: 4, .. }) = cli.retransmit(s, recv_ns).await {
              rtx_sent = true;
            }
          }
          if rtx_sent {
            break;
          }
        }
        _ => {}
      }
    }
    tokio::time::sleep(Duration::from_millis(100)).await;

    assert!(nack_received, "sender should receive RFC 4585 RTCP NACK for missing seq 4");
    assert!(rtx_sent, "sender should retransmit seq 4 within 1500 ms deadline");

    let mut received_seqs = Vec::new();
    let mut nack_sent_logged = false;
    while let Ok(ev) = rx_srv.try_recv() {
      match ev {
        Inbound::Frame { seq, .. } => received_seqs.push(seq),
        Inbound::NackSent { .. } => nack_sent_logged = true,
        _ => {}
      }
    }
    assert!(nack_sent_logged, "receiver should emit NackSent event");
    assert!(received_seqs.contains(&4), "receiver should receive retransmitted seq 4; got {:?}", received_seqs);

    cli.close().await;
    srv.close().await;
  }

  #[tokio::test]
  async fn live_webrtc_200ms_xr_feedback_cadence() {
    use tokio::sync::mpsc::unbounded_channel;
    let (tx_cli, mut rx_cli) = unbounded_channel();
    let (tx_srv, _rx_srv) = unbounded_channel();
    let give_up = now_ns() + 10_000_000_000;

    let ports = free_loopback_addrs(3);
    let (sig, srv_bind, cli_bind) = (ports[0], ports[1], ports[2]);

    let srv_task = tokio::spawn(async move {
      RtcCarrier::answer(srv_bind, sig, "audio/opus", 960, tx_srv, false, true, 200, None, give_up).await
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    let mut cli = RtcCarrier::offer(cli_bind, sig, "audio/opus", 960, tx_cli, false, true, 200, None, give_up)
      .await
      .expect("client offer");
    let srv = srv_task.await.unwrap().expect("server answer");

    let mut clk = crate::util::RtpClock::new(20_000.0);
    for i in 0..55 {
      let (seq, _, ts) = clk.step_at_t_us(i * 20_000);
      cli
        .send_frame_dynamic(seq, ts, i == 0, Bytes::from_static(&[0xF8, 0x01, 0x02, 0x03]))
        .await
        .expect("send");
      tokio::time::sleep(Duration::from_millis(20)).await;
    }

    let mut xr_count = 0usize;
    while let Ok(ev) = rx_cli.try_recv() {
      if matches!(ev, Inbound::XrTelemetry { .. }) {
        xr_count += 1;
      }
    }
    assert!(xr_count >= 4, "expected >= 4 RTCP XR reports in ~1.1 s at 200 ms cadence, got {xr_count}");

    cli.close().await;
    srv.close().await;
  }
}

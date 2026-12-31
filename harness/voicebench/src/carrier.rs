//! The three carriers behind one interface.

use crate::moq::MoqCarrier;
use crate::rtc::RtcCarrier;
use crate::ws::WsCarrier;
use anyhow::Result;
use bytes::Bytes;

/// What arrives at an endpoint.
#[derive(Debug, Clone)]
pub enum Inbound {
  /// One complete frame of the pack.
  Frame {
    track: u8,
    /// `NO_UTT` if the carrier does not give the utterance.
    utt: u16,
    /// Frame number in the session, or in the utterance if `utt` is given by an
    /// utterance stream of MOQT. For dynamic WebRTC, this is the unwrapped RTP sequence number.
    seq: u32,
    size: u32,
    crc: u32,
    recv_ns: u64,
    /// Optional 48 kHz RTP timestamp for dynamic WebRTC continuity verification (0 otherwise).
    rtp_ts: u32,
  },
  /// The server tells the client to drop the buffered audio of an utterance.
  Flush { utt: u16, recv_ns: u64 },
  /// The stream of an utterance was reset.
  Reset { utt: u16, recv_ns: u64 },
  /// One frame of user speech (the barge-in).
  Mic { utt: u16, seq: u32, recv_ns: u64 },
  /// Parsed RTCP Receiver Report feedback for dynamic WebRTC adaptation.
  Rtcp {
    fraction_lost: f64,
    #[allow(dead_code)]
    jitter_ticks: u32,
    #[allow(dead_code)]
    recv_ns: u64,
  },
  /// RFC 3611 RTCP XR VoIP Metrics feedback for closed-loop bottleneck-aware steering.
  XrTelemetry {
    loss_rate: f64,
    queue_delay_ms: f64,
    max_burst_ms: f64,
    delivered_kbps: f64,
    recv_ns: u64,
  },
  /// RFC 4585 RTCP Transport-Layer NACK received by sender.
  Nack { seqs: Vec<u16>, recv_ns: u64 },
  /// Receiver sent an RFC 4585 RTCP NACK packet (for event logging).
  NackSent { first_seq: u16, count: u32, send_ns: u64 },
}

pub const MIC_BYTES: usize = 60;
const MIC_MAGIC: u8 = 0xB1;

/// A frame of user speech: a marker, the utterance, the frame number, and filler to the
/// size of an Opus frame at 24 kbit/s.
pub fn mic_payload(utt: u16, seq: u32) -> Bytes {
  let mut payload = vec![0u8; MIC_BYTES];
  payload[0] = MIC_MAGIC;
  payload[1..3].copy_from_slice(&utt.to_le_bytes());
  payload[3..5].copy_from_slice(&(seq as u16).to_le_bytes());
  Bytes::from(payload)
}

pub fn parse_mic(payload: &[u8]) -> (u16, u32) {
  if payload.len() >= 5 && payload[0] == MIC_MAGIC {
    (
      u16::from_le_bytes([payload[1], payload[2]]),
      u16::from_le_bytes([payload[3], payload[4]]) as u32,
    )
  } else {
    (crate::util::NO_UTT, 0)
  }
}

pub enum Carrier {
  Moq(Box<MoqCarrier>),
  Ws(Box<WsCarrier>),
  Rtc(Box<RtcCarrier>),
}

impl Carrier {
  #[allow(clippy::too_many_arguments)]
  pub async fn send_frame(
    &mut self,
    track: u8,
    utt: u16,
    seq: u32,
    idx: u32,
    first_in_utt: bool,
    last_in_utt: bool,
    payload: Bytes,
    sched_ns: u64,
  ) -> Result<()> {
    match self {
      Carrier::Moq(c) => c.send_frame(track, utt, seq, idx, last_in_utt, payload, sched_ns).await,
      Carrier::Ws(c) => c.send_frame(track, utt, seq, payload).await,
      Carrier::Rtc(c) => c.send_frame(seq, first_in_utt, payload).await,
    }
  }

  /// Dynamic WebRTC frame send with explicit monotonic RTP sequence and timestamp.
  pub async fn send_frame_dynamic(
    &mut self,
    rtp_seq: u16,
    rtp_ts: u32,
    first_in_utt: bool,
    payload: Bytes,
  ) -> Result<()> {
    match self {
      Carrier::Rtc(c) => c.send_frame_dynamic(rtp_seq, rtp_ts, first_in_utt, payload).await,
      _ => Ok(()),
    }
  }

  /// Update RTP tick increment after a mid-session packet-duration change.
  pub fn set_rtp_ticks(&mut self, ticks: u32) {
    if let Carrier::Rtc(c) = self {
      c.set_ticks(ticks);
    }
  }

  /// Retransmit one RTP packet requested by RFC 4585 NACK (WebRTC only).
  pub async fn retransmit_rtp(&mut self, seq_u16: u16, now_ns: u64) -> Result<crate::rtc::RtxResult> {
    match self {
      Carrier::Rtc(c) => c.retransmit(seq_u16, now_ns).await,
      _ => Ok(crate::rtc::RtxResult::NoOp),
    }
  }

  /// Server of the downlink: stop the old response on the wire.
  pub async fn cancel(&mut self, utt: u16) -> Result<()> {
    match self {
      Carrier::Moq(c) => {
        c.cancel_utt(utt);
        c.send_flush(utt).await
      }
      Carrier::Ws(c) => c.send_flush(utt).await,
      // A paced RTP sender has nothing to cancel: it stops, and the receiver plays what it has.
      Carrier::Rtc(_) => Ok(()),
    }
  }

  /// Subscriber of the downlink: optionally send QUIC STOP_SENDING on open utterance stream.
  pub fn stop_utt(&mut self, utt: u16) {
    if let Carrier::Moq(c) = self {
      c.stop_utt(utt);
    }
  }

  pub async fn send_mic(&mut self, utt: u16, seq: u32) -> Result<()> {
    match self {
      Carrier::Moq(c) => c.send_mic(utt, seq).await,
      Carrier::Ws(c) => c.send_mic(utt, seq).await,
      Carrier::Rtc(c) => c.send_mic(utt, seq).await,
    }
  }

  pub async fn close(self) {
    match self {
      Carrier::Moq(c) => c.close().await,
      Carrier::Ws(c) => c.close().await,
      Carrier::Rtc(c) => c.close().await,
    }
  }
}

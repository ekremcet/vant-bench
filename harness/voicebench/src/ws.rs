//! WebSocket carrier: binary messages on one TCP connection (no TLS), TCP_NODELAY on.
//!
//! Message: kind u8 (0 frame, 1 flush, 2 user speech), track u8, utt u16, seq u32, payload.
//! All messages of a direction are in one byte stream, thus a lost TCP segment delays
//! each message after it, and a flush message waits behind the audio written before it.

use crate::carrier::{Inbound, mic_payload, parse_mic};
use crate::util::{NO_UTT, crc32, now_ns};
use anyhow::{Context, Result, anyhow};
use bytes::{BufMut, Bytes, BytesMut};
use futures_util::stream::SplitSink;
use futures_util::{SinkExt, StreamExt};
use std::net::SocketAddr;
use std::time::Duration;
use tokio::net::{TcpListener, TcpSocket, TcpStream};
use tokio::sync::mpsc::UnboundedSender;
use tokio::task::JoinHandle;
use tokio_tungstenite::WebSocketStream;
use tokio_tungstenite::tungstenite::Message;

const KIND_FRAME: u8 = 0;
const KIND_FLUSH: u8 = 1;
const KIND_MIC: u8 = 2;

pub struct WsCarrier {
  sink: SplitSink<WebSocketStream<TcpStream>, Message>,
  reader: JoinHandle<()>,
}

fn message(kind: u8, track: u8, utt: u16, seq: u32, payload: &[u8]) -> Message {
  let mut buffer = BytesMut::with_capacity(8 + payload.len());
  buffer.put_u8(kind);
  buffer.put_u8(track);
  buffer.put_u16_le(utt);
  buffer.put_u32_le(seq);
  buffer.put_slice(payload);
  Message::Binary(buffer.freeze())
}

fn start(stream: WebSocketStream<TcpStream>, events: UnboundedSender<Inbound>) -> WsCarrier {
  let (sink, mut source) = stream.split();
  let reader = tokio::spawn(async move {
    while let Some(Ok(message)) = source.next().await {
      let Message::Binary(data) = message else {
        continue;
      };
      if data.len() < 8 {
        continue;
      }
      let recv_ns = now_ns();
      let track = data[1];
      let utt = u16::from_le_bytes([data[2], data[3]]);
      let seq = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
      let payload = &data[8..];
      let event = match data[0] {
        // `seq` is the frame number of the session, thus the utterance is not given here.
        KIND_FRAME => Inbound::Frame {
          track,
          utt: NO_UTT,
          seq,
          size: payload.len() as u32,
          crc: crc32(payload),
          recv_ns,
          rtp_ts: 0,
        },
        KIND_FLUSH => Inbound::Flush { utt, recv_ns },
        KIND_MIC => {
          let (utt, seq) = parse_mic(payload);
          Inbound::Mic { utt, seq, recv_ns }
        }
        _ => continue,
      };
      let _ = events.send(event);
    }
  });
  WsCarrier { sink, reader }
}

impl WsCarrier {
  /// The server: waits for the one connection of the arm.
  pub async fn accept(bind: SocketAddr, events: UnboundedSender<Inbound>) -> Result<Self> {
    let listener = TcpListener::bind(bind).await.with_context(|| format!("listen {bind}"))?;
    let (tcp, _) = listener.accept().await?;
    tcp.set_nodelay(true)?;
    let stream = tokio_tungstenite::accept_async(tcp).await?;
    Ok(start(stream, events))
  }

  /// The client: connects from `bind` (its port identifies the arm), and tries again
  /// until the server listens.
  pub async fn connect(
    bind: SocketAddr,
    peer: SocketAddr,
    events: UnboundedSender<Inbound>,
    give_up_ns: u64,
  ) -> Result<Self> {
    let tcp = loop {
      let socket = TcpSocket::new_v4()?;
      socket.set_reuseaddr(true)?;
      socket.bind(bind).with_context(|| format!("bind {bind}"))?;
      match tokio::time::timeout(Duration::from_secs(3), socket.connect(peer)).await {
        Ok(Ok(tcp)) => break tcp,
        _ if now_ns() > give_up_ns => return Err(anyhow!("no TCP connection to {peer}")),
        _ => tokio::time::sleep(Duration::from_millis(300)).await,
      }
    };
    tcp.set_nodelay(true)?;
    let (stream, _) = tokio_tungstenite::client_async(format!("ws://{peer}/"), tcp).await?;
    Ok(start(stream, events))
  }

  pub async fn send_frame(&mut self, track: u8, utt: u16, seq: u32, payload: Bytes) -> Result<()> {
    self.sink.send(message(KIND_FRAME, track, utt, seq, &payload)).await?;
    Ok(())
  }

  pub async fn send_flush(&mut self, utt: u16) -> Result<()> {
    self.sink.send(message(KIND_FLUSH, 0, utt, 0, &[])).await?;
    Ok(())
  }

  pub async fn send_mic(&mut self, utt: u16, seq: u32) -> Result<()> {
    self.sink.send(message(KIND_MIC, 0, utt, seq, &mic_payload(utt, seq))).await?;
    Ok(())
  }

  pub async fn close(mut self) {
    let _ = tokio::time::timeout(Duration::from_secs(2), self.sink.close()).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    self.reader.abort();
  }
}

//! MOQT draft-22 carrier: publisher and subscriber of one arm through a relay.
//!
//! The session setup follows the client application of the moqtail project (each side
//! opens one unidirectional control stream; SETUP is the first message on it). The data
//! plane uses only the wire types of the moqtail library:
//!
//! - `stream` track, group = frame: one QUIC stream for each frame (subgroup header, one
//!   object, FIN in one write). A lost packet delays only its frame. A frame that is
//!   not acknowledged at its deadline gets RESET_STREAM (DELIVERY_TIMEOUT), thus QUIC
//!   stops the retransmission of old speech.
//! - `stream` track, group = frame, `group_frames` = K > 1: K frames in sequence are one
//!   group on one QUIC stream (group ID = frame number / K, object ID = frame number mod K).
//!   Each frame is written at its send time: the first one opens the stream (subgroup
//!   header and object), the next ones add one object each, and frame K - 1 (or the last
//!   frame of a clip) ends the stream with FIN. A lost packet delays the later frames of
//!   its group. The stream gets RESET_STREAM (DELIVERY_TIMEOUT) if it is not acknowledged
//!   `deadline_ms` after the send time of its first frame. A group that the end of a clip
//!   cuts continues in a second subgroup (subgroup ID = its first object ID) on a new stream.
//! - `stream` track, group = utterance: one QUIC stream for each utterance, one object
//!   for each frame. A cancelled utterance gets RESET_STREAM (CANCELLED).
//! - `datagram` track: one OBJECT_DATAGRAM for each frame, with no retransmission.

use crate::carrier::{Inbound, mic_payload, parse_mic};
use crate::util::{EventLog, MoqSubscriberSpec, NO_UTT, QuicSpec, TrackSpec, crc32, group_object, kind, now_ns, seq_of};
use anyhow::{Context, Result, anyhow, bail};
use bytes::{Buf, Bytes, BytesMut};
use moqtail::model::common::reason_phrase::ReasonPhrase;
use moqtail::model::common::tuple::{Tuple, TupleField};
use moqtail::model::control::constant::{GroupOrder, PublishDoneStatusCode};
use moqtail::model::control::control_message::{ControlMessage, ControlMessageTrait};
use moqtail::model::control::publish::Publish;
use moqtail::model::control::publish_done::PublishDone;
use moqtail::model::control::request_ok::RequestOk;
use moqtail::model::control::setup::{Setup, SetupSender};
use moqtail::model::control::subscribe::Subscribe;
use moqtail::model::data::datagram::Datagram;
use moqtail::model::data::subgroup_header::SubgroupHeader;
use moqtail::model::data::subgroup_object::SubgroupObject;
use moqtail::model::error::ParseError;
use moqtail::model::parameter::location_filter::LocationFilter;
use moqtail::model::parameter::message_parameter::MessageParameter;
use moqtail::model::parameter::setup_option::SetupOption;
use moqtail::transport::connection::{TransportConnection, TransportRecvStream, TransportSendStream};
use moqtail::transport::control_stream_handler::ControlStreamHandler;
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use wtransport::quinn;
use wtransport::quinn::congestion::{BbrConfig, CubicConfig};
use wtransport::quinn::{TransportConfig, VarInt};
use wtransport::tls;

const MOQT_VERSION: &str = "moqt-22";
const RESET_CANCELLED: u64 = 0x1;
const RESET_DELIVERY_TIMEOUT: u64 = 0x2;

/// What a subscribed track carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemoteKind {
  /// Frames of track `n` of the pack.
  Data(u8),
  /// Flush messages of the downlink server.
  Ctl,
  /// User speech frames of the downlink client (the barge-in).
  Mic,
}

#[derive(Debug, Clone)]
pub struct RemoteTrack {
  pub namespace: String,
  pub name: String,
  pub kind: RemoteKind,
  /// The group of an object is its utterance (and the object ID is the frame in it).
  pub group_is_utt: bool,
  /// Frames in one group of a frame track (`TrackSpec::group_frames`).
  pub group_frames: usize,
}

#[derive(Debug, Clone)]
pub struct LocalTrack {
  pub namespace: String,
  pub spec: TrackSpec,
}

struct OpenGroup {
  stream: TransportSendStream,
  previous_object: Option<u64>,
  /// Stream of a track with `group_frames` > 1: absolute time of its reset (0 = no limit).
  deadline_ns: u64,
  /// Stream of a track with `group_frames` > 1: (track, utt, seq) of its first frame.
  log_key: (u8, u16, u32),
}

pub struct MoqCarrier {
  conn: Arc<TransportConnection>,
  local: Vec<LocalTrack>,
  open: HashMap<(usize, u64), OpenGroup>,
  recv_utt_stops: Arc<std::sync::Mutex<HashMap<u16, Vec<oneshot::Sender<u64>>>>>,
  done: Vec<oneshot::Sender<u64>>,
  holders: Vec<JoinHandle<()>>,
  tasks: Vec<JoinHandle<()>>,
  streams: Vec<u64>,
  log: Arc<EventLog>,
  mic_seq: u64,
  ctl_seq: u64,
}

struct MoqtUrl {
  authority: String,
  path: String,
}

fn parse_url(url: &str) -> Result<MoqtUrl> {
  let rest = url
    .strip_prefix("moqt://")
    .ok_or_else(|| anyhow!("the relay URL must start with moqt://: {url}"))?;
  let (authority, path) = match rest.find('/') {
    Some(at) => (&rest[..at], &rest[at..]),
    None => (rest, ""),
  };
  Ok(MoqtUrl {
    authority: authority.to_string(),
    path: path.to_string(),
  })
}

pub fn parse_group_order(name: &str) -> Result<GroupOrder> {
  match name.to_ascii_lowercase().as_str() {
    "ascending" => Ok(GroupOrder::Ascending),
    "descending" => Ok(GroupOrder::Descending),
    other => bail!("unknown MOQT group_order {other:?}; use ascending or descending"),
  }
}

pub fn parse_location_filter(name: &str) -> Result<LocationFilter> {
  match name.to_ascii_lowercase().as_str() {
    "next_object" => Ok(LocationFilter::NextObject),
    "none" => Ok(LocationFilter::None),
    "latest_group" | "relative_start_0" => Ok(LocationFilter::RelativeStart { start_group: 0 }),
    "current_group" | "relative_start_1" => Ok(LocationFilter::RelativeStart { start_group: 1 }),
    other => bail!("unknown MOQT location_filter {other:?}; use next_object, none, latest_group, or current_group"),
  }
}

pub fn build_subscribe_parameters(sub: &MoqSubscriberSpec) -> Result<Vec<MessageParameter>> {
  let mut params = vec![
    MessageParameter::new_subscriber_priority(sub.subscriber_priority),
    MessageParameter::new_group_order(parse_group_order(&sub.group_order)?),
    MessageParameter::new_location_filter(parse_location_filter(&sub.location_filter)?),
    MessageParameter::new_forward(true),
  ];
  if let Some(ms) = sub.delivery_timeout_ms {
    if ms > 0 {
      params.push(MessageParameter::new_object_delivery_timeout(ms));
    }
  }
  Ok(params)
}

pub fn transport_config(cc: &str, quic: &QuicSpec) -> Result<TransportConfig> {
  let mut config = TransportConfig::default();
  match cc {
    "bbr" => config.congestion_controller_factory(Arc::new(BbrConfig::default())),
    "cubic" => config.congestion_controller_factory(Arc::new(CubicConfig::default())),
    other => bail!("unknown congestion controller {other}"),
  };
  // One stream for each frame: the stream credit must not limit the peer.
  config.max_concurrent_uni_streams(VarInt::from_u32(quic.max_concurrent_uni_streams));
  config.max_concurrent_bidi_streams(VarInt::from_u32(quic.max_concurrent_bidi_streams));
  if quic.keep_alive_ms > 0 {
    config.keep_alive_interval(Some(Duration::from_millis(quic.keep_alive_ms)));
  }
  if quic.max_idle_timeout_ms > 0 {
    config.max_idle_timeout(Some(Duration::from_millis(quic.max_idle_timeout_ms).try_into()?));
  }
  if let Some(rtt_ms) = quic.initial_rtt_ms {
    if rtt_ms > 0 {
      config.initial_rtt(Duration::from_millis(rtt_ms));
    }
  }
  if let Some(rx_buf) = quic.datagram_receive_buffer_size {
    config.datagram_receive_buffer_size(Some(rx_buf));
  }
  if let Some(tx_buf) = quic.datagram_send_buffer_size {
    config.datagram_send_buffer_size(tx_buf);
  }
  Ok(config)
}

async fn connect(
  url: &str,
  bind: SocketAddr,
  cc: &str,
  quic: &QuicSpec,
) -> Result<(Arc<TransportConnection>, JoinHandle<()>)> {
  let url = parse_url(url)?;
  let remote: SocketAddr = url.authority.parse().context("relay address")?;
  let mut tls = tls::client::build_default_tls_config(
    Arc::new(tls::rustls::RootCertStore::empty()),
    Some(Arc::new(tls::client::NoServerVerification::new())),
  );
  tls.alpn_protocols = vec![MOQT_VERSION.as_bytes().to_vec()];
  let crypto = quinn::crypto::rustls::QuicClientConfig::try_from(tls)?;
  let mut client_config = quinn::ClientConfig::new(Arc::new(crypto));
  client_config.transport_config(Arc::new(transport_config(cc, quic)?));
  let endpoint = quinn::Endpoint::client(bind).with_context(|| format!("bind {bind}"))?;
  let host = remote.ip().to_string();
  let connection = endpoint.connect_with(client_config, remote, &host)?.await?;
  let conn = Arc::new(TransportConnection::Quic(connection));

  // Raw QUIC has no HTTP request, thus CLIENT_SETUP carries the authority and the path.
  let options = vec![
    SetupOption::new_authority(url.authority.clone())
      .try_into()
      .map_err(|e| anyhow!("AUTHORITY option: {e:?}"))?,
    SetupOption::new_path(url.path.clone())
      .try_into()
      .map_err(|e| anyhow!("PATH option: {e:?}"))?,
  ];
  let mut send = conn.open_uni().await.map_err(|e| anyhow!("{e:?}"))?;
  let setup = Setup::new(options)
    .serialize()
    .map_err(|e| anyhow!("CLIENT_SETUP: {e:?}"))?;
  send
    .write_all(&setup)
    .await
    .map_err(|e| anyhow!("CLIENT_SETUP write: {e:?}"))?;
  let recv = conn.accept_uni().await.map_err(|e| anyhow!("{e:?}"))?;
  let mut control = ControlStreamHandler::new(send, recv);
  let server_setup = control
    .read_setup()
    .await
    .map_err(|e| anyhow!("no SERVER_SETUP: {e:?}"))?;
  server_setup
    .validate_incoming(SetupSender::Server, conn.kind())
    .map_err(|e| anyhow!("invalid SERVER_SETUP: {e:?}"))?;
  // The control stream stays open for the session.
  let control_task = tokio::spawn(async move { while control.next_message().await.is_ok() {} });
  Ok((conn, control_task))
}

fn forward_parameter(parameters: &[MessageParameter]) -> Option<bool> {
  parameters.iter().find_map(|p| match p {
    MessageParameter::Forward { forward } => Some(*forward),
    _ => None,
  })
}

async fn publish_track(
  conn: &TransportConnection,
  track: &LocalTrack,
  request_id: u64,
  alias: u64,
) -> Result<ControlStreamHandler> {
  let publish = Publish::new(
    request_id,
    Tuple::from_utf8_path(&track.namespace),
    TupleField::from_utf8(&track.spec.name),
    alias,
    vec![MessageParameter::new_forward(true)],
    vec![],
  );
  let (send, recv) = conn.open_bi().await.map_err(|e| anyhow!("{e:?}"))?;
  let mut request = ControlStreamHandler::new(send, recv);
  request
    .send(&ControlMessage::Publish(Box::new(publish)))
    .await
    .map_err(|e| anyhow!("PUBLISH {}: {e:?}", track.spec.name))?;
  match request.next_message().await {
    Ok(ControlMessage::RequestOk(_)) => Ok(request),
    Ok(other) => bail!("PUBLISH {} got {other:?}", track.spec.name),
    Err(e) => bail!("PUBLISH {} got no answer: {e:?}", track.spec.name),
  }
}

/// Holds the request stream of a PUBLISH, answers REQUEST_UPDATE, and sends PUBLISH_DONE at the end.
async fn hold_request(mut request: ControlStreamHandler, done: oneshot::Receiver<u64>) {
  tokio::pin!(done);
  let mut readable = true;
  let streams = loop {
    tokio::select! {
      count = &mut done => break count.unwrap_or(0),
      message = request.next_message(), if readable => match message {
        Ok(ControlMessage::RequestUpdate(update)) => {
          let _ = forward_parameter(&update.parameters);
          let _ = request.send_impl(&RequestOk::new(vec![])).await;
        }
        Ok(_) => {}
        Err(_) => readable = false,
      },
    }
  };
  let reason = ReasonPhrase::try_new("done".to_string()).expect("short reason");
  let message = PublishDone::new(PublishDoneStatusCode::TrackEnded, streams, reason);
  if request
    .send(&ControlMessage::PublishDone(Box::new(message)))
    .await
    .is_ok()
  {
    request.finish().await;
  }
}

/// Sends SUBSCRIBE until the relay accepts it (the publisher of the track can be late).
async fn subscribe_track(
  conn: &TransportConnection,
  track: &RemoteTrack,
  sub_spec: &MoqSubscriberSpec,
  next_request: &mut u64,
  give_up_ns: u64,
) -> Result<(u64, ControlStreamHandler)> {
  let params = build_subscribe_parameters(sub_spec)?;
  loop {
    let last;
    let request_id = *next_request;
    *next_request += 2;
    let subscribe = Subscribe::new(
      request_id,
      Tuple::from_utf8_path(&track.namespace),
      TupleField::from_utf8(&track.name),
      params.clone(),
    );
    let (send, recv) = conn.open_bi().await.map_err(|e| anyhow!("{e:?}"))?;
    let mut request = ControlStreamHandler::new(send, recv);
    request
      .send(&ControlMessage::Subscribe(Box::new(subscribe)))
      .await
      .map_err(|e| anyhow!("SUBSCRIBE {}: {e:?}", track.name))?;
    match tokio::time::timeout(Duration::from_secs(12), request.next_message()).await {
      Ok(Ok(ControlMessage::SubscribeOk(ok))) => return Ok((ok.track_alias, request)),
      Ok(Ok(other)) => last = format!("{other:?}"),
      Ok(Err(e)) => last = format!("{e:?}"),
      Err(_) => last = "no answer in 12 s".to_string(),
    }
    if now_ns() > give_up_ns {
      bail!("SUBSCRIBE {}/{}: {last}", track.namespace, track.name);
    }
    tokio::time::sleep(Duration::from_millis(300)).await;
  }
}

/// Reads one subgroup stream. It waits with no time limit.
struct StreamReader {
  stream: TransportRecvStream,
  buffer: BytesMut,
  header: Option<SubgroupHeader>,
  previous_object: Option<u64>,
  chunk: Box<[u8; 8192]>,
}

struct Received {
  alias: u64,
  group: u64,
  object: u64,
  payload: Bytes,
}

impl StreamReader {
  fn new(stream: TransportRecvStream) -> Self {
    Self {
      stream,
      buffer: BytesMut::new(),
      header: None,
      previous_object: None,
      chunk: Box::new([0u8; 8192]),
    }
  }

  fn parse(&mut self) -> Result<Option<Received>> {
    loop {
      if self.buffer.is_empty() {
        return Ok(None);
      }
      let mut view = self.buffer.clone().freeze();
      let before = view.remaining();
      let Some(header) = self.header else {
        match SubgroupHeader::deserialize(&mut view) {
          Ok(header) => {
            self.buffer.advance(before - view.remaining());
            self.header = Some(header);
            continue;
          }
          Err(ParseError::NotEnoughBytes { .. }) => return Ok(None),
          Err(e) => bail!("subgroup header: {e:?}"),
        }
      };
      let has_properties = header.header_type.has_properties();
      match SubgroupObject::deserialize(&mut view, &self.previous_object, has_properties) {
        Ok(object) => {
          self.buffer.advance(before - view.remaining());
          self.previous_object = Some(object.object_id);
          if let Some(payload) = object.payload {
            return Ok(Some(Received {
              alias: header.track_alias,
              group: header.group_id,
              object: object.object_id,
              payload,
            }));
          }
        }
        Err(ParseError::NotEnoughBytes { .. }) => return Ok(None),
        Err(e) => bail!("subgroup object: {e:?}"),
      }
    }
  }

  /// `Ok(None)`: the stream ended with FIN. `Err`: reset, or a parse error.
  async fn next(&mut self) -> Result<Option<Received>> {
    loop {
      if let Some(received) = self.parse()? {
        return Ok(Some(received));
      }
      match self.stream.read(&mut self.chunk[..]).await {
        Ok(Some(n)) => self.buffer.extend_from_slice(&self.chunk[..n]),
        Ok(None) => return Ok(None),
        Err(e) => bail!("stream read: {e:?}"),
      }
    }
  }

  /// Send QUIC STOP_SENDING on the underlying receive stream.
  fn stop(self, code: u64) {
    self.stream.stop(code);
  }
}

fn deliver(remote: &RemoteTrack, group: u64, object: u64, payload: &Bytes, events: &UnboundedSender<Inbound>) {
  let recv_ns = now_ns();
  let event = match remote.kind {
    RemoteKind::Data(track) => {
      let (utt, seq) = if remote.group_is_utt {
        (group as u16, object as u32)
      } else {
        (NO_UTT, seq_of(group, object, remote.group_frames))
      };
      Inbound::Frame {
        track,
        utt,
        seq,
        size: payload.len() as u32,
        crc: crc32(payload),
        recv_ns,
        rtp_ts: 0,
      }
    }
    RemoteKind::Ctl => Inbound::Flush {
      utt: if payload.len() >= 2 {
        u16::from_le_bytes([payload[0], payload[1]])
      } else {
        NO_UTT
      },
      recv_ns,
    },
    RemoteKind::Mic => {
      let (utt, seq) = parse_mic(payload);
      Inbound::Mic { utt, seq, recv_ns }
    }
  };
  let _ = events.send(event);
}

impl MoqCarrier {
  #[allow(clippy::too_many_arguments)]
  pub async fn connect(
    relay: &str,
    bind: SocketAddr,
    cc: &str,
    quic: &QuicSpec,
    sub_spec: &MoqSubscriberSpec,
    local: Vec<LocalTrack>,
    remote: Vec<RemoteTrack>,
    events: UnboundedSender<Inbound>,
    log: Arc<EventLog>,
    give_up_ns: u64,
  ) -> Result<Self> {
    let (conn, control_task) = connect(relay, bind, cc, quic).await?;
    let mut tasks = vec![control_task];
    let mut next_request = 0u64;

    // PUBLISH first: a subscriber of the peer can then find the track.
    let mut holders = Vec::new();
    let mut done = Vec::new();
    for (index, track) in local.iter().enumerate() {
      let request = publish_track(&conn, track, next_request, index as u64 + 1).await?;
      next_request += 2;
      let (tx, rx) = oneshot::channel();
      holders.push(tokio::spawn(hold_request(request, rx)));
      done.push(tx);
    }

    let aliases: Arc<std::sync::Mutex<HashMap<u64, RemoteTrack>>> = Arc::default();
    let recv_utt_stops: Arc<std::sync::Mutex<HashMap<u16, Vec<oneshot::Sender<u64>>>>> = Arc::default();
    if !remote.is_empty() {
      // The accept loops start before the first SUBSCRIBE: no object waits for them.
      let accept_conn = conn.clone();
      let accept_aliases = aliases.clone();
      let accept_events = events.clone();
      let accept_stops = recv_utt_stops.clone();
      let stop_after_ms = sub_spec.stop_sending_after_ms.filter(|&ms| ms > 0);
      let track_utt_cancel = sub_spec.stop_sending_on_cancel;
      tasks.push(tokio::spawn(async move {
        while let Ok(stream) = accept_conn.accept_uni().await {
          let aliases = accept_aliases.clone();
          let events = accept_events.clone();
          let stops = accept_stops.clone();
          tokio::spawn(async move {
            let mut reader = StreamReader::new(stream);
            let mut track: Option<RemoteTrack> = None;
            let mut cancel_rx: Option<oneshot::Receiver<u64>> = None;
            let deadline = stop_after_ms.map(|ms| tokio::time::Instant::now() + Duration::from_millis(ms));
            loop {
              let next_res = match (deadline, cancel_rx.as_mut()) {
                (Some(dl), Some(rx)) => tokio::select! {
                  res = reader.next() => Ok(res),
                  _ = tokio::time::sleep_until(dl) => Err(RESET_DELIVERY_TIMEOUT),
                  code = rx => Err(code.unwrap_or(RESET_CANCELLED)),
                },
                (Some(dl), None) => tokio::select! {
                  res = reader.next() => Ok(res),
                  _ = tokio::time::sleep_until(dl) => Err(RESET_DELIVERY_TIMEOUT),
                },
                (None, Some(rx)) => tokio::select! {
                  res = reader.next() => Ok(res),
                  code = rx => Err(code.unwrap_or(RESET_CANCELLED)),
                },
                (None, None) => Ok(reader.next().await),
              };
              match next_res {
                Err(stop_code) => {
                  let header_group = reader.header.as_ref().map(|h| h.group_id);
                  reader.stop(stop_code);
                  if let (Some(group_id), Some(remote)) = (header_group, &track) {
                    if remote.group_is_utt && stop_code == RESET_CANCELLED {
                      let _ = events.send(Inbound::Reset {
                        utt: group_id as u16,
                        recv_ns: now_ns(),
                      });
                    }
                  }
                  break;
                }
                Ok(Ok(Some(received))) => {
                  if track.is_none() {
                    track = aliases.lock().expect("alias lock").get(&received.alias).cloned();
                    if track_utt_cancel {
                      if let Some(remote) = &track {
                        if remote.group_is_utt {
                          let (tx, rx) = oneshot::channel();
                          stops
                            .lock()
                            .expect("stop lock")
                            .entry(received.group as u16)
                            .or_default()
                            .push(tx);
                          cancel_rx = Some(rx);
                        }
                      }
                    }
                  }
                  if let Some(remote) = &track {
                    deliver(remote, received.group, received.object, &received.payload, &events);
                  }
                }
                Ok(Ok(None)) => break,
                Ok(Err(_)) => {
                  // A reset stream. For an utterance stream it is the cancel signal.
                  if let (Some(header), Some(remote)) = (reader.header, &track) {
                    if remote.group_is_utt {
                      let _ = events.send(Inbound::Reset {
                        utt: header.group_id as u16,
                        recv_ns: now_ns(),
                      });
                    }
                  }
                  break;
                }
              }
            }
          });
        }
      }));
      let datagram_conn = conn.clone();
      let datagram_aliases = aliases.clone();
      let datagram_events = events.clone();
      tasks.push(tokio::spawn(async move {
        while let Ok(mut bytes) = datagram_conn.receive_datagram().await {
          let Ok(datagram) = Datagram::deserialize(&mut bytes) else {
            continue;
          };
          let remote = datagram_aliases
            .lock()
            .expect("alias lock")
            .get(&datagram.track_alias)
            .cloned();
          if let (Some(remote), Some(payload)) = (remote, datagram.payload) {
            deliver(&remote, datagram.group_id, datagram.object_id, &payload, &datagram_events);
          }
        }
      }));
    }
    for track in &remote {
      let (alias, mut request) = subscribe_track(&conn, track, sub_spec, &mut next_request, give_up_ns).await?;
      aliases.lock().expect("alias lock").insert(alias, track.clone());
      // The request stream stays open for the subscription.
      tasks.push(tokio::spawn(async move { while request.next_message().await.is_ok() {} }));
    }

    let streams = vec![0; local.len()];
    Ok(Self {
      conn,
      local,
      open: HashMap::new(),
      recv_utt_stops,
      done,
      holders,
      tasks,
      streams,
      log,
      mic_seq: 0,
      ctl_seq: 0,
    })
  }

  fn find_local(&self, name: &str) -> Option<usize> {
    self.local.iter().position(|t| t.spec.name == name)
  }

  /// Sends one object on local track `index`. `deadline_ns`: absolute time of the reset
  /// of a frame stream that is not acknowledged (0 = no limit).
  #[allow(clippy::too_many_arguments)]
  async fn send_object(
    &mut self,
    index: usize,
    group: u64,
    object: u64,
    last_in_group: bool,
    payload: Bytes,
    deadline_ns: u64,
    log_key: (u8, u16, u32),
  ) -> Result<()> {
    let spec = self.local[index].spec.clone();
    let alias = index as u64 + 1;
    if spec.delivery == "datagram" {
      let datagram = Datagram::new(alias, group, object, spec.priority, payload);
      let bytes = datagram.serialize().map_err(|e| anyhow!("datagram: {e:?}"))?;
      return self.conn.send_datagram(bytes).map_err(|e| anyhow!("datagram: {e:?}"));
    }

    let per_frame = spec.group != "utt";
    let key = (index, group);
    if !self.open.contains_key(&key) {
      let stream = self.conn.open_uni().await.map_err(|e| anyhow!("{e:?}"))?;
      // quinn sends the stream with the highest value first; MOQT: the lowest value first.
      stream.set_priority(-(spec.priority as i32));
      self.streams[index] += 1;
      self.open.insert(
        key,
        OpenGroup {
          stream,
          previous_object: None,
          deadline_ns: 0,
          log_key,
        },
      );
    }
    let first = self.open[&key].previous_object.is_none();
    let mut buffer = BytesMut::with_capacity(payload.len() + 24);
    if first {
      // Explicit subgroup ID 0, with properties, as the moqtail client sends it.
      let header = SubgroupHeader::new_with_explicit_id(alias, group, 0, Some(spec.priority), true, true, object == 0);
      buffer.extend_from_slice(&header.serialize(None).map_err(|e| anyhow!("subgroup header: {e:?}"))?);
    }
    let entry = self.open.get_mut(&key).expect("open group");
    let wire = SubgroupObject {
      object_id: object,
      properties: Some(Vec::new()),
      object_status: None,
      payload: Some(payload),
    }
    .serialize(entry.previous_object, true)
    .map_err(|e| anyhow!("object: {e:?}"))?;
    buffer.extend_from_slice(&wire);
    entry.previous_object = Some(object);
    // One write for the header and the object, and FIN with no await between: one packet.
    let result = entry.stream.write_all(&buffer).await;
    if let Err(e) = result {
      self.open.remove(&key);
      bail!("stream write: {e:?}");
    }
    if last_in_group || per_frame {
      let mut group_state = self.open.remove(&key).expect("open group");
      let _ = group_state.stream.finish().await;
      if per_frame && deadline_ns > 0 {
        let log = self.log.clone();
        tokio::spawn(async move {
          let wait = Duration::from_nanos(deadline_ns.saturating_sub(now_ns()));
          let outcome = tokio::select! {
            code = group_state.stream.stopped() => if code.is_some() { 3 } else { 0 },
            _ = tokio::time::sleep(wait) => {
              let _ = group_state.stream.reset(RESET_DELIVERY_TIMEOUT);
              1
            }
          };
          log.ev(kind::STREAM_DONE, log_key.0, log_key.1, log_key.2, now_ns(), 0, outcome, 0);
        });
      }
    }
    Ok(())
  }

  /// The end of a stream of a track with `group_frames` > 1: FIN, then the wait for the
  /// acknowledgement of all its data or for its deadline (one STREAM_DONE record, with the
  /// first frame of the stream).
  async fn finish_group(&mut self, key: (usize, u64)) {
    let Some(mut state) = self.open.remove(&key) else {
      return;
    };
    let _ = state.stream.finish().await;
    if state.deadline_ns == 0 {
      return;
    }
    let log = self.log.clone();
    tokio::spawn(async move {
      let wait = Duration::from_nanos(state.deadline_ns.saturating_sub(now_ns()));
      let outcome = tokio::select! {
        code = state.stream.stopped() => if code.is_some() { 3 } else { 0 },
        _ = tokio::time::sleep(wait) => {
          let _ = state.stream.reset(RESET_DELIVERY_TIMEOUT);
          1
        }
      };
      let (track, utt, seq) = state.log_key;
      log.ev(kind::STREAM_DONE, track, utt, seq, now_ns(), 0, outcome, 0);
    });
  }

  /// Sends one frame of a `stream` track with `group_frames` > 1 (see the module text).
  async fn send_grouped(
    &mut self,
    index: usize,
    seq: u32,
    last_in_clip: bool,
    payload: Bytes,
    sched_ns: u64,
    log_key: (u8, u16, u32),
  ) -> Result<()> {
    let spec = self.local[index].spec.clone();
    let alias = index as u64 + 1;
    let frames = spec.group_frames as u64;
    let (group, object) = group_object(seq, spec.group_frames);
    let key = (index, group);
    // A stream that is open at its deadline: reset it. The frame then starts a new subgroup.
    if let Some(state) = self.open.get_mut(&key) {
      if state.deadline_ns > 0 && now_ns() >= state.deadline_ns {
        let _ = state.stream.reset(RESET_DELIVERY_TIMEOUT);
        let (track, utt, first) = state.log_key;
        self.log.ev(kind::STREAM_DONE, track, utt, first, now_ns(), 0, 1, 0);
        self.open.remove(&key);
      }
    }
    let mut buffer = BytesMut::with_capacity(payload.len() + 24);
    if !self.open.contains_key(&key) {
      let stream = self.conn.open_uni().await.map_err(|e| anyhow!("{e:?}"))?;
      stream.set_priority(-(spec.priority as i32));
      self.streams[index] += 1;
      // Explicit subgroup ID = the first object of the stream (0 for a full group). The
      // header does not claim the end of the group: the end of a clip can cut the group.
      let header = SubgroupHeader::new_with_explicit_id(alias, group, object, Some(spec.priority), true, false, true);
      buffer.extend_from_slice(&header.serialize(None).map_err(|e| anyhow!("subgroup header: {e:?}"))?);
      let deadline_ns = if spec.deadline_ms > 0 {
        sched_ns + spec.deadline_ms * 1_000_000
      } else {
        0
      };
      self.open.insert(
        key,
        OpenGroup {
          stream,
          previous_object: None,
          deadline_ns,
          log_key,
        },
      );
    }
    let entry = self.open.get_mut(&key).expect("open group");
    let wire = SubgroupObject {
      object_id: object,
      properties: Some(Vec::new()),
      object_status: None,
      payload: Some(payload),
    }
    .serialize(entry.previous_object, true)
    .map_err(|e| anyhow!("object: {e:?}"))?;
    buffer.extend_from_slice(&wire);
    entry.previous_object = Some(object);
    // One write for each frame, at its send time: the sender adds no delay.
    if let Err(e) = entry.stream.write_all(&buffer).await {
      self.open.remove(&key);
      bail!("stream write: {e:?}");
    }
    if object + 1 == frames || last_in_clip {
      self.finish_group(key).await;
    }
    Ok(())
  }

  /// Sends one frame of the pack on its track.
  #[allow(clippy::too_many_arguments)]
  pub async fn send_frame(
    &mut self,
    track: u8,
    utt: u16,
    seq: u32,
    idx: u32,
    last_in_utt: bool,
    payload: Bytes,
    sched_ns: u64,
  ) -> Result<()> {
    let index = track as usize;
    let spec = &self.local[index].spec;
    let deadline_ns = if spec.deadline_ms > 0 {
      sched_ns + spec.deadline_ms * 1_000_000
    } else {
      0
    };
    if spec.group == "utt" {
      self
        .send_object(index, utt as u64, idx as u64, last_in_utt, payload, 0, (track, utt, seq))
        .await
    } else if spec.group_frames > 1 && spec.delivery == "stream" {
      self
        .send_grouped(index, seq, last_in_utt, payload, sched_ns, (track, utt, seq))
        .await
    } else {
      self
        .send_object(index, seq as u64, 0, true, payload, deadline_ns, (track, utt, seq))
        .await
    }
  }

  /// Resets the open streams of an utterance (the old response).
  pub fn cancel_utt(&mut self, utt: u16) {
    let keys: Vec<(usize, u64)> = self
      .open
      .keys()
      .filter(|(index, group)| self.local[*index].spec.group == "utt" && *group == utt as u64)
      .copied()
      .collect();
    for key in keys {
      if let Some(mut group) = self.open.remove(&key) {
        let _ = group.stream.reset(RESET_CANCELLED);
      }
    }
  }

  /// Subscriber-initiated QUIC STOP_SENDING for any open receive streams of `utt`.
  pub fn stop_utt(&mut self, utt: u16) {
    if let Some(senders) = self.recv_utt_stops.lock().expect("stop lock").remove(&utt) {
      for tx in senders {
        let _ = tx.send(RESET_CANCELLED);
      }
    }
  }

  pub async fn send_flush(&mut self, utt: u16) -> Result<()> {
    let Some(index) = self.find_local("ctl") else {
      return Ok(());
    };
    let group = self.ctl_seq;
    self.ctl_seq += 1;
    let payload = Bytes::copy_from_slice(&utt.to_le_bytes());
    self
      .send_object(index, group, 0, true, payload, 0, (0, utt, 0))
      .await
  }

  pub async fn send_mic(&mut self, utt: u16, seq: u32) -> Result<()> {
    let Some(index) = self.find_local("mic") else {
      return Ok(());
    };
    let group = self.mic_seq;
    self.mic_seq += 1;
    let deadline_ns = now_ns() + self.local[index].spec.deadline_ms * 1_000_000;
    self
      .send_object(index, group, 0, true, mic_payload(utt, seq), deadline_ns, (255, utt, seq))
      .await
  }

  pub async fn close(mut self) {
    // A group that is open at the end of the session (a run that is shorter than the pack).
    let grouped: Vec<(usize, u64)> = self
      .open
      .keys()
      .filter(|(index, _)| self.local[*index].spec.group != "utt" && self.local[*index].spec.group_frames > 1)
      .copied()
      .collect();
    for key in grouped {
      self.finish_group(key).await;
    }
    for (sender, streams) in self.done.drain(..).zip(self.streams.iter()) {
      let _ = sender.send(*streams);
    }
    for holder in self.holders.drain(..) {
      let _ = tokio::time::timeout(Duration::from_secs(2), holder).await;
    }
    tokio::time::sleep(Duration::from_millis(300)).await;
    for task in &self.tasks {
      task.abort();
    }
    self.conn.close(0u32, b"done");
    tokio::time::sleep(Duration::from_millis(200)).await;
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn subscribe_parameters_match_defaults_and_custom_overrides() {
    let default_params = build_subscribe_parameters(&MoqSubscriberSpec::default()).unwrap();
    assert_eq!(default_params.len(), 4);
    assert!(matches!(
      default_params[0],
      MessageParameter::SubscriberPriority { priority: 128 }
    ));
    assert!(matches!(
      default_params[1],
      MessageParameter::GroupOrder {
        order: GroupOrder::Ascending
      }
    ));
    assert!(matches!(
      default_params[2],
      MessageParameter::LocationFilter {
        filter: LocationFilter::NextObject
      }
    ));

    let custom = MoqSubscriberSpec {
      subscriber_priority: 16,
      group_order: "descending".to_string(),
      location_filter: "latest_group".to_string(),
      delivery_timeout_ms: Some(240),
      stop_sending_after_ms: Some(240),
      stop_sending_on_cancel: true,
    };
    let custom_params = build_subscribe_parameters(&custom).unwrap();
    assert_eq!(custom_params.len(), 5);
    assert!(matches!(
      custom_params[0],
      MessageParameter::SubscriberPriority { priority: 16 }
    ));
    assert!(matches!(
      custom_params[1],
      MessageParameter::GroupOrder {
        order: GroupOrder::Descending
      }
    ));
    assert!(matches!(
      custom_params[2],
      MessageParameter::LocationFilter {
        filter: LocationFilter::RelativeStart { start_group: 0 }
      }
    ));
    assert!(matches!(
      custom_params[4],
      MessageParameter::ObjectDeliveryTimeout { timeout: 240 }
    ));
    assert!(parse_group_order("invalid").is_err());
    assert!(parse_location_filter("invalid").is_err());
  }

  #[test]
  fn quic_transport_config_builds_for_bbr_cubic_and_custom_overrides() {
    assert!(transport_config("bbr", &QuicSpec::default()).is_ok());
    assert!(transport_config("cubic", &QuicSpec::default()).is_ok());
    assert!(transport_config("reno", &QuicSpec::default()).is_err());
    let custom = QuicSpec {
      max_concurrent_uni_streams: 40_000,
      max_concurrent_bidi_streams: 256,
      keep_alive_ms: 1_500,
      max_idle_timeout_ms: 15_000,
      initial_rtt_ms: Some(66),
      datagram_receive_buffer_size: Some(65_536),
      datagram_send_buffer_size: Some(131_072),
    };
    assert!(transport_config("bbr", &custom).is_ok());
  }
}

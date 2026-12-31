# Architecture

The benchmark has two layers. The **live harness** (`harness/`) sends voice payloads through real protocol stacks and
an impaired path, and records the arrival of each frame. The **evaluators** (`vant_bench/`) read these
records, rebuild what the receiver got, and score the task of the agent. The **trace format** is the contract
between the two layers: a new transport needs only to write it, and a new model needs only to read it.

## The live harness: `voicebench`

`harness/voicebench` is a Rust tool with endpoints for three carriers. Each endpoint writes one log record of 32
bytes for each frame event (send, receive, stream reset, flush).

| Carrier | Stack | Framing |
|---|---|---|
| WebSocket | `tokio-tungstenite` on TCP | One message for each 20 ms Opus frame |
| WebRTC | `webrtc-rs 0.13`: DTLS-SRTP, RTP, RTCP | Static Opus/RED arms (20/40/60 ms) plus optional bounded RFC 4585 NACK/RTX (`max_retries=6`, `retry_interval_ms=75`, 512-pkt SRTP replay window) and 1 Hz / 5 Hz VBR-silence-gated RFC 3611 RTCP XR codec steering (`SteeringSpec`). |
| MOQT draft-22 | `moqtail` library on `wtransport` (`quinn`); relays `moqx` (`mvfst`) and `moqtail` (`quinn`) | Per-frame (`group_frames=1`), grouped (`group_frames=2,4`), or utterance QUIC streams with publisher-enforced `RESET_STREAM` delivery timeout, or `OBJECT_DATAGRAM` frames; configurable subscriber parameters (`MoqSubscriberSpec`) and QUIC transport knobs (`QuicSpec`). |

See [Protocol, Client Playout, and Scoring Specification](protocol-and-scoring-spec.md) for the complete
table of media encoder flags, MOQ publisher/subscriber defaults, QUIC/relay parameters, client playout/sync
rules, and mathematical scoring formulas.

Opus comes from `libopus 1.6.1`, built with DRED and Deep PLC, in five modes: PLC only, in-band FEC (LBRR), RED with
distance 1, DRED with LBRR, and DRED alone. The Opus packets, the Mimi tokens, and the Haru latents are made before
a run (the *packs*), so all carriers send the same bytes, and the receiver checks a CRC-32 of each payload.

### Topology

```
 user side                                        agent side
 client ───── shaper ───── relay ──────── server
 (pub)        (sh)         moqx (mvfst)   (sub)
                           moqtail (quinn)
```

- Each role is a Linux network namespace; one copy of the four namespaces is a *lane*, and several lanes run in
  parallel. A second topology puts the roles on four machines with a real wide-area path.
- All impairments are in the shaper: delay, random loss, jitter (`tc netem` on IFB devices, one for each direction),
  bursts, and the rate limit of the uplink (TBF with a byte FIFO, a packet FIFO, or `fq_codel`).
- The MOQT arms use a relay. The WebSocket and WebRTC arms cross the relay namespace as IP packets, so all arms
  cross the same shaper.
- In a loss run, all 47 arms run at the same time on the same path and see the same outages. In a rate-limit run,
  one arm runs alone, because the arms compete for the capacity.
- The client and the server are on one host, so all time stamps come from one clock and a latency has no offset.

### Network profiles

| Profile | Meaning |
|---|---|
| `clean` | Delay only: RTT 20, 66, or 120 ms |
| `rand_3`, `rand_5`, `rand_10` | Independent loss for each packet, each direction |
| `burst_5_100ms`, `burst_10_240ms` | Outages in time, both directions (next section) |
| `jitter_40ms` | Delay variation of 40 ms |
| `cap_32kbps`, `cap_64kbps` | Rate limit of the uplink with a byte FIFO of 150 ms; the `_mtu` variants let a full-size packet pass |
| `shared_1500kbps_{fifo,pfifo,fqcodel}` | A 1.5 Mbit/s uplink shared with a constant UDP flow, behind a byte FIFO, a packet FIFO of 23 packets, or `fq_codel` |

## Why `tc netem loss gemodel` is wrong for this comparison

The Gilbert-Elliott model of `tc netem` changes its state **one time for each packet**. The length of a burst in
time thus depends on the packet rate of the flow. This is not a problem when all flows have the same rate. Here
they do not: Opus sends 50 packets/s, Mimi sends 12.5 frames/s, and Haru sends 7.5 frames/s.

With parameters tuned for 50 packets/s, a 10 packets/s flow experiences bursts several times longer in wall-clock
time, confounding codecs with different frame rates.

**The time-domain outage driver** (`harness/run/outage.py`) keeps state in wall-clock time. A seeded two-state
schedule says when the path is Good or Bad; the mean Bad time is the burst length, and the share of Bad time is
the loss. In the Bad state, both `netem` elements of the shaper drop every packet that arrives. The driver runs
in the shaper namespace and needs only the Python standard library and `tc`. Each run records state transitions
in `outage.log`, so downstream analysis can align lost frames with outages.

If you build your own testbed, use a wall-clock schedule whenever flows have different packet rates.

## Receiver policies

The WebRTC receiver records the arrival time of each RTP packet. Static receiver playout policies are a
deterministic function of the arrival record (`harness/analysis/jitter.py`), so all policies see identical
arrivals.

| Policy | Rule |
|---|---|
| `strict40`, `strict60` | Fixed playout 40 ms or 60 ms after the path delay. A late packet is dropped. LBRR, RED, or DRED repair a frame only if the repair packet is there at the playout time. |
| `adaptive` | Target of 40 ms. The playout holds for up to 1 s for a late packet or a DRED repair, and then returns to the target (time compression). |
| `age240` | Fixed playout 240 ms after the capture: the deadline of the full-duplex MOQT arms |
| `ideal` | A repair from each later packet counts, with no limit of the wait. It gives the wait that each repair needs. |
| `any`, `d240` | Tokens and latents: a frame counts if it arrives at any time (cascaded consumer), or with a latency of 240 ms or less (full-duplex consumer) |

An MOQT stream arm bounds its retransmission with a delivery timeout: 0.5 s or 1.5 s for the cascaded arms, and
240 ms for the full-duplex arms.

## The trace schema

`vant_bench/schema.py` defines the format and has the validator. A trace archive is a directory:

```
<root>/MANIFEST.json                       all runs: cell, arms, trace files
<root>/runs/<set>/<run>/meta.json          one run: cell, arms, packet counters
<root>/runs/<set>/<run>/traces/<arm>.npz   one arm of an uplink run: one value for each frame
<root>/packs/                              optional: payload bytes of each arm (.vbp), session files
<root>/rendered/                           optional: received audio, tokens, and latents of key cells
```

### `MANIFEST.json`

```json
{
 "packs": "packs/",
 "policies": {"strict60": "Opus: fixed playout 60 ms after the base delay; late packets are dropped"},
 "runs": [
  {"set": "uplink_loss", "run": "uplink-rtt66-burst_10_240ms-s0", "mode": "uplink", "topology": "netns",
   "rtt_ms": 66, "profile": "burst_10_240ms", "seed": 0, "path": "runs/uplink_loss/uplink-rtt66-burst_10_240ms-s0",
   "arms": ["casc.ws_opus", "casc.webrtc_opus_dred", "casc.moq_mimi32_split_1500@moqx"],
   "traces": ["casc.ws_opus.npz", "casc.webrtc_opus_dred.npz", "casc.moq_mimi32_split_1500@moqx.npz"]}
 ]
}
```

| Key of a run | Type | Meaning |
|---|---|---|
| `set`, `run` | text | Directory names below `runs/`. A (set, run) pair is in the manifest one time. |
| `mode` | `uplink` or `tts` | The client sends the user speech, or the server sends synthesized speech (downlink) |
| `topology` | `netns` or `hosts` | One host with network namespaces, or separate machines |
| `rtt_ms`, `profile`, `seed` | number, text, integer | The network cell |
| `path` | text | Run directory, relative to the root |
| `arms` | list of text | Arm names: `<session>.<arm>` or `<session>.<arm>@<relay>` |
| `traces` | list of text | Files of `traces/`: `<arm>.npz`. Empty for a downlink run. |

### `meta.json`

Necessary keys: `mode`, `rtt_ms`, `profile`, `seed`, `topology`, `seconds` (length of the session), and `arms` (a
list of objects with `name`; the harness also writes `port` and `pack`). The values must agree with the manifest.
The harness adds `start_ns`, `end_ns`, `sessions`, `cc`, `counters` (IP bytes and packets of each arm by client
port, in the two directions), `qdisc`, load averages, and `failed_arms`.

### `traces/<arm>.npz`

`N` is the number of frames of the track, in the order of the session.

| Array | Type and shape | Meaning |
|---|---|---|
| `base_ms` | float, scalar | Smallest latency of track 0 in the run (the path delay) |
| `latency_<k>` | float, `(N)` | Track `k`: receive time minus scheduled capture time, in ms. `NaN` = not received |
| `clip_<k>` | integer, `(N)` | Track `k`: index of the clip (utterance) of each frame, in session order |
| `status_<policy>` | integer, `(N)` | Optional. Result of a jitter-buffer policy for each frame: 0 decoded, 1 LBRR, 2 RED, 3 DRED, 4 concealed, 5 decoded after a hold |
| `delay_adaptive` | float, `(N)` | Optional. Playout delay of the adaptive buffer at each frame, in ms |
| `latency_effective` | float, `(N)` | Optional, duplication arms. Latency of the first copy of each frame |

An arm has one track, or two for the split Mimi arms (track 0 has codebooks 0 to 3 on a stream; track 1 has the
other codebooks as datagrams).

### What the trace does not store, and where it is

A trace has no send time, no receive time, and no byte count for each frame. It does not need them:

| Quantity | Where it is |
|---|---|
| Frame index | The position in the arrays |
| Send time (scheduled capture time) | The pack of the arm: `t_us` of each frame. The trace stores `latency = receive time - send time`. |
| Receive time | Send time plus latency |
| Lost flag | `isnan(latency)`; with a deadline: `latency > deadline` |
| Payload bytes of a frame | The pack of the arm: `size` of each frame, and the bytes |
| Bytes on the wire | `meta.json`: `counters.up` and `counters.down` of the client port of the arm (IP bytes, with all headers and all control traffic) |
| Policy outputs | `status_<policy>`, `delay_adaptive` |

`FrameTrace.from_send_recv(send_ms, recv_ms, clip)` makes a trace from send and receive times.

### Validation

```sh
vant-bench download --what traces --out data
vant-bench validate-trace data/vant-bench-traces-v1.0
```

The validator checks the manifest, each `meta.json` against the manifest, the trace files against the list of
arms, and each array: type, shape, length, value range, `base_ms` against `latency_0`, and clip ordering.
`validate_trace_dir(path)` returns a `ValidationReport` with errors and warnings.

## The evaluators

| Evaluator | CLI / Module | Inputs | Metrics |
|---|---|---|---|
| Cascaded ASR + tool calling | `vant-bench score-cascaded` | Synthetic bursts or `.npz` traces + `ASRAdapter` / `ToolCallAdapter` | WER, critical-token recall, exact tool calls, tool names |
| Full-duplex interruption | `vant-bench score-fullduplex` | Scored JSONL + `SemanticJudgeAdapter` + lexical evidence guard | Raw & guarded addressed rates, silent-control false positives |
| Multi-turn context drift | `vant-bench score-multiturn` | Dialogue script JSON + burst loss | Per-turn exactness, session exactness, own vs. carried errors |
| Closed-loop steering | `vant-bench steer-sim` | Dynamic 120 s trajectories + `SteeringPolicy` | Regime accuracy, convergence latency, switches, wire rate, unrecovered loss |
| Interruption, VAD & rollback | `vant-bench score-interruption` | Audio/traces + `VADAdapter`, `EndpointingPolicy`, `PlaybackCursorPolicy` | Premature EOT, trigger delay, false barge-in, cut-off latency, unheard contamination |
| Perceptual vs. task | `vant-bench score-perceptual` | Reference/degraded WAV pairs + transcripts/tool calls | STOI, ESTOI, SI-SDR, LSD paired with WER & tool exactness |

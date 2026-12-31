# Protocol, Client Playout, and Scoring Specification

This page documents every media codec setting, client playout and synchronization rule,
sender/publisher and receiver/subscriber protocol parameter, underlying QUIC/TCP/WebRTC setting,
and mathematical scoring formula implemented in `vant-bench`.

Inspect the same structured configuration per arm directly from the CLI:

```sh
vant-bench list-arms --verbose
vant-bench list-arms --json
```

Community submissions on the `transport` and `codec` tracks must declare equivalent
structured metadata under `stack_config` in `submission.yaml` (enforced by
`vant-bench submit verify --strict`; see [Submitting a community entry](submitting.md)).

---

## 1. Media Configuration Matrix

### 1.1 Opus (`libopus 1.6.1`, `vant_bench/opus_codec.py`)

All Opus arms use `libopus 1.6.1` compiled with `-DOPUS_DRED=ON -DOPUS_DEEP_PLC=ON`
(`scripts/build_opus.sh`):

- **API format:** mono (`1` channel), `24,000 Hz` float32 PCM (`SDP` advertises `48,000 Hz / 2 ch` per RFC 7587).
- **Application & rate control:** `OPUS_APPLICATION_VOIP` (`2048`), **VBR enabled** (`OPUS_SET_VBR = 1`), **DTX off** (libopus default; `OPUS_SET_DTX` is not enabled).
- **Complexity:** `10` on both encoder and Deep PLC decoder (`complexity = 0` disables Deep PLC when `--no-deep-plc` is passed to `eval-codec`).
- **Expected packet-loss hint:** `OPUS_SET_PACKET_LOSS_PERC = 25` statically on all LBRR/DRED arms (`0` on PLC-only and RED-only arms).
- **DRED depth cap:** `OPUS_SET_DRED_DURATION = 100` (`100 x 10 ms = 1,000 ms` maximum). Actual DRED reach is bounded by libopus's internal `compute_dred_bitrate()` share of total bitrate.
- **Lookahead alignment:** encoder delay is queried via `OPUS_GET_LOOKAHEAD` and trimmed from the decoded waveform before scoring.

| Preset mode | Target bitrate (bps) | `frame_ms` | LBRR (`fec`) | `loss_perc` | `dred_duration` (x10 ms) | `red_distance` | Notes |
|---|---:|---:|---|---:|---:|---:|---|
| `opus_plc` | 24,000 | 20 | No | 0 | 0 | 0 | Baseline; Deep PLC on packet loss |
| `opus_lbrr` | 24,000 | 20 | Yes | 25 | 0 | 0 | In-band FEC (1-frame lookback) |
| `opus_red1` | 24,000 | 20 | No | 0 | 0 | 1 | RFC 2198 RED (`PT 63` carrying `PT 111`, `960` ticks) |
| `opus_dred` | 48,000 | 20 | Yes | 25 | 100 | 0 | LBRR + DRED carved from 48 kbps total VBR budget |
| `opus_dred_nofec` | 44,000 | 20 | No | 25 | 100 | 0 | DRED without LBRR |
| `opus_12k_20ms` | 12,000 | 20 | No | 0 | 0 | 0 | Rate-adapted 20 ms |
| `opus_12k_40ms` | 12,000 | 40 | No | 0 | 0 | 0 | Rate-adapted 40 ms |
| `opus_16k_60ms` | 16,000 | 60 | No | 0 | 0 | 0 | Rate-adapted 60 ms |
| `opus_12k_lbrr_40ms` | 12,000 | 40 | Yes | 25 | 0 | 0 | LBRR requested; libopus `decide_fec()` suppresses LBRR below 13 kbps |
| `opus_16k_lbrr_40ms` | 16,000 | 40 | Yes | 25 | 0 | 0 | Lowest preset emitting active LBRR |
| `opus_dred_low_60ms` | 20,000 | 60 | No | 25 | 100 | 0 | Low-rate 60 ms DRED without LBRR |

### 1.2 Neural Audio Representations (`vant_bench/channel.py`, `harness/run/packs.py`)

| Representation | Frame duration / rate | Wire bit packing | Payload bitrate | Split / redundancy variants |
|---|---|---|---|---|
| **Mimi 32-cb** | `80.0 ms` (`12.5 Hz`) | `11 bits/codebook` MSB-first big-endian, byte-padded (`44 B/frame`) | `4.40 kbit/s` | Split: Track `a` `CB0-3` (`44 bits -> 6 B`, `0.55 kbit/s` raw) + Track `b` `CB4-31` (`308 bits -> 39 B`, `3.85 kbit/s` raw) |
| **Mimi 8-cb** | `80.0 ms` (`12.5 Hz`) | `11 bits/codebook` MSB-first big-endian (`11 B/frame`) | `1.10 kbit/s` | Split: Track `a` `CB0-3` (`6 B`) + Track `b` `CB4-7` (`6 B`) |
| **Haru-4B latents** | `133.33 ms` (`7.5 Hz`) | 64-dim symmetric uniform `int8` (`[-127, 127]`) + 1 little-endian `fp16` scale = `66 B/frame` | `3.96 kbit/s` | `haru_dup1`: distance-1 in-band copy `[frame_i \|\| frame_{i-1}]` = `132 B/pkt` (`7.92 kbit/s`); offline simulator also defines `fp16` (`7.68 kbit/s`) and `int4` (`2.04 kbit/s`) |

### 1.3 Evaluator Resampling

All live packs use `24,000 Hz` mono audio. Perceptual metrics (`vant_bench/perceptual.py`)
and streaming VAD (`vant_bench/interruption.py`) resample waveforms to `16,000 Hz` using
polyphase filtering (`scipy.signal.resample_poly`).

---

## 2. Client Playout and Multi-Track Synchronization

### 2.1 Trace-Decoupled Opus Jitter Buffers (`harness/analysis/jitter.py`)

The live WebRTC receiver in `harness/voicebench/src/rtc.rs` timestamps every arriving RTP packet
on the shared kernel clock (`CLOCK_REALTIME`) without running an in-process NetEQ playout
buffer. Deterministic playout policies run offline over identical arrival timestamps so every
playout buffer sees the exact same network trajectory:

- **Rolling base delay (`rolling_base`):** monotonic minimum of `(arrival_ms - capture_ms)` over the trailing `10,000 ms` window (`O(N)` deque). On standing-queue links, `rolling_base` tracks the persistent queue floor.
- **Repair precedence (`repair_times`, `render_opus_clip`):**
  `OK (0) > LATE_OK (5) > RED (2) > LBRR (1) > DRED (3) > Deep PLC (4)`.
  Repairs are strictly bounded within the same clip (`clip[k] == clip[i]`), and DRED searches up to `1000 // frame_ms` packets ahead.
- **Non-WebRTC Opus arms:** `ws_opus` and `moq_opus_*` carry plain `opus_plc` packets (no codec-level LBRR/RED/DRED); their LBRR/RED/DRED feature flags are zeroed before playout evaluation.

| Policy | Playout time `P(i)` | Late-packet handling | Catch-up / time compression |
|---|---|---|---|
| `strict40` | `c(i) + rolling_base(i) + 40 ms` | Dropped (`late_dropped` counted); repair only if arrived by `P(i)` | None (fixed target) |
| `strict60` | `c(i) + rolling_base(i) + 60 ms` | Dropped (`late_dropped` counted); repair only if arrived by `P(i)` | None (fixed target) |
| `age240` | `c(i) + 240 ms` (`base = 0`) | Dropped past 240 ms absolute capture age (matches MOQT 240 ms FD deadline) | None |
| `adaptive` | `c(i) + rolling_base(i) + 40 ms + E(i)` | Holds up to `max_wait_ms = 1,000 ms` for own packet or repair (`E += wait`); conceals with Deep PLC if unrecoverable inside 1 s | Linear drain `catch_up = 0.15 s/s` (15% time compression between frames) |
| `ideal` | Unbounded wait | Diagnostic upper bound measuring `repair_wait_ms` | None |

### 2.2 Multi-Track Split-Mimi and Haru Synchronization (`harness/analysis/render.py`)

- **Shared-deadline per-frame alignment:** For split Mimi (`Track 0 = CB0-3` reliable stream,
  `Track 1 = CB4-31` or `CB4-7` datagrams), `render_tokens` initializes `codes` to `-1` (`ERASED`)
  of shape `[T, total_codebooks]` and fills `codes[row, 0:4]` and `codes[row, 4:total]`
  independently by clip-local `80 ms` frame index `row` whenever each track passes
  `received_mask(latency, deadline_ms)` (`deadline_ms = None` for `any` cascaded utterance
  evaluation; `deadline_ms = 240.0 ms` for `d240` full-duplex evaluation).
- There is **no separate cross-track hold buffer** beyond the shared deadline gate; dropped
  acoustic datagrams remain `-1` (`ERASED` zero-embedding) while semantic `CB0-3` tokens survive.
  `harness/analysis/metrics.py` reports `split_full`, `split_a_only`, and `split_none` shares.
- Offline `vant_bench/channel.py` additionally supports `repeat` (hold last frame) for Mimi
  and `zero`, `repeat`, or `lerp` (1-frame `133.3 ms` look-ahead linear interpolation) for Haru.
- `haru_dup1` merges `latency_effective = fmin(latency_0[i], latency_0[i + 1])` within each clip
  and falls back to packet `i + 1`'s trailing 66-byte redundant block when packet `i` is missing.

### 2.3 Downlink `5x` TTS Burst Playout, Barge-In, and Cursor Rollback

- **Live downlink generation (`harness/run/packs.py`, `harness/voicebench/src/arm.rs`):**
  - Bursty arms (`moq_tts_burst_*`, `ws_tts_burst_opus`) emit frames at `5x` real time
    (`TTS_RTF = 0.2`); `webrtc_tts_paced_*` emits at `1.0x` real time.
  - Client triggers barge-in at `first_frame_recv_ns + bargein_ms` (`BARGE_IN_MS = (-1, 1500, 3000, 5000)` by `utt % 4`) by sending `MIC_FRAMES = 100` (`2.0 s` at `20 ms`, `60 B` each).
  - Server cancels on the **first** received `Mic` frame: MOQT sends `RESET_STREAM(0x1 CANCELLED)`
    plus a `priority = 0` `ctl` flush message; WebSocket sends an in-band `KIND_FLUSH` binary frame;
    paced WebRTC stops sending new RTP packets.
- **Client playout (`harness/analysis/metrics.py`):**
  - Burst carriers play greedily in order at `1x` starting immediately at `arr[0]`
    (`at = max(cursor, arr[i])`, `cursor = at + frame_ms`, stall counted whenever
    `arr[i] > cursor + 1.0 ms`), halting immediately at `min(FLUSH_RECV, RESET_RECV)`. Unplayed
    sent frames are accounted as `wasted_audio_ms` and `wasted_wire_bytes`.
- **LLM context rollback (`vant_bench/interruption.py`):**
  - `voicebench` measures live wire cut-off (`barge_in_stop_ms`) and unheard buffered audio;
    LLM conversation-history rollback is modeled offline via `PlaybackCursorPolicy`
    (`burst_5x_naive`: full generated text; `burst_5x_cursor_aligned`: truncated strictly at
    `assistant_heard_prefix + " [interrupted mid-speech]"`; `paced_1x_webrtc`: heard prefix plus
    at most 2 in-flight words). Unheard buffered seconds convert to words at `WORDS_PER_SEC = 2.6`
    (~156 wpm).

---

## 3. MOQ Publisher, MOQ Subscriber, QUIC, WebRTC, and WebSocket Config Matrix

### 3.1 MOQT Draft-22 Endpoints (`harness/voicebench/src/moq.rs`, `util.rs`, `arm.rs`)

- **Protocol & crate pin:** MOQT **draft-22** (`ALPN = "moqt-22"`), `moqtail` pinned at git rev
  `926171a2356299d0455cae34001b0703910a1742`, over raw QUIC via `wtransport 0.7.2` (`quinn`).

| Role | Parameter | Default value | Configurable override |
|---|---|---|---|
| **MOQ Publisher** | Control announcement | `PUBLISH` (`forward = true`, `alias = index + 1`, empty properties); `REQUEST_OK` on `REQUEST_UPDATE`; `PUBLISH_DONE(TrackEnded)` on close | Fixed in `moq.rs` |
| **MOQ Publisher** | Stream/datagram mapping | `group="frame", group_frames=1` (1 uni QUIC stream/frame, `subgroup=0, obj=0, FIN`); `group_frames=K` (`K in {2, 4}`, incremental writes per frame, `subgroup=first_obj`); `group="utt"` (1 uni stream/utterance); `delivery="datagram"` (`OBJECT_DATAGRAM`) | `.vbp` `PackHeader.tracks` (`TrackSpec`) |
| **MOQ Publisher** | `Publisher Priority` (0 = highest) | `0` (`ctl` flush), `1` (split Track `a` `CB0-3` & downlink `mic`), `128` (single-track audio & Track `b` `CB4-31`); mapped to Quinn `-(priority as i32)` | `TrackSpec.priority` |
| **MOQ Publisher** | Delivery timeout | Publisher-local QUIC `RESET_STREAM(0x2 DELIVERY_TIMEOUT)` timer counted from `sched_ns` (first frame of group for `K > 1`): `160/240 ms` (FD), `500/1500/5000 ms` (cascaded), `500 ms` (`mic`), `0` (unlimited `utt`/`ctl`) | `TrackSpec.deadline_ms` |
| **MOQ Subscriber** | `Subscriber Priority` | `128` | `ArmSpec.moq_subscriber.subscriber_priority` (`MoqSubscriberSpec`) |
| **MOQ Subscriber** | `Group Order` | `GroupOrder::Ascending` (`"ascending"`) | `ArmSpec.moq_subscriber.group_order` (`"ascending"` \| `"descending"`) |
| **MOQ Subscriber** | `Location Filter` | `LocationFilter::NextObject` (`"next_object"`) | `ArmSpec.moq_subscriber.location_filter` (`"next_object"`, `"none"`, `"latest_group"`, `"current_group"`) |
| **MOQ Subscriber** | Wire `ObjectDeliveryTimeout` | `None` (not sent on `SUBSCRIBE` by default) | `ArmSpec.moq_subscriber.delivery_timeout_ms` |
| **MOQ Subscriber** | Receiver `STOP_SENDING` | Disabled (`None` / `false`): `StreamReader` reads until FIN/reset | `ArmSpec.moq_subscriber.stop_sending_after_ms` and `stop_sending_on_cancel` |
| **QUIC (`quinn`)** | Congestion control | `"bbr"` (`BbrConfig::default()`) | `ArmSpec.cc` / `run_cell.py --cc bbr\|cubic` |
| **QUIC (`quinn`)** | Stream & keepalive limits | `max_concurrent_uni_streams = 100,000`, `bidi = 1,000`, `keep_alive = 2,000 ms`, `max_idle_timeout = 30,000 ms` | `ArmSpec.quic` (`QuicSpec`) |
| **QUIC (`quinn`)** | Initial RTT, ACK delay, datagram buffers | Quinn defaults: `initial_rtt = 333 ms`, `max_ack_delay = 25 ms`, `datagram_receive_buffer_size = STREAM_RWND`, `datagram_send_buffer_size = 1 MiB` | `QuicSpec.initial_rtt_ms`, `datagram_receive_buffer_size`, `datagram_send_buffer_size` |
| **MOQT Relays (`harness/run/net.py`)** | `moqx` (`mvfst`) & `moqtail` (`quinn`) | `moqx`: `moqt_versions: [22]`, `cc_algo: {cc}` (matches `--cc`), `cache.enabled: true`, `max_tracks: 400`, `max_groups_per_track: 512`, `max_subscription_buffer_kb: 51200`. `moqtail`: relay binary defaults. | `net.py` `start_relays(..., cc=cc)` & logged in `meta.json` |

### 3.2 WebRTC (`harness/voicebench/src/rtc.rs`, `arm.rs`) and WebSocket (`ws.rs`)

- **WebRTC (`webrtc-rs 0.13`):**
  - Transport: DTLS-SRTP over IPv4 UDP (`NetworkType::Udp4`), single fixed UDP port per arm, host ICE candidates only, mDNS disabled, TCP JSON offer/answer signaling.
  - Codecs: Opus (`PT 111`, `48000 Hz / 2ch`, `minptime=10;useinbandfec=1`) and RFC 2198 RED (`PT 63`, `111/111`).
  - Feedback: standard RFC 3550 SR/RR (`configure_rtcp_reports`). No built-in TWCC/GCC estimator in `webrtc-rs`; dynamic arms use custom **RFC 3611 RTCP XR VoIP Metrics** (`XR_TELEMETRY_SSRC = 0x56425431`, `xr_interval_ms = 1000` or `200`, `RTP_WIRE_OVERHEAD_BYTES = 56 B/pkt`) driving `SteeringSpec` (`gcc_naive`, `steering_webrtc`, or 5 Hz VBR-silence-gated `steering_webrtc_gated` with `vbr_silence_kbps = 14.0`, `queue_inflation_ms = 45.0`, `queue_clear_ms = 25.0`, `loss_enter = 0.04`, `loss_clear = 0.02`, `burst_enter_ms = 80.0`, `low_rate_threshold_kbps = 28.0`, `pfifo_loss_confirm = 0.08`, `dwell_windows = 2`, `recovery_windows = 3`, `byte_cap_reprobe_windows = 12`, `pfifo_reprobe_windows = 8`).
  - Retransmission: optional bounded **RFC 4585 NACK/RTX** (`ArmSpec.nack`: `deadline_ms`, `max_retries = 6`, `retry_interval_ms = 75 ms`, `20 ms` receiver gap poll, max `64` packets per NACK, sender `RtxBuffer` retaining `deadline_ms + 1,000 ms` / `2,048` packets, same-SSRC RTX with widened `NACK_SRTP_REPLAY_WINDOW = 512` packets).
- **WebSocket (`tokio-tungstenite 0.26`):**
  - Plain IPv4 TCP (**no TLS**), `TCP_NODELAY = true`, 8-byte binary frame header (`kind u8, track u8, utt u16, seq u32`) + payload, kernel default TCP congestion control (Linux CUBIC) and socket buffers.

---

## 4. Exact Score Calculations and Statistical Methods

`vant-bench` intentionally **does not compute a single opaque weighted composite score**.
Every transport, perceptual, and agent task metric is computed and reported independently per
network regime so tradeoffs between latency, wire rate, delivery, and task accuracy remain visible.

### 4.1 Transport Metrics (`harness/analysis/metrics.py`)

- **Frame latency:** `latency_i = recv_ms_i - sched_ms_i` (single kernel `CLOCK_REALTIME`; `NaN` if lost).
- **Path base delay:** `base_ms = min_i(latency_i)`.
- **Delivery & on-time shares:**
  - `delivered = mean(~isnan(latency))`
  - `ot_D = mean(latency <= base_ms + D)` for `D in {40, 60, 100, 160, 240, 500, 1500} ms`
  - `pot_D = mean(latency <= (rtt_ms / 2) + D)` (relative to zero-queue propagation delay)
- **End-of-turn delay (`eot`):** per clip, `max(0, max(arrival[0..last_spoken]) - (sched[last_spoken] + base_ms))` over lossless clips (`eot_all` substitutes `sched + base_ms + deadline_ms` for missing frames).
- **IP wire rate (`up_kbps`, `down_kbps`):** `nftables` postrouting IP byte counter per client port `* 8 / session_seconds / 1000` (includes all media, FEC, headers, retransmissions, RTCP/QUIC/TCP control traffic, measured before shaper loss).

### 4.2 Cascaded ASR & Tool-Call Metrics (`vant_bench/text.py`, `toolcalls.py`)

- **Word Error Rate (WER):**
  $$\mathrm{WER} = \frac{\sum_c \mathrm{EditDistance}(\mathrm{words}(r_c), \mathrm{words}(h_c))}{\sum_c |\mathrm{words}(r_c)|}$$
  where `words()` extracts lower-cased alphanumeric runs with apostrophes removed.
- **Critical-token recall:** fraction of non-boolean expected tool argument values present in the reference transcript that appear as a contiguous normalized token run in the hypothesis (digit words and ordinal suffixes normalized: e.g., `A-B-C-1-2-3 == ABC123`, `July 15th == July fifteenth`).
- **Tool-call accuracy (`score_calls`):** multiset comparison of predicted vs. expected `{"function", "args"}` after `normalize_value` (case folding, numeric/ordinal normalization, leading article removal, simple singularization, alphanumeric compaction):
  - `tool_name_exact`: `1` iff predicted function-name multiset equals expected.
  - `tool_call_exact`: `1` iff predicted `(function, normalized args)` multiset equals expected.
  - `arg_f1`: harmonic mean of precision and recall over `(function, key, normalized_value)` slots.

### 4.3 Full-Duplex Interruption Lexical Evidence Guard (`vant_bench/guard.py`)

A raw judge verdict `ADDRESSED_INTERRUPT` is retained **if and only if**:
1. `evidence_quote` matches a normalized contiguous substring of `agent_transcript`, **and**
2. `evidence_quote` contains at least one non-stopword content word from `interrupt_text` that does **not** appear in `context_text`.

Otherwise the label is downgraded to `CONTINUED_CONTEXT` (when `context_quote` is grounded in `agent_transcript`) or `INCOHERENT_OR_SILENT`, and `relevance_1_5` is capped at `<= 2`.

### 4.4 Objective Perceptual Speech Metrics (`vant_bench/perceptual.py`)

Reference and degraded audio are resampled to `16,000 Hz` and lag-aligned within `+/- 50 ms` via FFT cross-correlation over the first 4 s:
- **STOI / ESTOI:** `pystoi.stoi(ref, deg, 16000, extended=False|True)`.
- **SI-SDR (dB):** $10 \log_{10} \left( \|\alpha r_0\|^2 / \|d_0 - \alpha r_0\|^2 \right)$ with zero-mean $r_0, d_0$ and $\alpha = (d_0 \cdot r_0) / (\|r_0\|^2 + 10^{-12})$.
- **Wideband LSD (dB):** STFT (`nperseg = 512`, 32 ms Hann, `noverlap = 256`, 16 ms hop) over active frames whose energy is `>= 15th` percentile:
  $$\mathrm{LSD} = \mathrm{mean}_{t \in \mathrm{active}} \sqrt{\mathrm{mean}_f \left(10 \log_{10} P_r(f,t) - 10 \log_{10} P_d(f,t)\right)^2}$$

### 4.5 Streaming VAD, Barge-In Cut-Off, Steering, and Multi-Turn Metrics

- **Streaming VAD (`vant_bench/interruption.py`):** `16 kHz`, `512`-sample (`32 ms`) causal chunks; defaults `speech_threshold = 0.5`, `onset_persist_ms = 160`, `silence_threshold_ms = 300`, `premature_margin_ms = 400`.
  - `premature_eot = True` iff `(eot_trigger_ms - silence_threshold_ms) <= (speech_end_ms - 400 ms)` or speech onset never triggered.
  - `bargein_trigger_delay_ms = max(0, (onset_trigger_ms - speech_start_ms) + transport_onset_ms)`.
  - `pivoted_tool_exact = 1` iff `tool_call_exact == 1`, `stale_context_bleed == 0`, `unheard_context_contamination == 0`, and `extra_calls == 0`.
- **Closed-loop steering (`vant_bench/steering.py`):** per-trajectory means over seeded 120 s sessions for `regime_acc`, `conv_latency_s`, `switches_per_session`, `wire_kbps`, `unrecovered_loss`, and `in_240ms_budget`.
- **Multi-turn drift (`vant_bench/multiturn.py`):** per-turn `turn_exact[k]`, full-dialogue `session_exact`, `own_errors` (slot lost in current turn), and `carried_errors` (current turn intact, failed due to corrupted state carried from an earlier turn).
- **Recommended statistical reporting:** 95% paired clip-level bootstrap confidence intervals (`10,000` resamples) and two-sided paired permutation tests with Holm-Bonferroni family-wise error correction across compared arms.

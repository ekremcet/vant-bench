# Frame-bridge protocol (`testbed/frame_bridge.py`)

The frame bridge wraps any external transport (WebRTC, QUIC, MOQT, WebSocket,
LiveKit, Pipecat) with one minimal JSON frame protocol and records canonical
`vant-bench` `.npz` frame-arrival traces that `validate-trace`,
`submit run`, and `submit verify` accept unchanged.

## 1. One frame = one JSON object

Sender-side event (JSON-lines file or one UDP datagram):

```json
{"type":"frame","seq":0,"send_ms":1734868800123.4,"clip":0,"payload":"dmFudC1iZW5..."}
```

| Field | Type | Meaning |
|---|---|---|
| `seq` | int | Monotonic frame sequence number (one frame per 20 ms by default). |
| `send_ms` | float | Scheduled send time on the shared wall clock (`time.time()*1000`). |
| `clip` | int | Utterance / clip index of the frame. |
| `payload` | base64 string | Encoded audio frame or token packet. Never raw audio files. |

Receiver-side event (written by `frame_bridge.py receiver`):

```json
{"type":"frame","seq":0,"send_ms":1734868800123.4,"recv_ms":1734868800156.8,"clip":0,"payload_bytes":80}
```

`recv_ms` is the arrival time on the same wall clock. A frame that never
arrived is omitted (or written with `"recv_ms": null`), which becomes a `NaN`
latency in the trace.

## 2. JSON-lines recording (`replay`)

Merge or collect sender and receiver events into one JSON-lines file and run:

```sh
python testbed/frame_bridge.py replay \
  --events events.jsonl \
  --out traces \
  --arm casc.echo_udp \
  --profile burst_240ms \
  --rtt-ms 66
vant-bench validate-trace traces
```

The replay writes:

- `traces/MANIFEST.json`
- `traces/runs/<trace-set>/<run>/meta.json` (with `frame_ms`, `payload_bytes_per_frame`, `clips`, `source_profile`)
- `traces/runs/<trace-set>/<run>/traces/<arm>.npz` in the standard `FrameTrace`
  format (`base_ms`, `latency_0`, `clip_0`, optional `status_<policy>`).

## 3. UDP bridge mode (3-container testbed)

`frame_bridge.py` also runs as a UDP endpoint sidecar:

| Mode | Command | Role |
|---|---|---|
| sender | `python testbed/frame_bridge.py sender --host shaper --port 9000 --frames 100 --out s.jsonl` | Sends JSON frame datagrams with `send_ms`. |
| receiver | `python testbed/frame_bridge.py receiver --port 9000 --frames 100 --out r.jsonl` | Timestamps each arriving datagram with `recv_ms`. |
| relay | `python testbed/frame_bridge.py relay --listen-port 9000 --forward-host receiver --forward-port 9000` | Forwards datagrams across the shaper's two interfaces. |

The Docker Compose file `testbed/docker-compose.yml` places `sender` on
`net_sender`, `shaper` on both networks, and `receiver` on `net_receiver`, so
every frame traverses the Linux `tc`/`netem` qdisc:

```sh
VANT_BENCH_PROFILE=burst_240ms docker compose -f testbed/docker-compose.yml up --build
```

Pluggable external stacks use the same protocol by setting
`SUBMISSION_SENDER_IMAGE` and/or `SUBMISSION_RECEIVER_IMAGE` (the default is
`vant-bench-bridge:local` from `testbed/Dockerfile.bridge`). A custom
container only needs to emit/consume the JSON frame datagrams above.

### Shaper profiles (`testbed/shaper_entrypoint.sh`)

| `VANT_BENCH_PROFILE` | Wall-clock impairment |
|---|---|
| `clean` | No qdisc impairment. |
| `rand_10` | `netem delay 16ms loss random 10%`. |
| `burst_240ms` | 240 ms loss-100% bursts every 2.4 s (10% duty) via wall-clock toggling. |
| `cap_32kbps` | `tbf rate 32kbit burst 1600 latency 400ms`. |
| `shared_pfifo` | 1500 kbit/s `tbf` with a 23-packet pfifo queue (`netem limit 23 delay 100ms`). |
| `handover_1200ms` | 1.2 s blackout at 40 s and an 80 s cycle with a path-delay step (wall clock). |
| `two_hop_peering` | 50 ms two-hop budget (8 ms edge + 42 ms core) with 10% random loss. |

## 4. Loopback reference example

`testbed/examples/udp_echo_transport.py` is runnable with no Docker:

```sh
python testbed/examples/udp_echo_transport.py --out /tmp/echo-traces
vant-bench validate-trace /tmp/echo-traces
```

It sends real loopback UDP datagrams to an echo server, records arrival
timestamps, writes the `.npz` trace archive through `frame_bridge.record_events`,
and validates it. The pytest suite tests the full
`frame_bridge -> .npz -> validate-trace -> submit run -> submit verify` loop.

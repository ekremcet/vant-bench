# Drop-in netem testbed

The `testbed/` directory provides a 3-container Linux `tc`/`netem` drop-in testbed and a minimal JSON-lines/UDP
frame bridge so external voice transports (WebRTC, QUIC, MOQT, WebSocket, LiveKit, Pipecat) can submit
canonical `vant-bench` traces without reimplementing the benchmark harness.

## 1. Topology

`testbed/docker-compose.yml` defines three containers on two isolated bridge networks:

```text
sender  --(net_sender 172.28.0.0/24)-->  shaper  --(net_receiver 172.28.1.0/24)-->  receiver
```

- **`shaper`** (`testbed/Dockerfile.shaper`, `testbed/shaper_entrypoint.sh`): Ubuntu 24.04 with `iproute2`
  and `tc`/`netem`. It has `NET_ADMIN`/`NET_RAW`, enables IPv4 forwarding, applies the selected impairment
  profile, and relays JSON frame datagrams from the sender side to the receiver side.
- **`sender`** and **`receiver`**: pluggable containers using `SUBMISSION_SENDER_IMAGE` /
  `SUBMISSION_RECEIVER_IMAGE`. The default image is the reference UDP frame bridge built from
  `testbed/Dockerfile.bridge`.

Validate the Compose file without starting containers:

```sh
docker compose -f testbed/docker-compose.yml config >/dev/null
```

Run the full loop with the reference bridge image:

```sh
VANT_BENCH_PROFILE=burst_240ms \
TRACE_OUT_DIR="$PWD/out/testbed" \
docker compose -f testbed/docker-compose.yml up --build --abort-on-container-exit --exit-code-from receiver
```

## 2. Named impairment profiles (`testbed/shaper_entrypoint.sh`)

Select a profile with `VANT_BENCH_PROFILE`:

| Profile | Linux `tc` / wall-clock behavior |
|---|---|
| `clean` | No qdisc impairment. |
| `rand_10` | `netem delay 16ms loss random 10%`. |
| `burst_240ms` | 240 ms loss-100% bursts every 2.4 s (10% duty) using a wall-clock loop. |
| `cap_32kbps` | `tbf rate 32kbit burst 1600 latency 400ms`. |
| `shared_pfifo` | 1500 kbit/s `tbf` with a 23-packet pfifo queue (`netem delay 100ms limit 23`). |
| `handover_1200ms` | Wall-clock 1.2 s blackout at 40 s and on the 80 s cycle with a 50 ms/33 ms delay step. |
| `two_hop_peering` | 50 ms two-hop budget (8 ms edge + 42 ms core) with 10% random loss. |

The profile schedule is printed to stderr at startup and cleaned up on container exit.

## 3. Frame-bridge protocol (`testbed/PROTOCOL.md`, `testbed/frame_bridge.py`)

One audio frame is one JSON object:

```json
{"type":"frame","seq":0,"send_ms":1734868800123.4,"clip":0,"payload":"dmFudC1iZW5..."}
```

The receiver records arrival time on the shared wall clock, and the bridge writes the canonical trace
archive (`MANIFEST.json`, `runs/<set>/<run>/meta.json`, `traces/<arm>.npz`) validated by
`vant-bench validate-trace`.

`testbed/frame_bridge.py` provides three CLI modes and a Python API:

| Command | Purpose |
|---|---|
| `python testbed/frame_bridge.py replay --events events.jsonl --out traces --arm casc.echo_udp --profile burst_240ms` | Record sender/receiver JSON-lines events into a `.npz` trace archive and validate it. |
| `python testbed/frame_bridge.py sender --host shaper --port 9000 --frames 100 --out sender.jsonl` | Send JSON frame datagrams with `send_ms`. |
| `python testbed/frame_bridge.py receiver --port 9000 --frames 100 --out receiver.jsonl` | Receive datagrams and record `recv_ms`. |
| `python testbed/frame_bridge.py relay --listen-port 9000 --forward-host receiver --forward-port 9000` | Forward datagrams across the shaper's two interfaces. |

A custom sender/receiver image only needs to emit and consume these JSON frame datagrams. Point Compose at
it with `SUBMISSION_SENDER_IMAGE` and/or `SUBMISSION_RECEIVER_IMAGE`.

## 4. Runnable loopback echo example

`testbed/examples/udp_echo_transport.py` runs with no Docker:

```sh
python testbed/examples/udp_echo_transport.py --out /tmp/echo-traces
vant-bench validate-trace /tmp/echo-traces
```

It sends real loopback UDP datagrams to an echo server, records timestamps, writes the `.npz` trace archive
through `frame_bridge.record_events`, and validates it with `validate-trace`.

## 5. Transport submissions against the testbed

Scaffold a transport submission:

```sh
vant-bench submit init my-transport --track transport
```

The starter `bridge_transport.py` implements `transmit(frames, profile, mode)` on the deterministic loopback
frame bridge. Run it in local mode for quick iteration:

```sh
vant-bench submit run my-transport --suite smoke --mode local
vant-bench submit verify my-transport --strict
```

For the Docker Compose netem testbed mode:

```sh
vant-bench submit run my-transport --suite smoke --mode docker
vant-bench submit verify my-transport --strict
```

In Docker mode the verifier runner invokes the compose file once per required regime, merges the
sender/receiver event logs through the frame bridge, validates the resulting trace archive, and emits a
deterministic `result_bundle.json`. The pytest suite verifies the full
`frame_bridge -> .npz -> validate-trace -> submit run -> submit verify` loop.

See [Submitting a community entry](submitting.md) and [Adding a transport](adding-a-transport.md).

# Live Transport Harness (`harness/`)

This directory contains the live network transport harness for `vant-bench`: Rust endpoints for
WebSocket, WebRTC (DTLS-SRTP, Opus PLC/LBRR/RED/DRED, RFC 4585 NACK/RTX, and 1/5 Hz RTCP XR steering),
and 1-hop / 2-hop MOQT draft-22 (`moqtail` / `moqx`) over Linux network namespaces (`tc`/`netem`/`tbf`/`pfifo`/`fq_codel`).

| Path | Content |
|---|---|
| `voicebench/` | Rust crate: WebSocket, WebRTC, and MOQT draft-22 endpoints + UDP probe (`cargo test --locked`) |
| `prep/export_payloads.py` | Export PCM, Mimi tokens, and Haru `int8` latents from local audio clips |
| `run/packs.py` | Build `.vbp` payload packs (`libopus 1.6.1`, RFC 2198 RED, Mimi, Haru) and send schedules |
| `run/net.py` | Linux network-namespace topology (`pub` -> `sh` -> `relay` -> `sub`), `tc` shapers, and counters |
| `run/outage.py` | Wall-clock two-state burst outage driver (packet-rate independent) |
| `run/arms.py` | Transport arm definitions (carrier, relay, payload pack) |
| `run/run_cell.py`, `run/run_matrix.py` | Single-cell and parallel-lane matrix runners |
| `run/calibrate.py` | Network profile calibration runner |
| `analysis/metrics.py` | Per-run transport metrics and `.npz` `FrameTrace` exporter |
| `analysis/jitter.py` | Deterministic Opus jitter-buffer policies (`jb_strict`, `jb_dred_adaptive`) |
| `analysis/render.py`, `analysis/export_traces.py` | Reconstruct received audio, tokens, or latents from `.npz` traces and packs |
| `env/setup_harness.sh` | Provision `libopus 1.6.1`, Python venv, and `voicebench` on Ubuntu 24.04 |

## Build & Test `voicebench` Locally (CPU, macOS & Linux)

```sh
cd harness/voicebench
cargo test --locked
cargo build --release --locked
```

## Running Live Shaped Cells (Linux with Root or `docker/Dockerfile.harness`)

```sh
# 1. Provision or use docker/Dockerfile.harness
sh harness/env/setup_harness.sh
export VANT_BENCH_OPUS_LIB="$PWD/third_party/opus/build/libopus.so"

# 2. Export clip payloads and build payload packs
python -m harness.prep.export_payloads
python -m harness.run.packs --payloads data/payloads --out data/packs

# 3. Create Linux network-namespace lanes and calibrate
python3 -m harness.run.net up --lanes 0
python -m harness.run.calibrate --out data/runs/calibration --seconds 60

# 4. Run a single check cell or full matrix
python3 -m harness.run.run_cell --out data/runs/try --mode uplink --sessions casc fd \
  --rtt-ms 66 --profile burst_10_240ms --seed 0 --only moq_opus webrtc_opus_dred --seconds 60
python -m harness.analysis.metrics data/runs/try --traces
vant-bench validate-trace data/runs/try
```

## Run Outputs

| File | Content |
|---|---|
| `meta.json` | Cell metadata, arm list, start timestamps, packet/byte counters, and queue stats |
| `<arm>.client.evt`, `<arm>.server.evt` | 32-byte binary frame event logs (`voicebench/src/util.rs`, `analysis/evt.py`) |
| `probe.bin` | UDP probe stream through the shaper (loss, burst lengths, one-way delay) |
| `outage.log` | Wall-clock outage transition timestamps |
| `summary.json`, `traces/<arm>.npz` | Output of `harness.analysis.metrics` |

# VANT-Bench (`vant-bench`)

**Voice Agent Network Transport Benchmark** — an open-source, Apache-2.0 benchmark toolkit for running and task-scoring voice AI agents over **WebRTC**, **WebSocket**, and **Media over QUIC (MOQT)** from scratch. Instead of stopping at packet loss and network delay, `vant-bench` decouples live network transport from model inference via compact frame arrival traces (`.npz`) and evaluates end-to-end agent behavior: speech recognition, tool-call accuracy, multi-turn context tracking, streaming VAD endpointing, downlink cut-off, playback-cursor rollback, closed-loop rate steering, and full-duplex interruption handling.

Benchmark datasets, workload corpora, and recorded live trace archives are hosted on Hugging Face ([`VANT-Bench/vant-bench`](https://huggingface.co/datasets/VANT-Bench/vant-bench)); community rankings live on the [Hugging Face Space Leaderboard](https://huggingface.co/spaces/VANT-Bench/vant-bench-leaderboard). This repository contains strictly the software, live transport harness, Docker testbeds, evaluators, and plug-in SDK needed to run the benchmark from scratch.

**Quick links:**
[60-Second Quickstart](#60-second-quickstart-cpu-only) ·
[Protocol & Scoring Spec](#protocol--scoring-transparency) ·
[Download Datasets (HF)](#download-datasets--trace-archives-hugging-face) ·
[Run Live Harness & Testbed](#step-a-run-the-live-transport-harness-or-docker-testbed) ·
[Run Evaluators & Plug-Ins](#step-b-run-evaluators--custom-plug-ins) ·
[Submit to Leaderboard](#step-c-package--verify-a-leaderboard-submission) ·
[AI Agents: `llms.txt`](llms.txt) & [`AGENTS.md`](AGENTS.md)

---

## Architecture Overview

Voice AI pipelines fall into two paradigms: **turn-based cascaded agents** (streaming VAD, ASR, tool-calling LLM, bursty TTS with playback-cursor rollback) and **concurrent full-duplex models** (neural audio codecs streaming discrete tokens or continuous latents directly into a speech-to-speech LM). `vant-bench` evaluates both paradigms across **37 codec/transport arm definitions** and **23 network impairment profiles** (random loss, wall-clock burst outages, tight uplink rate caps, shared FIFO/`pfifo`/`fq_codel` queues, handovers, wide-area RTTs, LTE traces, and 120 s dynamic trajectories).

![Cascaded vs. Full-Duplex Voice Agents](assets/fig_paradigms.png)

To avoid mixing network nondeterminism with slow model inference, `vant-bench` separates live packet transport from model evaluation across four modular layers: offline payload packing, a Rust live-transport harness on a shared Linux wall-clock shaper, lightweight NumPy (`.npz`) frame arrival traces containing zero raw audio, and pluggable PyTorch, MLX, or OpenAI-compatible HTTP evaluators.

![Four-Layer VANT-Bench Architecture](assets/fig1_architecture.png)

### Protocol & Scoring Transparency

`vant-bench` avoids opaque composite indices and exposes every media encoder flag, MOQ publisher/subscriber parameter, QUIC/WebRTC/WebSocket setting, client playout/sync rule, and mathematical scoring formula explicitly:

- **Full reference specification:** [`docs/protocol-and-scoring-spec.md`](docs/protocol-and-scoring-spec.md) covers all 4 pillars (Opus 1.6.1 / Mimi / Haru media settings, trace-decoupled jitter buffers & multi-track sync, MOQT draft-22 publisher/subscriber/QUIC & WebRTC NACK/XR configs, and exact decomposed metric formulas).
- **Machine-readable arm metadata:** Run `uv run vant-bench list-arms --verbose` or `uv run vant-bench list-arms --json` to inspect `media_config`, `sender_config`, `receiver_config`, `transport_config`, and `playout_config` for all 37 arms.
- **Mandatory submission disclosure:** `vant-bench submit init` scaffolds a structured `stack_config` block in `submission.yaml` (required for `transport` and `codec` tracks under `vant-bench submit verify --strict`) and copies it into `result_bundle.json`.

---

## 60-Second Quickstart (CPU-Only)

Install `vant-bench` and run the built-in end-to-end synthetic pipeline check and quickstart scenarios with no GPU, no model downloads, and no API keys.

### Option A: `uv` (recommended, macOS & Linux)

```bash
git clone https://github.com/ekremcet/vant-bench.git
cd vant-bench
uv sync --extra dev
uv run vant-bench smoke
uv run vant-bench scenario run --tag quickstart
```

Expected: `smoke` passes `5 of 5 steps`, and `scenario run --tag quickstart` ends with `7 scenarios: 7 pass. Exit code 0.` (In read-only sandboxes, set `export UV_CACHE_DIR=/tmp/uv-cache` first.)

### Option B: Standard `pip` / `venv` (Python >= 3.11)

```bash
git clone https://github.com/ekremcet/vant-bench.git
cd vant-bench
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
vant-bench smoke && vant-bench scenario run --tag quickstart
```

### Option C: Turnkey Docker Containers

```bash
# 1. CPU evaluation container (includes libopus 1.6.1 with DRED + Deep PLC pre-built)
docker build -f docker/Dockerfile.eval -t vant-bench:eval .
docker run --rm vant-bench:eval vant-bench scenario run --tag quickstart codec-opus-loss

# 2. Privileged Linux live-transport harness (Rust voicebench + moqtail relay + tc/netns)
docker build -f docker/Dockerfile.harness -t vant-bench:harness .
docker run --rm --privileged vant-bench:harness voicebench version

# 3. 3-container Linux tc/netem drop-in transport testbed (sender -> shaper -> receiver)
docker compose -f testbed/docker-compose.yml config >/dev/null
```

### Optional: Native `libopus 1.6.1` (DRED + Deep PLC)

To run live offline Opus 1.6.1 DRED/LBRR/PLC codec sweeps outside Docker (`cmake`, C compiler, `curl`):

```bash
sh scripts/build_opus.sh
uv run vant-bench scenario run codec-opus-loss
```

---

## Download Datasets & Trace Archives (Hugging Face)

All benchmark workload corpora, recorded live `.npz` arrival trace archives (`vant-bench-traces-v1.0.tar.gz`), and upstream dataset cards live on Hugging Face at [`https://huggingface.co/datasets/VANT-Bench/vant-bench`](https://huggingface.co/datasets/VANT-Bench/vant-bench).

Fetch them into git-ignored `data/` with one CLI command:

```bash
# Download both the unified .npz trace archive (with SHA-256 verification) and Apache-2.0 workload corpora
uv run vant-bench download --what all --out data

# Or download only the workload JSONs or only the trace archive
uv run vant-bench download --what workloads --out data
uv run vant-bench download --what traces --out data

# Validate the unpacked trace archive against the canonical FrameTrace schema
uv run vant-bench validate-trace data/vant-bench-traces-v1.0
uv run vant-bench scenario run trace-archive-v1 --traces data/vant-bench-traces-v1.0
```

See [`DATASET_CARD.md`](DATASET_CARD.md) for archive layout, checksums, and upstream dataset licenses.

---

## Running `vant-bench` From Scratch

### Step A: Run the Live Transport Harness or Docker Testbed

1. **Rust Live Transport Harness (`harness/voicebench/` + Linux `tc`/`netns`):**
   Build and test the Rust endpoints (WebSocket, WebRTC with Opus PLC/LBRR/DRED/NACK/RTX/RTCP XR steering, and 1-hop / 2-hop MOQT draft-22 over `moqtail` or `moqx`):
   ```bash
   (cd harness/voicebench && cargo test --locked)
   (cd harness/voicebench && cargo build --release --locked)
   ```
   On a Linux host with root (or inside `docker/Dockerfile.harness`), pack audio payloads, bring up shaped `tc`/`netem` network namespaces, run transport cells, and export validated `.npz` frame arrival traces:
   ```bash
   python -m harness.prep.export_payloads
   python -m harness.run.packs --payloads data/payloads --out data/packs
   python3 -m harness.run.net up --lanes 0
   python -m harness.run.calibrate --out data/runs/calibration --seconds 60
   python3 -m harness.run.run_matrix --set uplink_loss --out data/runs/uplink --lanes 8 --lane-base 1
   python -m harness.analysis.metrics data/runs/uplink --traces
   vant-bench validate-trace data/runs/uplink
   ```
   See [`harness/README.md`](harness/README.md) and [`docs/architecture.md`](docs/architecture.md).

2. **3-Container Drop-In `tc`/`netem` Testbed (`testbed/`):**
   Attach any external transport or relay (LiveKit, Pipecat, WebTransport, custom MOQT relay) through the JSON-lines/UDP frame bridge ([`testbed/frame_bridge.py`](testbed/frame_bridge.py), [`testbed/PROTOCOL.md`](testbed/PROTOCOL.md)):
   ```bash
   uv run python testbed/examples/udp_echo_transport.py --out /tmp/my-echo-traces
   uv run vant-bench validate-trace /tmp/my-echo-traces
   ```
   See [`docs/testbed.md`](docs/testbed.md) and [`docs/adding-a-transport.md`](docs/adding-a-transport.md).

### Step B: Run Evaluators & Custom Plug-Ins

All 8 plug-in Python ABCs load dynamically via `module:Class` (the current working directory is automatically added to `sys.path`):

```bash
# Inspect all 23 network profiles and 37 codec/transport arms
uv run vant-bench list-profiles
uv run vant-bench list-arms

# 1. Offline libopus 1.6.1 codec sweep (wire rate, concealment/repair, STOI/ESTOI/SI-SDR/LSD)
uv run vant-bench eval-codec --modes opus_plc opus_lbrr opus_dred opus_16k_60ms --regimes clean rand_10 burst_10_240ms

# 2. Closed-loop steering policy benchmark across 120 s dynamic trajectories
uv run vant-bench steer-sim --scenario composite_120s --policy steering_casc_multicodec --policy gcc_adaptive_opus
uv run vant-bench steer-sim --scenario composite_120s --policy examples.custom_steering_policy:LatencyFirstSteeringPolicy

# 3. Cascaded ASR + tool-call scoring (built-in synthetic workload, downloaded HF workloads, or recorded traces)
uv run vant-bench score-cascaded --loss 0 0.1 0.3 --burst-ms 240 --tool-adapter examples.byo_agent.my_agent:RuleToolCaller
uv run vant-bench score-cascaded --workload-dir data/workloads --tool-adapter my_module:MyToolCaller

# 4. Full-duplex interruption judge + lexical evidence guard (and local HTML human audit UI)
uv run vant-bench score-fullduplex --transcripts examples/byo_agent/trials_sample.jsonl --judge examples.byo_agent.my_agent:KeywordJudge --guard --out /tmp/scored.jsonl
uv run vant-bench audit-ui --trials /tmp/scored.jsonl --out data/human_audit --no-open

# 5. Stateful 4-turn dialogue drift & streaming VAD / barge-in interruption simulation
uv run vant-bench score-multiturn --script examples/multiturn/table_booking.json --loss 0 0.1 0.3
uv run vant-bench score-interruption --simulate --vad-adapter energy --json

# 6. Perceptual vs. task scoring on audio pairs or JSONL manifests
uv run vant-bench score-perceptual --ref clean.wav --deg degraded.wav --ref-text "..." --hyp-text "..."

# 7. Runnable end-to-end plug-in examples (Python class, OpenAI-compatible HTTP server, steering, custom trace)
uv run python examples/byo_agent/run_example.py
uv run python examples/openai_api_adapter.py
uv run python examples/custom_steering_policy.py
uv run python examples/custom_transport_trace.py
```

See [`docs/bring-your-own-agent.md`](docs/bring-your-own-agent.md) and [`docs/adding-an-agent.md`](docs/adding-an-agent.md).

### Step C: Package & Verify a Leaderboard Submission

Scaffold, run from scratch, and tamper-verify a community entry across any of the four tracks (`agent`, `codec`, `steering`, `transport`):

```bash
uv run vant-bench submit init /tmp/my-stack --track transport
uv run vant-bench submit run /tmp/my-stack --suite smoke
uv run vant-bench submit verify /tmp/my-stack --strict
```

Publish verified entries to the live Space at [`https://huggingface.co/spaces/VANT-Bench/vant-bench-leaderboard`](https://huggingface.co/spaces/VANT-Bench/vant-bench-leaderboard). See [`docs/submitting.md`](docs/submitting.md).

---

## AI-Agent Onboarding (`llms.txt` & `AGENTS.md`)

Using an AI coding agent (**Claude Code**, **Codex**, **Cursor**, **Antigravity**, **Windsurf**, or **Cline**)? Point it directly to:

- **[`llms.txt`](llms.txt)** — compact [`llmstxt.org`](https://llmstxt.org/)-compliant repository map, fast-start commands, CLI cheat sheet, and all 8 Python ABC import paths.
- **[`AGENTS.md`](AGENTS.md)** — full agent & developer runbook with exact expected outputs, runnable plug-in templates, exit codes, scenario list, and troubleshooting.

---

## Repository Structure

| Path | Description |
|---|---|
| [`vant_bench/`](vant_bench/) | Core Python benchmark SDK: `.npz` trace schema/validator, `libopus 1.6.1` wrapper & Gilbert-Elliott loss channel, plug-in adapters (`adapters/`), closed-loop steering & trajectory simulator (`steering.py`), streaming VAD & interruption evaluator (`interruption.py`), perceptual metrics, lexical judge guard, HF dataset downloader, submission engine, and 16-subcommand CLI |
| [`harness/`](harness/) | Rust live transport harness (`harness/voicebench/` for WebSocket, WebRTC with NACK/RTX & RTCP XR steering, and 1/2-hop MOQT) plus Linux `tc`/`netns` shaper and trace-export scripts |
| [`testbed/`](testbed/) | 3-container Docker Compose Linux `tc`/`netem` drop-in transport testbed, JSON-lines/UDP frame bridge (`frame_bridge.py`), [`PROTOCOL.md`](testbed/PROTOCOL.md), and UDP echo example |
| [`scenarios/`](scenarios/) | 14 declarative executable YAML scenarios and `schema.json` |
| [`schemas/`](schemas/) | Strict JSON Schemas for community `submission.yaml` and `result_bundle.json` bundles |
| [`examples/`](examples/) | Runnable plug-in examples: `byo_agent/`, `openai_api_adapter.py`, `custom_steering_policy.py`, `custom_asr_adapter.py`, `custom_transport_trace.py`, `multiturn/` |
| [`docker/`](docker/) | Turnkey containers: [`Dockerfile.eval`](docker/Dockerfile.eval) (CPU + `libopus 1.6.1`), [`Dockerfile.harness`](docker/Dockerfile.harness) (Linux `netns` + Rust `voicebench` + `moqtail`), and `docker-compose.yml` |
| [`scripts/`](scripts/) | `build_opus.sh`, upstream audio/model fetchers, blinded human audit builder/scorer, and GPU interruption study runner |
| [`assets/`](assets/) | Conceptual architecture and paradigm diagrams (`fig_paradigms.png`, `fig1_architecture.png`) |
| [`docs/`](docs/) & [`mkdocs.yml`](mkdocs.yml) | Documentation site (`uv run mkdocs build --strict`) |
| [`tests/`](tests/) | Unit, codec, scenario, interruption, submission, and repo-hygiene test suite (`uv run pytest`) |

---

## License & Citation

Released under the **Apache License 2.0** ([`LICENSE`](LICENSE); `harness/voicebench` is MIT-licensed). Third-party codecs, datasets, and models retain their upstream licenses ([`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)). Citation metadata is in [`CITATION.cff`](CITATION.cff):

```bibtex
@inproceedings{cetinkaya2027vantbench,
  title     = {VANT-Bench: An Open-Source Benchmark and Trace Dataset for Voice AI over WebRTC, WebSocket, and Media over QUIC},
  author    = {{\c{C}}etinkaya, Ekrem and Kara, Burak},
  booktitle = {Proceedings of the ACM Multimedia Systems Conference (MMSys '27), Open Source Software \& Datasets Track},
  year      = {2027},
  url       = {https://github.com/ekremcet/vant-bench}
}
```

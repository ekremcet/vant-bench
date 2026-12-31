# Changelog

All notable changes to `vant-bench` are documented in this file.

## [1.0.0]

### Added
- **Self-contained from-scratch benchmark SDK (`vant_bench/`)**:
  - `smoke`: 5-step end-to-end CPU check (trace schema, cascaded scoring, lexical judge guard, closed-loop steering simulation, and streaming VAD endpointing).
  - `download`: fetches the SHA-256-verified `.npz` trace archive and Apache-2.0 workload corpora from Hugging Face (`VANT-Bench/vant-bench`).
  - `scenario list|show|validate|run`: 14 declarative executable YAML scenarios validated against `scenarios/schema.json`.
  - `eval-codec`: offline `libopus 1.6.1` (DRED + Deep PLC) codec sweep with wire-rate, concealment/repair, and perceptual metrics (`STOI`, `ESTOI`, `SI-SDR`, `LSD`).
  - `steer-sim`: closed-loop `SteeringPolicy` trajectory simulator (1 Hz / 5 Hz VBR-gated RTCP XR controllers, queue-blind GCC, static policies, and custom `module:Class` plug-ins).
  - `score-cascaded`, `score-fullduplex`, `score-multiturn`, `score-interruption`, `score-perceptual`: modular task evaluators with pluggable `ASRAdapter`, `ToolCallAdapter`, `FullDuplexAdapter`, `SemanticJudgeAdapter`, `CodecAdapter`, `TransportAdapter`, `SteeringPolicy`, and `VADAdapter` ABCs.
  - `audit-ui`: builds and scores a self-contained local blinded HTML human audit reviewer from any scored full-duplex trial JSONL.
  - `submit init|run|verify` and `leaderboard build`: four-track community submission kit (`agent`, `codec`, `steering`, `transport`) with strict JSON Schema validation and `bundle_sha256` tamper detection.
- **Rust live transport harness (`harness/voicebench/`)**: WebSocket, WebRTC (DTLS-SRTP, Opus PLC/LBRR/RED/DRED, RFC 4585 NACK/RTX, 1/5 Hz RTCP XR steering), and 1/2-hop MOQT draft-22 endpoints with Linux `tc`/`netem` network-namespace orchestration (`harness/`).
- **3-container Docker Compose drop-in `tc`/`netem` testbed (`testbed/`)**: JSON-lines/UDP frame bridge (`testbed/frame_bridge.py`) and UDP echo example (`testbed/examples/udp_echo_transport.py`).
- **Turnkey Docker images (`docker/`)**: `Dockerfile.eval` (CPU + `libopus 1.6.1`) and `Dockerfile.harness` (privileged Linux `netns` + Rust `voicebench` + pinned `moqtail` relay).
- **AI-agent onboarding (`llms.txt` & `AGENTS.md`)**: machine-readable map, exact ABC signatures, and runnable plug-in templates.

# VANT-Bench (`vant-bench`)

**Voice Agent Network Transport Benchmark** — `vant-bench` is an open-source, Apache-2.0 benchmark toolkit for running and task-scoring voice AI systems over
**WebRTC**, **WebSocket**, and **Media over QUIC Transport (MOQT)** from scratch. Instead of measuring only packet
loss and network delay, `vant-bench` decouples live packet transport from model inference via compact `.npz`
frame arrival traces and evaluates end-to-end voice agent behavior: speech recognition, tool-call exactness,
multi-turn dialogue tracking, streaming VAD endpointing, downlink cut-off, playback-cursor rollback, closed-loop
rate steering, and full-duplex interruption handling.

- **Three carriers.** WebSocket on TCP; WebRTC with DTLS-SRTP (Opus Deep PLC, LBRR, RED, DRED, RFC 4585 NACK/RTX,
  and 1/5 Hz RTCP XR steering); MOQT draft-22 on `moqtail` or `moqx` over 1-hop and 2-hop topologies.
- **Three audio representations.** Opus (`libopus 1.6.1`), Mimi residual vector quantizer tokens (12.5 Hz), and
  continuous Haru-4B audio latents (7.5 Hz, `int8`).
- **Two agent architectures.** Turn-based cascaded pipelines (`VAD -> ASR -> Tool LLM -> TTS`) and concurrent
  full-duplex speech-to-speech models.
- **Datasets & Leaderboard on Hugging Face.** Benchmark workloads and recorded `.npz` trace archives live at
  [`VANT-Bench/vant-bench`](https://huggingface.co/datasets/VANT-Bench/vant-bench), and community rankings
  live at [`VANT-Bench/vant-bench-leaderboard`](https://huggingface.co/spaces/VANT-Bench/vant-bench-leaderboard).

## Architecture overview

Voice AI systems operate either as turn-based cascaded pipelines or as concurrent full-duplex audio-token loops.
`vant-bench` provides a unified transport and evaluation harness for both paradigms across 37 codec/transport
arm definitions and 23 network impairment profiles.

![Cascaded vs. Full-Duplex Voice Agents](assets/fig_paradigms.png)

To decouple network randomness from slow model inference, `vant-bench` separates execution into four layers:
offline payload packing, a Rust live-transport harness on a shared Linux wall-clock shaper, lightweight `.npz`
arrival traces containing zero raw audio, and pluggable PyTorch, MLX, or OpenAI-compatible HTTP evaluators.

![Four-Layer VANT-Bench Architecture](assets/fig1_architecture.png)

## Where to go

| You want to | Read |
|---|---|
| Install and run the 7 CPU quickstart scenarios in under 2 minutes | [Quickstart](quickstart.md) |
| Run the benchmark as an AI agent with exact expected outputs, ABCs, and templates | [Runbook for agents](agents.md) |
| List, run, or author declarative executable YAML scenarios | [Scenarios](scenarios.md) |
| Understand the 4-layer architecture, wall-clock shaper, and `.npz` trace schema | [Architecture](architecture.md) |
| Score your own ASR, tool-calling LLM, judge, steering policy, or VAD with no API key | [Bring your own agent](bring-your-own-agent.md) |
| Implement plug-in adapters (`ASRAdapter`, `ToolCallAdapter`, `SemanticJudgeAdapter`, `VADAdapter`) | [Adding an agent](adding-an-agent.md) |
| Benchmark your own transport or relay and emit canonical `.npz` traces | [Adding a transport](adding-a-transport.md) |
| Attach any transport container to the 3-container Docker `tc`/`netem` shaper | [Drop-in netem testbed](testbed.md) |
| Package, strictly verify, and submit a stack to the Hugging Face leaderboard | [Submitting a community entry](submitting.md) |

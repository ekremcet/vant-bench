# Third-party notices

The Python SDK, documentation, schemas, and scripts of `vant-bench` are licensed under the
**Apache License 2.0** (see `LICENSE`). The Rust crate `harness/voicebench` declares `MIT` in its `Cargo.toml`.

This repository distributes **no third-party audio clips, model weights, codec source archives, relay binaries,
or recorded traces**. Helper commands download or build external components locally on your machine under their
respective upstream licenses.

## Codecs, transports, and relays

| Component | Version | License | Use |
|---|---|---|---|
| libopus (Xiph.Org) | 1.6.1 (DRED + Deep PLC) | BSD-3-Clause + Xiph patent license | Opus encoder/decoder (`scripts/build_opus.sh` builds in git-ignored `third_party/`) |
| moqtail | crate 0.19.0 / relay `926171a` | Apache-2.0 | MOQT draft-22 library & relay |
| moqx (OpenMOQ relay) | `v0.3.8` | Apache-2.0 | Optional MOQT draft-22 relay on mvfst |
| webrtc-rs (`webrtc`) | 0.13.0 | MIT OR Apache-2.0 | DTLS-SRTP / RTP WebRTC endpoints |
| tokio-tungstenite | 0.26.2 | MIT | WebSocket endpoints |
| wtransport & quinn | 0.7.2 / 0.11.12 | MIT OR Apache-2.0 | WebTransport & QUIC stack |
| Other Rust crates | `harness/voicebench/Cargo.lock` | Per-crate licenses | Dependencies of `voicebench` |
| Linux `tc`, `netem`, `tbf`, `fq_codel` | Linux kernel | GPL-2.0 | Network shaping in `harness/` and `testbed/` |

## External Datasets & Models

Benchmark trace archives and Apache-2.0 workload corpora are hosted on Hugging Face at
`https://huggingface.co/datasets/VANT-Bench/vant-bench` (`vant-bench download`).
Optional upstream audio datasets (Full-Duplex-Bench, LibriSpeech, FLEURS) and open speech/LLM checkpoints
are fetched locally by `scripts/download_data.py` and `scripts/download_models.py` into git-ignored `data/`
and cache directories under their upstream licenses.

## Included Diagrams

`assets/fig1_architecture.png`, `assets/fig_paradigms.png`, and `docs/assets/*.png` are rendered with
DejaVu Sans under its free font license.

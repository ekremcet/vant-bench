# Dataset Card: `VANT-Bench` (`vant-bench`)

All benchmark trace archives and Apache-2.0 workload corpora are hosted on Hugging Face rather than inside this code repository:

- **Hugging Face Dataset:** [`https://huggingface.co/datasets/VANT-Bench/vant-bench`](https://huggingface.co/datasets/VANT-Bench/vant-bench)
- **Live Community Leaderboard:** [`https://huggingface.co/spaces/VANT-Bench/vant-bench-leaderboard`](https://huggingface.co/spaces/VANT-Bench/vant-bench-leaderboard)
- **License:** Apache License 2.0 (zero raw audio clips, zero model weights, zero third-party `license: other` transcripts)

## Download & Verify

Use the built-in CLI command or the `hf` CLI to download the trace archive and workload corpora into git-ignored `data/`:

```sh
# Recommended: downloads and SHA-256 verifies the trace archive + workload JSONs
uv run vant-bench download --what all --out data

# Or via the Hugging Face CLI
hf download VANT-Bench/vant-bench vant-bench-traces-v1.0.tar.gz --repo-type dataset
shasum -a 256 vant-bench-traces-v1.0.tar.gz
# Expected SHA-256: 65120a989f92bc2f1e207c52603269febdf998e5e4857443936b56914d2126d7
tar xzf vant-bench-traces-v1.0.tar.gz -C data/

# Validate every trace file against the canonical FrameTrace schema
uv run vant-bench validate-trace data/vant-bench-traces-v1.0
uv run vant-bench scenario run trace-archive-v1 --traces data/vant-bench-traces-v1.0
```

## Contents on Hugging Face

1. **`vant-bench-traces-v1.0.tar.gz`** (`52.63 MiB` / `55,184,334` bytes, SHA-256 `65120a989f92bc2f1e207c52603269febdf998e5e4857443936b56914d2126d7`):
   - `MANIFEST.json` and `SHA256SUMS.txt` (`5,412` checksummed files)
   - `runs/<set>/<run>/{meta.json,summary.json,traces/*.npz}` — `1,224` live Linux kernel network runs, `2,612` validated `.npz` frame arrival traces (`12,475,632` track-0 frames) across WebSocket, WebRTC, and 1/2-hop MOQT (`moqx`, `moqtail`)
   - `0` raw audio files, `0` model weights, `0` binary payload packs
2. **`workloads/`**:
   - `expected_calls.json` & `tool_schemas.json` — cascaded voice-agent prompts, tool schemas, and expected tool calls (`vant-bench score-cascaded --workload-dir data/workloads`)
   - `multiturn_corpus.json` — 20 four-turn stateful dialogue specs
   - `interruption_corpus.json` — 36 multi-turn barge-in override / tool-pivot / context-drop dialogue specs
3. **`results_tables/`**:
   - Reference CSV/JSON tables archived on Hugging Face for downstream analysis.

## Trace Schema (`FrameTrace` v1)

Each `.npz` file stores per-frame timing and playout outcomes for one transport arm in one run:

| Array | Shape | Dtype | Meaning |
|---|---|---|---|
| `latency_0` (`latency_k`) | `(N,)` | `float32` | One-way arrival delay in ms (`NaN` if packet was lost) |
| `clip_0` (`clip_k`) | `(N,)` | `int16` | Clip index within the session |
| `status_<policy>` | `(N,)` | `int8` | Receiver playout status (`0`=on-time, `1`=late-played, `2`=LBRR repaired, `3`=DRED repaired, `4`=concealed/lost, `5`=reset) |

See [`docs/architecture.md`](docs/architecture.md) and [`vant_bench/schema.py`](vant_bench/schema.py) for the complete validator specification.

## Upstream Audio & Models

Raw audio waveforms and neural model checkpoints are excluded from both GitHub and Hugging Face due to size and third-party licenses. Helper scripts in [`scripts/`](scripts/) (`download_data.py`, `download_models.py`, `extract_clip_texts.py`) fetch upstream datasets and models locally into git-ignored `data/` under their respective licenses (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).

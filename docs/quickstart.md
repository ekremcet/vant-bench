# Quickstart

All commands on this page run on CPU from a fresh clone with no GPU, no model downloads, and no API keys.

With `uv`, prefix commands with `uv run`. With `pip`/`venv`, activate `. .venv/bin/activate` first.

## 1. Install

```sh
uv sync --extra dev
uv run vant-bench --version
```

Expected: `vant-bench 1.0.0`.

Alternative installs:

```sh
# pip / venv (Python >= 3.11)
python3 -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"

# Turnkey Docker evaluation container (includes libopus 1.6.1 with DRED + Deep PLC)
docker build -f docker/Dockerfile.eval -t vant-bench:eval .
```

## 2. Run the from-scratch smoke test & quickstart scenarios

```sh
uv run vant-bench smoke
uv run vant-bench scenario run --tag quickstart
```

`vant-bench smoke` runs five self-contained checks from scratch in under 2 seconds:

1. **Trace schema**: generates a synthetic `.npz` archive in the canonical `FrameTrace` format, validates it, and confirms a corrupted copy is rejected.
2. **Cascaded scoring**: scores clean vs. critical-token-lost turns through the mock recognizer and tool caller.
3. **Judge guard**: confirms the lexical evidence guard removes false positives on silent-user controls.
4. **Steering simulation**: simulates closed-loop queue-drain steering vs. queue-blind GCC on `composite_120s`.
5. **Interruption VAD**: simulates streaming VAD endpointing on clean speech, a 360 ms mid-sentence blackout, and silence.

`scenario run --tag quickstart` runs all 7 CPU quickstart scenarios and checks every expected value (`Exit code 0`).

## 3. Build native `libopus 1.6.1` (optional, for `eval-codec`)

```sh
sh scripts/build_opus.sh
uv run vant-bench eval-codec --modes opus_plc opus_lbrr opus_dred opus_16k_60ms --regimes clean rand_10 burst_10_240ms
uv run vant-bench scenario run codec-opus-loss
```

## 4. Download benchmark datasets & trace archives from Hugging Face

```sh
uv run vant-bench download --what all --out data
uv run vant-bench validate-trace data/vant-bench-traces-v1.0
uv run vant-bench scenario run trace-archive-v1 --traces data/vant-bench-traces-v1.0
```

## 5. Try the plug-in points & submission kit

```sh
uv run python examples/byo_agent/run_example.py      # Python class + local HTTP server + guarded judge
uv run python examples/custom_transport_trace.py     # emit and validate a custom .npz transport trace
uv run python examples/custom_asr_adapter.py         # score a custom ASRAdapter
uv run python examples/openai_api_adapter.py         # OpenAI / Ollama / vLLM / Groq HTTP adapters (mock demo)
uv run python examples/custom_steering_policy.py     # custom SteeringPolicy
uv run vant-bench list-profiles                  # list all 23 network profiles & trajectories
uv run vant-bench list-arms                      # list all 37 codec & transport arms
uv run vant-bench submit init /tmp/my-stack --track transport
uv run vant-bench submit run /tmp/my-stack --suite smoke
uv run vant-bench submit verify /tmp/my-stack --strict
```

## 6. Run the Python & Rust tests

```sh
uv run pytest -rs tests
(cd harness/voicebench && cargo test --locked)
```

## Make targets

| Target | Action |
|---|---|
| `make install` | `uv sync --extra dev` |
| `make smoke` | End-to-end CPU synthetic smoke check |
| `make quickstart` | Run all 7 quickstart scenarios |
| `make scenarios` | Run all scenarios (exit code 3 if optional dependency missing) |
| `make download` | Download trace archive and workloads from Hugging Face into `data/` |
| `make test` | Run Python pytest suite |
| `make rust-test` | Run Rust `harness/voicebench` unit tests |
| `make sync-docs` | Copy `AGENTS.md -> docs/agents.md` and `llms.txt -> docs/llms.txt` |
| `make docs` | Build this MkDocs site (`site/`) |
| `make docker-eval` | Build CPU evaluation container with `libopus 1.6.1` |
| `make docker-harness` | Build privileged Linux `netns` live transport harness container |

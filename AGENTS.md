# Runbook for AI agents and developers

This file tells you how to install `vant-bench`, run every executable benchmark scenario from scratch,
download datasets and traces from Hugging Face, plug in your own adapters or transports, and verify
community submissions. Read `llms.txt` for the compact machine-readable map, `docs/protocol-and-scoring-spec.md`
for every media/MOQ/QUIC/WebRTC/playout parameter and exact score formula, `docs/scenarios.md` to author
a new scenario, and `docs/bring-your-own-agent.md` to score your own model.

`docs/agents.md` is a synced copy of this file for the documentation site (`make sync-docs`).

## 1. What this repository is

`vant-bench` is an open-source, Apache-2.0 benchmark toolkit for running and task-scoring voice AI
transports (**WebRTC**, **WebSocket**, and **Media over QUIC / MOQT**) from scratch. It evaluates end-to-end
agent behavior (recognition, tool calls, multi-turn tracking, streaming VAD endpointing, barge-in rollback,
closed-loop steering, and guarded full-duplex interruptions), not only packet metrics.

All benchmark datasets, workload corpora, and recorded `.npz` live trace archives live on Hugging Face at
`https://huggingface.co/datasets/VANT-Bench/vant-bench`, and the live community leaderboard lives at
`https://huggingface.co/spaces/VANT-Bench/vant-bench-leaderboard`. This repository contains only the
runnable software, live Rust transport harness, Docker `tc`/`netem` testbeds, evaluators, and plug-in SDK.

| Layer | What it does | Needs | Time |
|---|---|---|---|
| CPU quickstart & synthetic scenarios | End-to-end synthetic pipeline, BYO adapters, steering, VAD, trace validation | CPU, Python >= 3.11 | Seconds |
| Native `libopus 1.6.1` codec sweeps | Offline Opus PLC, LBRR, and DRED sweeps (`eval-codec`) | `sh scripts/build_opus.sh` or `docker/Dockerfile.eval` | Seconds |
| Trace replay & neural scoring | Replay downloaded `.npz` traces from Hugging Face through your ASR/LLM/VAD/judge | `vant-bench download` + GPU or HTTP endpoint | Minutes |
| Live transport harness | Run WebSocket, WebRTC, and 1/2-hop MOQT on Linux `tc`/`netem` namespaces | Linux host with root or `docker/Dockerfile.harness` | Minutes to hours |

## 2. Install

Run each command in the root of the clone.

### 2a. `uv` (recommended)

```sh
uv sync --extra dev
uv run vant-bench --version
```

Expected: `vant-bench 1.0.0`. In a read-only sandbox where the home cache cannot be written, set
`export UV_CACHE_DIR=/tmp/uv-cache` before `uv sync`.

### 2b. `pip` / `venv`

```sh
python3 -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"
vant-bench --version
```

### 2c. Docker

```sh
docker build -f docker/Dockerfile.eval -t vant-bench:eval .
docker run --rm vant-bench:eval vant-bench scenario run --tag quickstart codec-opus-loss
```

`Dockerfile.eval` pre-builds `libopus 1.6.1` (DRED + Deep PLC). Add `-v "$PWD/out:/workspace/out"` to keep output files.

## 3. Quickstart: seven from-scratch scenarios in under 5 seconds

```sh
uv run vant-bench smoke
uv run vant-bench scenario run --tag quickstart
```

Expected:
- `smoke` passes `5 of 5 steps` (`trace schema`, `cascaded scoring`, `judge guard`, `steering sim`, `interruption vad`).
- `scenario run --tag quickstart` ends with `7 scenarios: 7 pass. Exit code 0.`

Each scenario writes `result.json`, `stdout.txt`, and `stderr.txt` below `out/scenarios/<name>/`.

## 4. The `scenario` command

```sh
uv run vant-bench scenario list                 # names, needs, time
uv run vant-bench scenario show NAME            # spec file and equivalent command
uv run vant-bench scenario validate             # validate every spec against scenarios/schema.json
uv run vant-bench scenario run NAME [NAME ...]  # run and check
uv run vant-bench scenario run --all            # run every scenario
```

Exit codes of `scenario run`:

| Code | Meaning |
|---|---|
| 0 | Every scenario ran and every check matched |
| 1 | A check failed or a command returned non-zero |
| 2 | Invalid CLI usage or invalid scenario YAML |
| 3 | Nothing failed, and one or more scenarios were skipped due to a missing optional dependency (`libopus` or downloaded trace archive) |

## 5. All scenarios

| Scenario | Kind | Needs | Time | What it runs |
|---|---|---|---|---|
| `byo-toolcall-example` | cascaded | nothing | 10 s | Worked example of your own tool-call model, a rule-based class with no model and no API key |
| `cascaded-burst-synthetic` | cascaded | nothing | 10 s | Cascaded agent under 240 ms loss bursts, 16 user turns, mock recognizer and mock tool-call model |
| `cascaded-random-synthetic` | cascaded | nothing | 10 s | Cascaded agent under single-frame loss, 16 user turns, mock recognizer and mock tool-call model |
| `codec-opus-loss` | codec | libopus | 60 s | Offline libopus 1.6.1 sweep with PLC, LBRR, and DRED under random and burst loss |
| `fullduplex-guard-sample` | fullduplex | nothing | 10 s | Judge and lexical evidence guard on 14 sample interruption trials with silent-user controls |
| `interruption-simulate` | interruption | nothing | 10 s | Streaming VAD endpointing and blackout barge-in simulation on CPU |
| `multi-turn-synthetic` | multiturn | nothing | 10 s | Pilot of a dialogue of four user turns under loss bursts, with mock recognizer and mock tool-call model |
| `smoke` | smoke | nothing | 10 s | End-to-end CPU check of trace schema, cascaded scoring, judge guard, steering, and VAD |
| `steering-cap-to-pfifo` | steering | nothing | 15 s | Closed-loop steering against a queue-blind ladder and two static arms on the trajectory cap_to_pfifo_flip_120s |
| `steering-composite` | steering | nothing | 15 s | Closed-loop steering against a queue-blind ladder and two static arms on the trajectory composite_120s |
| `steering-mobile-commuter` | steering | nothing | 15 s | Closed-loop steering against a queue-blind ladder and two static arms on the trajectory mobile_commuter_120s |
| `steering-office-wifi` | steering | nothing | 15 s | Closed-loop steering against a queue-blind ladder and two static arms on the trajectory office_wifi_pfifo_120s |
| `trace-archive-v1` | trace | trace-archive | 60 s | Validate the unified public v1.0 trace archive and check its run, trace, and frame counts |
| `trace-synthetic` | trace | nothing | 10 s | Write a synthetic trace archive in the real format and validate it against the schema |

## 6. Optional dependencies & Hugging Face dataset

### Native `libopus 1.6.1` (for `codec-opus-loss` and `eval-codec`)

```sh
sh scripts/build_opus.sh
uv run vant-bench scenario run codec-opus-loss
```

Needs `cmake`, a C compiler, and `curl`. Builds `third_party/opus/build/libopus.{dylib,so}` with DRED and Deep PLC enabled.

### Download benchmark datasets & trace archive from Hugging Face

```sh
uv run vant-bench download --what all --out data
uv run vant-bench validate-trace data/vant-bench-traces-v1.0
uv run vant-bench scenario run trace-archive-v1 --traces data/vant-bench-traces-v1.0
```

Downloads the SHA-256-verified unified trace archive (`vant-bench-traces-v1.0.tar.gz`) and Apache-2.0 workload corpora from `https://huggingface.co/datasets/VANT-Bench/vant-bench` into git-ignored `data/`.

## 7. Score your own model or policy (all 8 Python ABCs)

Run the end-to-end offline BYO demo (Python class, local OpenAI-compatible HTTP server, guarded judge):

```sh
uv run python examples/byo_agent/run_example.py
```

Pass your own `module:Class` directly from the current working directory (automatically added to `sys.path`):

```sh
uv run vant-bench scenario run cascaded-burst-synthetic --tool-adapter my_module:MyToolCaller
uv run vant-bench scenario run fullduplex-guard-sample --judge my_module:MyJudge
uv run vant-bench scenario run steering-composite --policy my_module:MyPolicy
uv run vant-bench score-interruption --simulate --vad-adapter my_module:MyVAD --json
```

All 8 plug-in Python ABCs with exact abstract method signatures:

| Interface | Import path | Abstract method(s) & return contract |
|---|---|---|
| `ASRAdapter` | `vant_bench.adapters.base` | `transcribe(self, signal_path_or_tokens: Any, sample_rate: int = 24_000, metadata: dict \| None = None) -> str` |
| `ToolCallAdapter` | `vant_bench.adapters.base` | `predict_calls(self, transcript: str, tool_schemas: list[dict], domain: str) -> list[dict]` (`[{"function": name, "args": {...}}]` or `[]`) |
| `FullDuplexAdapter` | `vant_bench.adapters.base` | `run_interruption_trial(self, context_audio: Any, interrupt_stream: Any, onset_s: float, window_s: float = 10.0) -> FullDuplexOutput` |
| `SemanticJudgeAdapter` | `vant_bench.adapters.base` | `score_response(self, context_text: str, interrupt_text: str, agent_transcript: str) -> JudgeResult` (`JudgeResult` from `vant_bench.guard`; return `self.guarded(...)` with `raw_label` in `ADDRESSED_INTERRUPT`, `CONTINUED_CONTEXT`, `INCOHERENT_OR_SILENT`) |
| `CodecAdapter` | `vant_bench.adapters.base` | `packetize(self, signal: Any, sample_rate: int = 24_000) -> list[bytes]` and `decode(self, packets: list[bytes \| None], sample_rate: int = 24_000) -> Any` |
| `TransportAdapter` | `vant_bench.adapters.base` | `transmit(self, frames: list[dict], profile: str = "clean", mode: str = "local") -> list[dict]` (`[{"seq": int, "recv_ms": float \| None}]`) |
| `SteeringPolicy` | `vant_bench.steering` | `@property def mode(self) -> OperatingMode` and `observe(self, obs: TelemetryWindow) -> SteeringDecision` (`OperatingMode`, `BottleneckRegime`, `TelemetryWindow`, `SteeringDecision` from `vant_bench.steering`) |
| `VADAdapter` | `vant_bench.interruption` | `speech_probs(self, audio: np.ndarray, sample_rate: int = 16_000) -> list[float]` (`SAMPLE_RATE_VAD = 16_000`, 32 ms chunks) |

Minimal runnable plug-in template (save as `my_module.py` in your working directory to run all four commands above):

```python
import numpy as np
from vant_bench.adapters.base import SemanticJudgeAdapter, ToolCallAdapter
from vant_bench.guard import JudgeResult
from vant_bench.interruption import SAMPLE_RATE_VAD, VADAdapter
from vant_bench.steering import (
    BottleneckRegime,
    OperatingMode,
    SteeringDecision,
    SteeringPolicy,
    TelemetryWindow,
)


class MyToolCaller(ToolCallAdapter):
    def predict_calls(self, transcript: str, tool_schemas: list[dict], domain: str) -> list[dict]:
        if not transcript.strip() or not tool_schemas:
            return []
        first = tool_schemas[0].get("function", tool_schemas[0])
        return [{"function": first["name"], "args": {}}]


class MyJudge(SemanticJudgeAdapter):
    def score_response(self, context_text: str, interrupt_text: str, agent_transcript: str) -> JudgeResult:
        return self.guarded("ADDRESSED_INTERRUPT", agent_transcript, agent_transcript, context_text, interrupt_text)


class MyPolicy(SteeringPolicy):
    def __init__(self) -> None:
        self._mode = OperatingMode.WEBRTC_OPUS_20MS_LBRR

    @property
    def mode(self) -> OperatingMode:
        return self._mode

    def observe(self, obs: TelemetryWindow) -> SteeringDecision:
        prev = self._mode
        regime = BottleneckRegime.BYTE_CAP if obs.rtt_inflation_ms >= 50.0 else BottleneckRegime.CLEAN
        self._mode = OperatingMode.WEBRTC_OPUS_12K_40MS if regime == BottleneckRegime.BYTE_CAP else OperatingMode.WEBRTC_OPUS_20MS_LBRR
        return SteeringDecision(obs.time_s, regime, self._mode, self._mode != prev, "minimal_rule")


class MyVAD(VADAdapter):
    def speech_probs(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE_VAD) -> list[float]:
        step = max(1, int(round(sample_rate * self.frame_ms / 1000.0)))
        return [min(1.0, float(np.sqrt(np.mean(audio[i : i + step] ** 2))) * 10.0) for i in range(0, len(audio), step)]
```

## 8. Community submissions & drop-in testbed

Scaffold, execute from scratch, and strictly verify a submission bundle across `agent`, `codec`, `steering`, or `transport`:

```sh
uv run vant-bench submit init /tmp/my-stack --track transport
uv run vant-bench submit run /tmp/my-stack --suite smoke
uv run vant-bench submit verify /tmp/my-stack --strict
```

Test the 3-container Linux `tc`/`netem` bridge locally via the UDP echo example:

```sh
uv run python testbed/examples/udp_echo_transport.py --out /tmp/echo-traces
uv run vant-bench validate-trace /tmp/echo-traces
```

## 9. Tests & live harness

```sh
uv run pytest -rs tests
(cd harness/voicebench && cargo test --locked)
uv run mkdocs build --strict
```

## 10. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `vant-bench: command not found` | Package installed inside `.venv/` | Prefix with `uv run`, or activate `. .venv/bin/activate` |
| `error: Failed to initialize cache ... Operation not permitted` | Read-only home cache in sandbox | Run `export UV_CACHE_DIR=/tmp/uv-cache` first |
| `SKIPPED ... libopus 1.6.1 is not built` (exit code 3) | Optional native codec not built yet | Run `sh scripts/build_opus.sh` or use `docker/Dockerfile.eval` |
| `SKIPPED ... no trace archive` (exit code 3) | Hugging Face trace archive not downloaded yet | Run `uv run vant-bench download --what traces --out data` |
| `ModuleNotFoundError` with `--tool-adapter` / `--policy` / `--vad-adapter` | Module not on `sys.path` | Run from the directory containing the module or set `PYTHONPATH` |
| `DIFF` lines after modifying code | Output changed from pinned expectation | If intended, run `scenario run NAME --write-expected` and review the diff |

## 11. Rules for contributors

- Keep all datasets, trace archives, and empirical results off GitHub (store datasets on Hugging Face; keep `data/` git-ignored).
- After changing any scenario, regenerate the table in section 5 via `uv run vant-bench scenario list --markdown`, then run `make sync-docs`.
- Run `uv run pytest` and `uv run mkdocs build --strict` before committing.

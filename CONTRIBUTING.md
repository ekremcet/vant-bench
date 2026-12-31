# Contributing to vant-bench

Thank you for contributing to `vant-bench`! We welcome new transport adapters, codec arms, cross-platform ASR/LLM/judge/VAD adapters, closed-loop steering policies, executable scenarios, and bug fixes.

## Development Setup

Core tests and CLI commands run on any Linux, macOS, or Windows CPU host with Python 3.11+:

```sh
uv sync --extra dev
```

Optional extras:

- `pip install -e ".[openai]"` — OpenAI-compatible HTTP client extras (note: `OpenAIHTTP*` adapters also work with stdlib `urllib` with zero extra installs).
- `pip install -e ".[torch]"` — Linux/CUDA/CPU PyTorch and `faster-whisper` adapters (`FasterWhisperAdapter`, `TransformersASRAdapter`).
- `pip install -e ".[mlx]"` — Apple Silicon MLX reference stack (exact pins live in `requirements.lock` + `requirements-overrides.txt`).

To build `libopus 1.6.1` (DRED + Deep PLC) locally:

```sh
sh scripts/build_opus.sh
export VANT_BENCH_OPUS_LIB="$PWD/third_party/opus/build/libopus.so"  # or .dylib on macOS
```

## Ways to Contribute

1. **Add a transport or relay**: Emit traces in the `FrameTrace` schema (`vant_bench/schema.py`) and verify with `vant-bench validate-trace`. See `examples/custom_transport_trace.py` and `docs/adding-a-transport.md`.
2. **Add an agent, recognizer, judge, or VAD**: Subclass `ASRAdapter`, `ToolCallAdapter`, `FullDuplexAdapter`, `SemanticJudgeAdapter`, or `VADAdapter`. See `examples/byo_agent/`, `examples/openai_api_adapter.py`, and `docs/adding-an-agent.md`.
3. **Add a closed-loop steering policy**: Subclass `SteeringPolicy` (`vant_bench/steering.py`) and benchmark it with `vant-bench steer-sim --policy your_module:YourPolicy`. See `examples/custom_steering_policy.py`.
4. **Extend the Rust live harness (`harness/voicebench`)**: Run `cargo test --locked` inside `harness/voicebench/`.

## Running Local Verification

Before opening a pull request, run all local checks:

```sh
uv run vant-bench smoke
uv run vant-bench scenario validate
uv run vant-bench scenario run --tag quickstart
uv run pytest -rs tests
(cd harness/voicebench && cargo test --locked)
uv run mkdocs build --strict
```

## Hygiene Rules

- **Keep datasets and generated outputs off GitHub**: Never commit generated output artifacts, large binaries, model weights, audio clips, or raw trace archives (`.wav`, `.flac`, `.npz`, `.vbp`, `.safetensors`). Keep downloaded data, scratch outputs, and build artifacts inside git-ignored `data/`, `out/`, and `third_party/`.
- **Respect upstream dataset licenses**: See `THIRD_PARTY_NOTICES.md`.
- **No machine-specific paths or hostnames**: `tests/test_benchmark.py` scans all tracked files for local home directories and private hostnames.

## License

By contributing to `vant-bench`, you agree that your contributions will be licensed under the Apache License 2.0 (see `LICENSE`; `harness/voicebench` is MIT-licensed).

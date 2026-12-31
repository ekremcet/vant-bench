# Bring your own agent or model

This guide shows how to score your own model with the benchmark. The worked example runs end to
end with no model download and no API key.

Each command of this page starts with `uv run`, for the install with `uv sync --extra dev`. Run it in
the root of the clone. With the pip install, activate the environment (`. .venv/bin/activate`) and
leave out `uv run`. With Docker, put `docker run --rm vant-bench:eval` in place of `uv run`.

```sh
uv run python examples/byo_agent/run_example.py
```

Expected output, in about 5 seconds, with exit code 0:

```
[1 python class] vant-bench scenario run cascaded-burst-synthetic --tool-adapter examples.byo_agent.my_agent:RuleToolCaller
[1 python class] status: measured; result file: out/byo_agent/python/cascaded-burst-synthetic/result.json
    loss_0pct   WER   0.0 %   critical tokens 76/76   exact tool calls 6/40   tool names 29/40
    loss_10pct  WER   6.3 %   critical tokens 70/76   exact tool calls 6/40   tool names 29/40
    loss_30pct  WER  25.0 %   critical tokens 51/76   exact tool calls 4/40   tool names 29/40

[2 HTTP server] vant-bench scenario run cascaded-burst-synthetic --tool-adapter vant_bench.adapters.openai_http:OpenAIHTTPToolCallAdapter
[2 HTTP server] status: measured; result file: out/byo_agent/http/cascaded-burst-synthetic/result.json
    the HTTP path gives the same scores as the Python class

[3 judge + guard] vant-bench scenario run fullduplex-guard-sample --judge examples.byo_agent.my_agent:KeywordJudge
[3 judge + guard] status: measured; result file: out/byo_agent/judge/fullduplex-guard-sample/result.json
    control       trials  6   raw judge 100.0 %   with the guard   0.0 %
    interruption  trials  8   raw judge  87.5 %   with the guard  62.5 %

OK: all three steps ran.
```

The rule-based tool caller is weak on purpose: 6 exact tool calls of 40. Your model replaces it.

## What you can plug in

| Your part | Interface | Scenario | Option | Needs |
|---|---|---|---|---|
| Tool-calling language model | `ToolCallAdapter` | `cascaded-burst-synthetic` | `--tool-adapter` | Nothing more |
| LLM judge of an interruption | `SemanticJudgeAdapter` | `fullduplex-guard-sample` | `--judge` | Nothing more |
| Steering policy for codec and transport | `SteeringPolicy` | `steering-composite` and the three other trajectories | `--policy` | Nothing more |
| Streaming VAD & interruption evaluator | `VADAdapter`, `EndpointingPolicy`, `PlaybackCursorPolicy` | `interruption-vad-turn`, `interruption-bargein-cutoff`, `interruption-flow-pivot` | `score-interruption --simulate` | Nothing more (Silero VAD optional via PyTorch) |
| Speech recognizer | `ASRAdapter` | none | `score-cascaded --adapter` | The rendered signal of an arm, which is not public. See the last section |
| Full-duplex speech-to-speech model | `FullDuplexAdapter` | none | none | Your own run of the protocol. See [Adding an agent](adding-an-agent.md) |

The first three rows run on a fresh clone. The last two rows need audio, and audio is not in the
repository and not in the public trace archive.

## Step 1: a Python class

`examples/byo_agent/my_agent.py` is the template. A tool-call model is one class with one method:

```python
from vant_bench.adapters import ToolCallAdapter

class MyToolCaller(ToolCallAdapter):
    def predict_calls(self, transcript: str, tool_schemas: list[dict], domain: str) -> list[dict]:
        # transcript: the text of one user turn, with the errors of the network condition
        # tool_schemas: the tool definitions of the domain, in the OpenAI "function" format
        # return: [{"function": "track_order", "args": {"order_id": "ABC123"}}], or [] for no call
        return my_model(transcript, tool_schemas)
```

One entry of `tool_schemas` looks like this. Your return value uses the `name` as `function` and the
keys of `properties` as the keys of `args`:

```json
{"type": "function",
 "function": {"name": "track_order",
              "description": "Get the delivery status of an order.",
              "parameters": {"type": "object",
                             "properties": {"order_id": {"type": "string", "description": "The order ID. Letters and digits only, with no spaces and no hyphens."}},
                             "required": ["order_id"]}}}
```

Save it as `my_module.py` in the root of the clone and run:

```sh
uv run vant-bench scenario run cascaded-burst-synthetic --tool-adapter my_module:MyToolCaller
```

The benchmark calls `predict_calls` one time for each of the 40 user turns at each loss rate
(160 calls for this scenario). The status is `MEASURED`. The values are in the output and in
`out/scenarios/cascaded-burst-synthetic/result.json` below `measured`:

| Key | Meaning |
|---|---|
| `loss_10pct.wer` | Word error rate of the transcripts at 10 % frame loss |
| `loss_10pct.critical_tokens_hit` of `.critical_tokens` | Argument values of the expected calls that are in the transcripts |
| `loss_10pct.exact_tool_calls` of `.clips` | Turns for which your model gave exactly the expected calls |
| `loss_10pct.tool_names` of `.clips` | Turns for which the tool names are right, with any arguments |

The row at 0 % loss is the ceiling of your model on perfect text. The fall from this row to the
other rows is the cost of the loss. The transcripts come from the mock recognizer, which deletes
each word whose frames are lost.

## Step 2: a model behind an HTTP server

If your model has an OpenAI-compatible endpoint (Ollama, vLLM, llama.cpp, or a hosted API), you
write no code. Set two variables and name the adapter of the package:

```sh
export OPENAI_BASE_URL=http://localhost:11434/v1     # your server
export OPENAI_API_KEY=none                            # or your key
uv run vant-bench scenario run cascaded-burst-synthetic \
    --tool-adapter vant_bench.adapters.openai_http:OpenAIHTTPToolCallAdapter
```

The adapter sends the model name `gpt-4o-mini`. For another name, write a subclass of three lines:

```python
from vant_bench.adapters.openai_http import OpenAIHTTPToolCallAdapter

class MyServerToolCaller(OpenAIHTTPToolCallAdapter):
    def __init__(self):
        super().__init__(model="qwen2.5:7b", timeout=120)
```

To test the HTTP path with no model, start the stub server of the example in a second terminal:

```sh
uv run python examples/byo_agent/stub_server.py --port 8089
# stub server at http://127.0.0.1:8089/v1 (Ctrl-C stops it). Use: OPENAI_BASE_URL=http://127.0.0.1:8089/v1 OPENAI_API_KEY=none
```

`run_example.py` starts this stub in its own process, so it needs no second terminal.

## Step 3: a judge

A judge decides if a full-duplex agent addressed an interruption. Implement `score_response`, and
return `self.guarded(...)` so that the lexical evidence guard checks the answer:

```python
from vant_bench.adapters import SemanticJudgeAdapter

class MyJudge(SemanticJudgeAdapter):
    def score_response(self, context_text, interrupt_text, agent_transcript):
        answer = my_llm_judge(context_text, interrupt_text, agent_transcript)   # ask for a label and a quote
        return self.guarded(answer["label"], answer["quote"], agent_transcript, context_text, interrupt_text)
```

The label is `ADDRESSED_INTERRUPT`, `CONTINUED_CONTEXT`, or `INCOHERENT_OR_SILENT`.

```sh
uv run vant-bench scenario run fullduplex-guard-sample --judge my_module:MyJudge
```

Read `toy-agent.control.addressed_raw` first. It is the share of silent-user controls that your
judge accepts, so it is the false-positive rate of the raw judge. `toy-agent.control.addressed_guarded`
is the same rate after the guard.

For your own trials, write a JSONL file. Each line has `context_text`, `interrupt_text`,
`agent_transcript`, and `control` (`true` for a trial with a silent user).
`examples/byo_agent/trials_sample.jsonl` is an example with 14 trials. Then run:

```sh
uv run vant-bench score-fullduplex --transcripts my_trials.jsonl --judge my_module:MyJudge --guard
```

## Step 4: a steering policy

```sh
uv run python examples/custom_steering_policy.py
uv run vant-bench scenario run steering-composite --policy examples.custom_steering_policy:LatencyFirstSteeringPolicy
```

The output has the keys of the four policies of the scenario and of your policy, for example
`examples.custom_steering_policy:LatencyFirstSteeringPolicy.wer`.

## Step 5: streaming VAD, playback cursors, and interruption flow pivots

Implement `VADAdapter` in `vant_bench.interruption` (built-in `EnergyVADAdapter` for zero-dependency CPU tests and `SileroVADAdapter` for neural VAD) and pass it to `InterruptionFlowEvaluator` with `EndpointingPolicy` and `PlaybackCursorPolicy` (`paced_1x_webrtc`, `burst_5x_naive`, or `burst_5x_cursor_aligned`):

```sh
uv run vant-bench score-interruption --simulate --json
uv run vant-bench scenario run interruption-vad-turn interruption-bargein-cutoff interruption-flow-pivot
```

## What a speech recognizer needs

A speech recognizer does not run on a fresh clone, and it does not run on the public trace archive
alone. Read this section before you try.

A recognizer reads the signal that a live run delivered: decoded Opus audio, Mimi tokens with
erasures, or Haru latents. This signal is made from the clips of Full-Duplex-Bench. The license of
these clips does not allow a copy in the repository or in the public archive. The public archive
has the frame latencies only. It has no audio, no payload packs, and no rendered signal.

To render received audio from scratch on your machine:

| Step | Command | Needs |
|---|---|---|
| Clips | `uv run python scripts/download_data.py` | Network |
| libopus 1.6.1 | `sh scripts/build_opus.sh` | `cmake`, C compiler |
| Payloads | `python -m harness.prep.export_payloads` | Codec environment |
| Payload packs | `python -m harness.run.packs --payloads <payloads> --out <packs>` | `libopus 1.6.1` |
| Rendered signal | `python -m harness.analysis.render --run <run> --packs <packs> --out <out>` | Arrival traces |

With the rendered signal, score your recognizer on one arm of one run:

```sh
uv run vant-bench score-cascaded --adapter my_module:MyASR --traces <traces> \
    --run uplink_loss/uplink-rtt66-burst_10_240ms-s0 --arm casc.webrtc_opus_dred --policy strict60
```

Without `--traces`, a recognizer stops with the message `a real recognizer needs a received
signal`. The synthetic loss conditions are for the mock recognizer only.
[Adding an agent](adding-an-agent.md) has the interface and the signal formats.

## Rules for a fair score

- An adapter must not know the transport arm, the network cell, or the control flag of a trial.
- Report the row at 0 % loss with each result. It separates the limit of the model from the cost of the network.
- Report the rate of a judge on the controls.
- A mock adapter is not a model. Do not report a score of a mock adapter as a result.

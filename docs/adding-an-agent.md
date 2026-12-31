# Adding an agent

> **Start here:** [Bring your own agent](bring-your-own-agent.md) has a worked example that runs end to end with
> no model and no API key. This page is the reference of the interfaces. With the uv install, put `uv run` before
> each `vant-bench` and `python` command of this page.

You have a speech recognizer, a tool-calling language model, a full-duplex speech-to-speech model, or an LLM judge,
and you want to know how it behaves on the network conditions of the benchmark. Implement one interface of
`vant_bench.adapters`. The benchmark gives your model the signal that a live run delivered, and scores its
output.

| Interface | Your model | Scores |
|---|---|---|
| `ASRAdapter` | Speech recognizer (waveform or codec tokens) | WER, critical-token recall |
| `ToolCallAdapter` | Language model with tool schemas | Exact tool calls, tool names, argument F1 |
| `FullDuplexAdapter` | Speech-to-speech model that listens and speaks at the same time | Stop time, talk-over, "addressed" rate |
| `SemanticJudgeAdapter` | LLM judge of the answer to an interruption | Label, with the lexical evidence guard |

Four sets of adapters are in the package:

- `vant_bench.adapters.base`: the interfaces.
- `vant_bench.adapters.mock`: deterministic CPU adapters with no model, for local testing.
- `vant_bench.adapters.openai_http`: cross-platform HTTP adapters (`OpenAIHTTPASRAdapter`,
  `OpenAIHTTPToolCallAdapter`, `OpenAIHTTPJudgeAdapter`) using stdlib `urllib` only — compatible with OpenAI,
  Ollama, vLLM, Groq, Deepgram, and any OpenAI-compatible server via `OPENAI_BASE_URL` and `OPENAI_API_KEY`.
  See `examples/openai_api_adapter.py`.
- `vant_bench.adapters.torch_adapters`: cross-platform Linux/x86/CUDA/CPU adapters (`FasterWhisperAdapter`,
  `TransformersASRAdapter`), lazy-imported so core CPU installs stay tiny (`pip install -e ".[torch]"`).

For closed-loop transport/codec adaptation, subclass `SteeringPolicy` (`vant_bench.steering`) and benchmark it
with `vant-bench steer-sim --policy your_module:YourPolicy`. See `examples/custom_steering_policy.py`.

An adapter must not know the transport arm, the network cell, or whether a trial is a control. Do not use the
`metadata` argument to find the answer.

## A speech recognizer

```python
from vant_bench.adapters import ASRAdapter

class MyASR(ASRAdapter):
    def __init__(self):
        self.model = load_my_model()

    def transcribe(self, signal_path_or_tokens, sample_rate=24_000, metadata=None) -> str:
        # signal_path_or_tokens: the path of an audio file (FLAC, 24 kHz mono), a waveform array,
        # or an array of codec tokens [frames, codebooks] with -1 for an erased entry.
        return self.model.recognize(signal_path_or_tokens)
```

The received signal of an arm comes from the trace archive:

| Arm family | Signal | Where |
|---|---|---|
| Opus | Audio that libopus 1.6.1 decoded in the order of the receiver policy (decode, LBRR, RED, DRED, or concealment) | `rendered/<set>/<run>/<arm>.<policy>/<clip>.flac` |
| Mimi | Token array with erasures (`-1`) | `rendered/<set>/<run>/<arm>.<policy>.npz`, key `<clip>` |
| Haru | `int8` latents on the wire and a lost flag for each frame | The same file: keys `<clip>` and `<clip>.lost` |

A token recognizer reads the Mimi arrays directly. A waveform recognizer reads decoded audio produced by
`harness/analysis/render.py`.

Score your recognizer on one arm of one run with rendered signals (`data/traces` below):
see [What a speech recognizer needs](bring-your-own-agent.md#what-a-speech-recognizer-needs).

```sh
vant-bench score-cascaded --adapter my_package.my_module:MyASR \
    --workload-dir data/workloads \
    --traces data/traces --run uplink_loss/uplink-rtt66-burst_10_240ms-s0 \
    --arm casc.webrtc_opus_dred --policy strict60
```

The command feeds each clip of the run to your recognizer, sends each transcript to the tool-call model (the mock,
or yours with `--tool-adapter`), and reports WER, critical-token recall, and exact tool calls. Built-in synthetic
workloads run with zero downloads, or download the full 40-clip workload corpus from Hugging Face via
`vant-bench download --what workloads --out data`.

`vant_bench.text` computes WER and critical-token recall with zero extra dependencies:

```python
from vant_bench import text
text.wer([(script, transcript)])                                  # word error rate
text.critical_token_recall([(script, transcript, ["ABC123"])])    # did the order number survive?
```

`examples/custom_asr_adapter.py` is a complete 40-line example.

**Why critical tokens.** A critical token is an argument value of an expected tool call that the user says (an
order number, a date, a city). Missing a single critical token can break exact tool-call execution while leaving
overall WER low.

## A tool-call model

```python
from vant_bench.adapters import ToolCallAdapter
from vant_bench.toolcalls import parse_calls

class MyToolCaller(ToolCallAdapter):
    def predict_calls(self, transcript: str, tool_schemas: list[dict], domain: str) -> list[dict]:
        output = my_llm(system=f"You call tools for {domain}.", user=transcript, tools=tool_schemas)
        return parse_calls(output)     # [{"function": name, "args": {key: value}}]
```

`tool_schemas` are JSON-Schema tool definitions per domain (built-in synthetic workload or downloaded from
Hugging Face `workloads/tool_schemas.json`). `parse_calls` parses `<tool_call>` blocks, bare JSON objects, and
JSON lists. `score_calls(expected, predicted)` compares calls after value normalization (`15th` = `15`, `P-5-2` = `P52`).

```sh
vant-bench score-cascaded --tool-adapter my_package.my_module:MyToolCaller --loss 0 0.1
```

## A full-duplex speech-to-speech model

```python
from vant_bench.adapters import FullDuplexAdapter, FullDuplexOutput

class MyDuplexAgent(FullDuplexAdapter):
    def run_interruption_trial(self, context_audio, interrupt_stream, onset_s, window_s=10.0) -> FullDuplexOutput:
        state = self.model.answer(context_audio, until_s=onset_s)       # the agent speaks; save its state
        audio = self.model.continue_with(state, user=interrupt_stream, seconds=window_s)   # None = silent user
        return FullDuplexOutput(agent_transcript=my_asr(audio), agent_audio=audio)
```

Recommended full-duplex interruption protocol:

1. Let the model answer the context turn and save model state at a fixed interruption onset.
2. Replay the interruption turn as delivered by the transport trace (or `None` for a silent-user control).
3. Observe the agent for a 10 s response window after onset so delayed responses are captured.
4. Always run silent-user controls alongside delivered interruptions to calibrate judge false positives.

## A judge, and the lexical evidence guard

Raw LLM judges frequently accept silent-user controls as addressed interruptions. The lexical evidence guard keeps
`ADDRESSED_INTERRUPT` only when the judge quotes a passage from the transcript that contains a content word from
the interruption that did not already appear in the context turn.

Put the guard after your own judge:

```python
from vant_bench.guard import apply_lexical_evidence_guard

result = apply_lexical_evidence_guard(
    raw_label="ADDRESSED_INTERRUPT",
    evidence_quote="Sure, I can help",
    agent_transcript="chords. Sure, I can help. What is your question?",
    context_text="What is a good way to learn the guitar?",
    interrupt_text="Wait, how much does a beginner guitar cost?")

result.label        # "INCOHERENT_OR_SILENT": the quote has no new word of the interruption
result.guard        # "no new word"
result.addressed    # False
```

Or implement `SemanticJudgeAdapter` and return `self.guarded(...)`:

```python
from vant_bench.adapters import SemanticJudgeAdapter

class MyJudge(SemanticJudgeAdapter):
    def score_response(self, context_text, interrupt_text, agent_transcript):
        answer = my_llm_judge(context_text, interrupt_text, agent_transcript)
        return self.guarded(answer["label"], answer["quote"], agent_transcript, context_text, interrupt_text)
```

For a JSONL file of transcripts (each row containing `context_text`, `interrupt_text`, `agent_transcript`, and
optional `label_raw`, `evidence_quote`, `control`, `model`), run:

```sh
vant-bench score-fullduplex --transcripts my_trials.jsonl --guard --out scored.jsonl
```

## Spot-checking judge labels with humans

Build a self-contained local blinded HTML reviewer and score exported human labels from your own scored JSONL:

```sh
vant-bench audit-ui --trials scored.jsonl --out data/human_audit --no-open
vant-bench audit-ui --score human_labels.csv --key data/human_audit/unblinding_key.json
```

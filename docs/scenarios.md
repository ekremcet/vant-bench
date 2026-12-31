# Scenarios

A scenario is one named, fixed run of the benchmark. Its spec file has the config, the seed, and
the expected key values of the output. One command runs it and checks the output.

The commands of this page start with `uv run`, for the install with `uv sync --extra dev`. With the pip
install, activate the environment and leave out `uv run`.

```sh
uv run vant-bench scenario list
uv run vant-bench scenario show steering-composite
uv run vant-bench scenario validate
uv run vant-bench scenario run steering-composite
uv run vant-bench scenario run --tag quickstart
uv run vant-bench scenario run --all
```

The [runbook](agents.md) lists each scenario with its expected values, the exit codes, and the
output files.

`scenario validate` and `scenario run` (and `scenario show`) accept either a registered scenario name or a
direct path to a custom YAML file, for example `vant-bench scenario validate /tmp/my-scenario.yaml` or
`vant-bench scenario run /tmp/my-scenario.yaml`. The file name without `.yaml` must equal the `name`
field of the spec.

## The spec file

A spec file is `scenarios/<name>.yaml`. The schema is `scenarios/schema.json` (JSON Schema, draft
2020-12). This is the full file of one scenario:

```yaml
name: fullduplex-guard-sample
title: Judge and lexical evidence guard on 14 sample interruption trials with silent-user controls
description: >
  Labels the trials of examples/byo_agent/trials_sample.jsonl with the lenient mock judge, then applies
  the lexical evidence guard. Six trials are controls with a silent user. The raw judge accepts the
  controls and the guard removes these labels. With --judge the same trials score your own judge.
kind: fullduplex
tags: [quickstart, fullduplex]
seed: 0
config:
  transcripts: examples/byo_agent/trials_sample.jsonl
  judge: mock
  guard: true
resources: {seconds: 10, memory_mb: 300}
expected:
  "trials": 14
  "toy-agent.control.count": 6
  "toy-agent.control.addressed_raw": 0.6667
  "toy-agent.control.addressed_guarded": 0.0
  "toy-agent.control.lexical": 0.0
  "toy-agent.interruption.count": 8
  "toy-agent.interruption.addressed_raw": 0.875
  "toy-agent.interruption.addressed_guarded": 0.625
  "toy-agent.interruption.lexical": 0.625
```

| Key | Required | Meaning |
|---|---|---|
| `name` | Yes | The name. It is equal to the file name without `.yaml` |
| `title` | Yes | One line for `scenario list` |
| `description` | Yes | What the scenario measures and how to read the output |
| `kind` | Yes | The command that runs the scenario. See the table below |
| `tags` | No | Free labels. `scenario run --tag quickstart` runs each scenario with the tag |
| `requires` | No | What the machine needs in addition to the package: `libopus`, `matplotlib`, `pystoi`, `scipy`, `soundfile`, `trace-archive`, `fdb-texts`, `linux-netem` |
| `seed` | Yes | The seed of each random choice |
| `config` | Yes | The arguments of the command. The keys depend on `kind` |
| `resources` | Yes | Upper limits on a laptop CPU: `seconds`, `memory_mb`, and `network: true` if the run needs Internet access |
| `paper` | No | The result table or the document that has the same values |
| `expected` | Yes | Key values of the output. It is the last block of the file |

## Kinds

| Kind | Command | Keys of `config` | Keys of the output |
|---|---|---|---|
| `smoke` | `smoke --json` | none | `steps_passed`, `steps_total`, `step.<name>` |
| `trace` | `validate-trace DIR --json` | `source` (`synthetic` or `archive`), `max_runs` | `valid`, `runs`, `trace_files`, `frames`, `errors`, `warnings` |
| `cascaded` | `score-cascaded` | `loss` (list), `burst_ms`, `clips`, `tool_adapter` | For each loss rate, `loss_<n>pct.wer`, `.critical_tokens_hit`, `.exact_tool_calls`, `.tool_names`, `.lost_frames` |
| `fullduplex` | `score-fullduplex --json` | `transcripts`, `judge`, `guard` | For each model and for `control` and `interruption`: `.count`, `.addressed_raw`, `.addressed_guarded`, `.lexical` |
| `multiturn` | `score-multiturn --json` | `script`, `loss` (list), `burst_ms`, `sessions` | For each loss rate: `.turn<k>_exact`, `.session_exact`, `.own_errors`, `.carried_errors` |
| `steering` | `steer-sim --json` | `trajectory`, `segments`, `policies`, `sessions` | For each policy: `.regime_acc`, `.conv_latency_s`, `.switches_per_session`, `.wire_kbps`, `.unrecovered_loss`, `.in_240ms_budget` |
| `interruption` | `score-interruption --simulate --json` | `vad_adapter`, `silence_ms`, `blackout_ms` | `vad`, `clean_premature_eot`, `degraded_premature_eot`, `silent_false_bargein` |
| `codec` | `eval-codec --json` | `modes`, `regimes`, `duration`, `perceptual` | For each mode and regime: `.transport_kbps`, `.lost_frac`, `.repaired_frac`, `.concealed_frac` |

`scenario show NAME` prints the exact command of a scenario. You can run this command directly.

## Expected values

A value of `expected` is a number, a text, or `true` or `false`. A number matches when the
difference is 0.000001 or less. Give a wider limit in the form `{value: 0.885, tol: 0.02}`, for
example for a value that depends on the CPU. Text and `true` or `false` must be equal.

A scenario does not need each output key in `expected`. Keys that are not there are not checked.
`result.json` has all measured keys.

## Add a scenario

1. Copy a spec file of the same kind to `scenarios/<new-name>.yaml`. Change `name`, `title`,
   `description`, `config`, and `seed`. Leave the copied `expected` block as it is: the schema needs one
   entry or more, and step 3 replaces the block.
2. Run `vant-bench scenario validate <new-name>`.
3. Run `vant-bench scenario run <new-name> --write-expected`. The command writes the measured
   values into the `expected` block. This run reports `FAIL` with exit code 1, because the old block does not match. This is expected.
   In a script, do not stop on the exit code of this step.
4. Run `vant-bench scenario run <new-name>` two times. Both runs must report `PASS`. If a value
   changes from run to run, the scenario is not fixed by its seed; find the cause first.
5. Read the `expected` block. Remove keys that are not stable on other machines, or give them a `tol`.
6. Copy the table of `vant-bench scenario list --markdown` into section 5 of `AGENTS.md`, run
   `make sync-docs`, and run `pytest tests/test_scenarios.py`. The test runs each scenario. Until you do
   this step, `pytest` has one failed test: it compares the table of `AGENTS.md` with the scenario list.

### A new steering trajectory

A steering scenario can define its own trajectory. Give a new name and the segments:

```yaml
kind: steering
seed: 0
config:
  trajectory: short_outage_50s
  segments:
    - {regime: clean, seconds: 20}
    - {regime: burst_loss, seconds: 10}
    - {regime: clean, seconds: 20}
  sessions: 16
  policies: [steering_casc_multicodec, gcc_adaptive_opus]
```

The regimes are `clean`, `rand_loss`, `burst_loss`, `byte_cap`, and `shared_pfifo`.

The same trajectory on the command line:

```sh
uv run vant-bench steer-sim --trajectory short_outage_50s=clean:20,burst_loss:10,clean:20
```

## Notes

- Every scenario in `scenarios/` executes from scratch on CPU without pre-computed result tables.
- Optional scenarios declare `requires: [libopus]` (built via `sh scripts/build_opus.sh`) or
  `requires: [trace-archive]` (downloaded via `vant-bench download --what traces --out data`).
- Live Linux kernel `tc`/`netem` harness runs live under `harness/` and `testbed/`.

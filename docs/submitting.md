# Submitting a community entry

`vant-bench` ships a four-track community submission kit: scaffold an entry, run it on canonical
CPU-only workloads, verify every metric deterministically, and publish it on the live leaderboard.

The live public leaderboard is the Hugging Face Space
[`VANT-Bench/vant-bench-leaderboard`](https://huggingface.co/spaces/VANT-Bench/vant-bench-leaderboard).
The source repository is [`ekremcet/vant-bench`](https://github.com/ekremcet/vant-bench) and the trace
dataset is [`VANT-Bench/vant-bench`](https://huggingface.co/datasets/VANT-Bench/vant-bench).

## 1. Quickstart

```sh
vant-bench submit init my-submission --track transport --name "My transport" --org "My lab"
vant-bench submit run my-submission --suite core
vant-bench submit verify my-submission --strict
```

The four tracks are:

| Track | Plug-in entrypoint | What `submit run` executes |
|---|---|---|
| `agent` | `adapter:Class` (`ToolCallAdapter`, `FullDuplexAdapter`) or `https://...` HTTP endpoint | Canonical impaired transcripts/traces across the suite regimes; emits `predictions.jsonl` |
| `codec` | `adapter:Class` with `packetize(signal, sample_rate)` and `decode(packets, sample_rate)` | Frame packetization plus loss/concealment replay; emits `predictions.jsonl` |
| `steering` | `adapter:Class` subclassing `SteeringPolicy` or implementing `decide(telemetry) -> action` | Closed-loop steering simulator over multi-regime trajectories; emits `predictions.jsonl` |
| `transport` | `bridge_transport:Class` with `transmit(frames, profile, mode)` or Docker Compose mode | Frame-bridge sidecar recording validated `.npz` traces; emits `traces/` and `result_bundle.json` |

`submit init` writes `submission.yaml`, a runnable starter `adapter.py` (or `Dockerfile` and
`bridge_transport.py` for `transport`), and a short `README.md`. Replace the starter implementation and
update `submission.yaml`.

## 2. `submission.yaml` (`schemas/submission.schema.json`)

The strict manifest schema requires every one of these fields and rejects unknown keys:

| Field | Meaning |
|---|---|
| `schema_version` | `"1.0"` or `"1.1"` (`submit init` writes `"1.1"`) |
| `id` | URL-safe lowercase id (for example `my-webrtc-stack`) |
| `name`, `organization` | Display metadata |
| `track` | `agent`, `codec`, `steering`, or `transport` |
| `access` | `open` (locally verifiable) or `api` (remote endpoint; self-reported) |
| `license`, `code_url` | License id and public `http(s)` source URL |
| `entrypoint` | `module:Class` relative to the submission directory, or an `http(s)` endpoint URL for API agents |
| `description`, `hardware`, `created_at` | Human description, hardware note, and ISO date `YYYY-MM-DD` |
| `stack_config` | Structured configuration disclosure (`media`, `sender`, `receiver`, `transport`, `playout_sync`). **Required** for `transport` and `codec` tracks under `submit verify --strict`, and copied verbatim into `result_bundle.json`. See [Protocol & scoring spec](protocol-and-scoring-spec.md). |

## 3. `result_bundle.json` (`schemas/result_bundle.schema.json`)

The strict bundle schema validates top-level metadata (`schema_version`, `submission_id`, `track`, `suite`,
`verified_badge`, `benchmark_version`, `dataset_repo = "VANT-Bench/vant-bench"`, `dataset_sha256`,
`regimes`, `bundle_sha256`, `recomputed_metrics_match`, `provenance`) and each regime object. Each regime
may report any of the verified metric keys `wer_pct`, `exact_tool_pct`, `latency_p95_ms`, `wire_kbps`,
`guarded_rate_pct`, `delivery_pct` and must report `clip_count`, `trace_checks`, and
`recomputed_metrics_match`.

`bundle_sha256` is the SHA-256 of the canonical sorted-key JSON of the bundle without `bundle_sha256`.
Editing any metric, provenance entry, or artifact digest without recomputing the bundle hash is detected
immediately.

`provenance` records raw run artifacts (`artifacts`: relative path plus SHA-256) or source tables
(`source_tables`: relative path, file SHA-256, exact row selector, and column/scale mapping).

## 4. Suites and coverage

Suites block cherry-picking by requiring canonical regime coverage and a minimum number of clips per regime:

| Suite | Minimum clips per regime | Required regimes (transport / codec / agent) |
|---|---|---|
| `smoke` | 3 | `burst_240ms`, `uplink_32kbps` |
| `core` | 4 | transport: `burst_240ms`, `uplink_32kbps`, `shared_pfifo`, `handover_1200ms`; codec/agent: `burst_240ms`, `uplink_32kbps`, `shared_pfifo`, `full_duplex` |
| `extended` | 6 | core regimes plus at least 6 canonical regimes total |
| `full` | 8 | all 8 canonical regimes |

The `steering` track always requires the `closed_loop_steering` regime (with increasing clip coverage by
suite). Canonical regimes are `burst_240ms`, `uplink_32kbps`, `shared_pfifo`, `handover_1200ms`,
`full_duplex`, `closed_loop_steering`, `two_hop_moqt`, and `multiturn_noisy`.

## 5. What `submit verify` checks

`vant-bench submit verify <dir-or-bundle> [--strict]` accepts one or more submission directories or
`result_bundle.json` files and exits non-zero with actionable diagnostics on any failure:

1. Strict JSON Schema validation of `submission.yaml` and `result_bundle.json`.
2. Cross-field consistency (`submission_id`, `track`, dataset repo and unified archive SHA-256, benchmark version).
3. Deterministic `bundle_sha256` recomputation (detects manual tampering).
4. Required regime and clip coverage for the declared suite (blocks cherry-picking).
5. If `predictions.jsonl` is present, deterministic metric recomputation from raw prediction rows.
6. If `traces/` is present, full `validate-trace` validation and deterministic recomputation of delivery,
   P95 latency, wire rate, clip count, and trace checks from the `.npz` arrays and run metadata.
7. If `provenance.source_tables` is present, SHA-256 verification and row-level CSV recomputation of every
   declared metric.
8. Hygiene scan for zero secrets/credential literals, zero raw audio files, and zero local absolute path leaks.
9. `verified_badge` assignment: `access: open` with full local recomputation earns `verified_open`;
   `access: api` is labelled `self_reported_api`. A mismatched badge is an error.
10. `--strict` additionally fails on warnings and requires complete deterministic recomputation evidence.

## 6. Badges

- **Verified Open** (`verified_open`): open source, locally runnable, schema-valid, hash-valid, fully
  recomputable from raw predictions/traces or committed source CSV provenance.
- **Self-Reported / API** (`self_reported_api`): remote API endpoint where the submitter ran the canonical
  suite outside the verifier; schema, coverage, hash, and hygiene are still enforced.

## 7. Publishing to the Hugging Face Leaderboard

Run strict local verification on your submission directory before publishing:

```sh
vant-bench submit verify my-submission --strict
```

To build static leaderboard files from a local directory of verified submissions and publish to Hugging Face Spaces:

```sh
vant-bench leaderboard build \
  --submissions-dir /path/to/submissions \
  --out-dir /tmp/leaderboard
```

The live public leaderboard is hosted at
[`https://huggingface.co/spaces/VANT-Bench/vant-bench-leaderboard`](https://huggingface.co/spaces/VANT-Bench/vant-bench-leaderboard).
See [Drop-in netem testbed](testbed.md) for the transport bridge and Docker Compose harness.

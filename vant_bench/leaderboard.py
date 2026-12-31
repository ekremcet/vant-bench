"""Static editorial leaderboard for verified community submissions.

``vant-bench leaderboard build`` verifies every directory below the
submissions root with :func:`vant_bench.submission.verify_submission` in
strict mode, then emits ``leaderboard.json``, a self-contained static
``index.html`` (warm monochrome editorial style, interactive filters, sortable
table, SVG Pareto scatter, and submit instructions), a Hugging Face static
Space ``README.md`` with valid YAML frontmatter, and ``docs/leaderboard.md``.
"""

from __future__ import annotations

import html as _html
import json
from pathlib import Path

from . import __version__
from .submission import (
    CANONICAL_REGIMES,
    DATASET_REPO,
    DATASET_SHA256,
    DATASET_URL,
    GITHUB_URL,
    LEADERBOARD_URL,
    REGIME_ORDER,
    SubmissionError,
    verify_submission,
)

REGIME_LABELS = [{"id": "all", "label": "All Regimes Summary"}] + [
    {"id": key, "label": CANONICAL_REGIMES[key]} for key in REGIME_ORDER
]
TRACKS = ["transport", "codec", "steering", "agent"]
BADGES = [
    {"id": "all", "label": "All"},
    {"id": "verified_open", "label": "Verified Open"},
    {"id": "self_reported_api", "label": "Self-Reported / API"},
]
METRIC_LABELS = {
    "wer_pct": "WER",
    "exact_tool_pct": "Exact Tools",
    "guarded_rate_pct": "Guarded Rate",
    "latency_p95_ms": "Latency P95",
    "wire_kbps": "Wire Rate",
    "delivery_pct": "Delivery",
    "clip_count": "Clips",
    "trace_checks": "Trace Checks",
}
_REGIME_DESCRIPTIONS = {
    "all": "Macro average across every regime a submission reports; missing cells are shown as a dash.",
    "burst_240ms": "240 ms outage bursts, the regime where fixed 60 ms buffers fall behind.",
    "uplink_32kbps": "A 32 kbit/s uplink cap: adaptive framing and neural payloads separate here.",
    "shared_pfifo": "A shared 1500 kbit/s packet FIFO where 40/60 ms Opus queues behind cross traffic.",
    "handover_1200ms": "Two scheduled 1.2 s link blackouts with a path-delay step.",
    "full_duplex": "Speech-to-speech interruption trials scored with the lexical evidence guard.",
    "closed_loop_steering": "Closed-loop bottleneck-aware transport/codec steering over dynamic trajectories.",
    "two_hop_moqt": "Two-hop MOQT peering splitting a path across edge and core relays.",
    "multiturn_noisy": "Multi-turn dialogue drift and noisy multilingual recognition.",
}


def _summary(regimes: dict) -> dict:
    """Aggregate available metrics across regimes for the All Regimes Summary view."""
    buckets: dict[str, list[float]] = {key: [] for key in
                                       ("wer_pct", "exact_tool_pct", "guarded_rate_pct", "latency_p95_ms",
                                        "wire_kbps", "delivery_pct")}
    task, clips, regime_count = [], 0, 0
    for metrics in regimes.values():
        if not isinstance(metrics, dict):
            continue
        regime_count += 1
        clips += int(metrics.get("clip_count", 0) or 0)
        for key in buckets:
            if isinstance(metrics.get(key), (int, float)):
                buckets[key].append(float(metrics[key]))
        if isinstance(metrics.get("exact_tool_pct"), (int, float)):
            task.append(float(metrics["exact_tool_pct"]))
        elif isinstance(metrics.get("guarded_rate_pct"), (int, float)):
            task.append(float(metrics["guarded_rate_pct"]))
    summary: dict = {"regime_count": regime_count, "clip_count": clips or 1}
    for key, values in buckets.items():
        if values:
            summary[key] = round(sum(values) / len(values), 4)
    if task:
        summary["task_accuracy_pct"] = round(sum(task) / len(task), 4)
    return summary


def _load_submissions(submissions_dir: Path) -> list[dict]:
    if not submissions_dir.is_dir():
        raise SubmissionError(f"leaderboard: submissions directory {submissions_dir} does not exist")
    entries = []
    failures = []
    candidates = [path for path in sorted(submissions_dir.iterdir()) if path.is_dir()]
    for directory in candidates:
        if not (directory / "submission.yaml").is_file() and not (directory / "result_bundle.json").is_file():
            continue
        result = verify_submission(directory, strict=True)
        if not result.ok:
            failures.append(result.format())
            continue
        submission = result.submission or {}
        bundle = result.bundle or {}
        entry = {
            "id": submission["id"],
            "name": submission["name"],
            "organization": submission["organization"],
            "track": submission["track"],
            "access": submission["access"],
            "license": submission["license"],
            "code_url": submission["code_url"],
            "description": submission["description"],
            "hardware": submission["hardware"],
            "created_at": submission["created_at"],
            "suite": bundle["suite"],
            "verified_badge": bundle["verified_badge"],
            "benchmark_version": bundle["benchmark_version"],
            "bundle_sha256": bundle["bundle_sha256"],
            "stack_config": bundle.get("stack_config") or submission.get("stack_config"),
            "regimes": bundle["regimes"],
            "provenance": {
                "generator": (bundle.get("provenance") or {}).get("generator", ""),
                "source_tables": [
                    {"path": item.get("path", ""), "sha256": item.get("sha256", "")}
                    for item in ((bundle.get("provenance") or {}).get("source_tables") or [])
                ],
            },
        }
        entry["summary"] = _summary(entry["regimes"])
        entries.append(entry)
    if failures:
        raise SubmissionError("leaderboard: strict verification failed:\n" + "\n".join(failures))
    if not entries:
        raise SubmissionError(f"leaderboard: no verified submissions found under {submissions_dir}")
    entries.sort(key=lambda item: (0 if item["verified_badge"] == "verified_open" else 1, item["id"]))
    return entries


def build_payload(submissions_dir: Path) -> dict:
    entries = _load_submissions(submissions_dir)
    return {
        "schema_version": "1.0",
        "title": "VANT-Bench Leaderboard",
        "subtitle": "Task-scored voice-AI transports: WebRTC, WebSocket, and Media over QUIC",
        "benchmark_version": __version__,
        "generated_by": "vant-bench leaderboard build",
        "dataset_repo": DATASET_REPO,
        "dataset_sha256": DATASET_SHA256,
        "links": {"github": GITHUB_URL, "dataset": DATASET_URL, "space": LEADERBOARD_URL},
        "regimes": REGIME_LABELS,
        "regime_descriptions": _REGIME_DESCRIPTIONS,
        "tracks": TRACKS,
        "badges": BADGES,
        "metric_labels": METRIC_LABELS,
        "submissions": entries,
    }


def _space_readme() -> str:
    return """---
title: VANT-Bench Leaderboard
emoji: 🎙️
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
---

# VANT-Bench Leaderboard

Live, always-online leaderboard for verified community submissions to
[`vant-bench`](https://github.com/ekremcet/vant-bench), a task-scored
benchmark of voice-AI transports (WebRTC, WebSocket, and Media over QUIC).

The page is generated by `vant-bench leaderboard build` after every
submission passes `vant-bench submit verify --strict`, and published on the
`VANT-Bench/vant-bench-leaderboard` Hugging Face Space. Every row carries
full verification metadata and SHA-256 provenance in its `result_bundle.json`.

- GitHub repository: https://github.com/ekremcet/vant-bench
- Trace dataset: https://huggingface.co/datasets/VANT-Bench/vant-bench
- Live Space: https://huggingface.co/spaces/VANT-Bench/vant-bench-leaderboard

Submit your own stack:

```sh
vant-bench submit init my-submission --track transport
vant-bench submit run my-submission --suite core
vant-bench submit verify my-submission --strict
```
"""


def _docs_leaderboard(payload: dict) -> str:
    lines = [
        "# Community leaderboard",
        "",
        f"Live public leaderboard (Hugging Face Space): <{LEADERBOARD_URL}>",
        "",
        "Leaderboard bundles are generated locally by `vant-bench leaderboard build`, which verifies each",
        "submission directory with `vant-bench submit verify --strict` before emitting `leaderboard.json`,",
        "`index.html`, and `README.md` for the `VANT-Bench/vant-bench-leaderboard` Hugging Face Space.",
        "",
        "## Seeded verified baselines",
        "",
        "| Rank | Submission | Track | Badge | Task accuracy | WER | Latency P95 | Wire rate | Delivery |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|",
    ]
    def fmt(value, suffix=""):
        return "—" if value is None else f"{float(value):.1f}{suffix}"

    ordered = sorted(payload["submissions"],
                     key=lambda s: -(s["summary"].get("task_accuracy_pct") if s["summary"].get("task_accuracy_pct") is not None else -1))
    for rank, item in enumerate(ordered, 1):
        summary = item["summary"]
        task = summary.get("task_accuracy_pct")
        lines.append(
            f"| {rank} | [{item['name']}]({item['code_url']}) | {item['track']} | {item['verified_badge']} | "
            f"{fmt(task, '%')} | {fmt(summary.get('wer_pct'), '%')} | {fmt(summary.get('latency_p95_ms'), ' ms')} | "
            f"{fmt(summary.get('wire_kbps'), ' kbit/s')} | {fmt(summary.get('delivery_pct'), '%')} |")
    lines += [
        "",
        "The live page adds an interactive regime selector (`All Regimes Summary`, `Burst 240 ms`, `32 kbit/s Uplink`,",
        "`Shared Packet FIFO`, `1.2 s Handover`, `Full-Duplex`, `Closed-Loop Steering`, `Two-Hop MOQT`,",
        "`Multi-Turn & Noisy Multilingual`), track and badge filters, sortable columns, and an interactive SVG Pareto",
        "scatter plot (wire rate or P95 latency versus task accuracy).",
        "",
        "## Add your submission",
        "",
        "1. Scaffold a submission with `vant-bench submit init <dir> --track <agent|codec|steering|transport>`.",
        "2. Implement the starter adapter or transport bridge and run `vant-bench submit run <dir> --suite core`.",
        "3. Verify strictly with `vant-bench submit verify <dir> --strict` and submit your verified",
        "   `result_bundle.json` to the `VANT-Bench/vant-bench-leaderboard` Hugging Face Space.",
        "",
        "See [Submitting a community entry](submitting.md) for schemas, suite coverage, and verification checks, and",
        "[Drop-in netem testbed](testbed.md) for the 3-container Docker Compose transport testbed.",
        "",
        "## Regeneration",
        "",
        "```sh",
        "vant-bench leaderboard build --submissions-dir /path/to/submissions --out-dir out/leaderboard",
        "```",
        "",
        f"Links: [GitHub repository]({GITHUB_URL}) · [Hugging Face dataset]({DATASET_URL}) · [Live Space]({LEADERBOARD_URL})",
        "",
    ]
    return "\n".join(lines)


_HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VANT-Bench Leaderboard</title>
<meta name="description" content="Verified community leaderboard for task-scored voice-AI transports: WebRTC, WebSocket, and Media over QUIC.">
<style>
  :root {
    --paper: #f6f2ea;
    --panel: #fffdf8;
    --panel-2: #fbf8f1;
    --ink: #211f1a;
    --muted: #6d665a;
    --faint: #8f8778;
    --line: #ddd5c6;
    --line-strong: #c9bfae;
    --soft: #efe8da;
    --accent: #8f4a30;
    --accent-soft: #f3e3da;
    --olive: #5d6b4d;
    --olive-soft: #e9eddf;
    --shadow: 0 1px 0 rgba(33,31,26,.04);
    --mono: "SFMono-Regular", ui-monospace, Menlo, Consolas, "Liberation Mono", monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, "Helvetica Neue", Arial, sans-serif;
    --serif: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, "Times New Roman", serif;
  }
  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: var(--sans);
    font-size: 15px;
    line-height: 1.55;
    -webkit-font-smoothing: antialiased;
  }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; text-underline-offset: 2px; }
  .wrap { max-width: 1180px; margin: 0 auto; padding: 0 24px; }
  header.masthead {
    border-bottom: 1px solid var(--line);
    background: linear-gradient(180deg, rgba(255,253,248,.75), rgba(246,242,234,0));
  }
  .masthead-inner { display: flex; flex-wrap: wrap; gap: 28px; align-items: flex-end; justify-content: space-between; padding: 38px 0 30px; }
  .kicker {
    font-family: var(--mono);
    font-size: 11px;
    letter-spacing: .14em;
    text-transform: uppercase;
    color: var(--accent);
    margin: 0 0 10px;
  }
  h1 {
    font-family: var(--serif);
    font-weight: 600;
    font-size: clamp(34px, 5vw, 54px);
    line-height: 1.04;
    letter-spacing: -.015em;
    margin: 0 0 14px;
    max-width: 760px;
  }
  .deck { color: var(--muted); max-width: 720px; margin: 0; font-size: 16px; }
  .mast-links { display: flex; flex-wrap: wrap; gap: 8px; justify-content: flex-end; }
  .link-pill {
    border: 1px solid var(--line-strong);
    border-radius: 999px;
    padding: 7px 13px;
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--ink);
    background: var(--panel);
    white-space: nowrap;
  }
  .link-pill:hover { border-color: var(--accent); text-decoration: none; }
  .stat-strip { display: flex; flex-wrap: wrap; gap: 28px; padding: 18px 0 22px; }
  .stat { min-width: 120px; }
  .stat .num { font-family: var(--mono); font-variant-numeric: tabular-nums; font-size: 24px; letter-spacing: -.02em; }
  .stat .lbl { font-size: 11px; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); margin-top: 2px; }
  main { padding: 26px 0 60px; }
  .controls {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 18px 20px;
    box-shadow: var(--shadow);
    margin-bottom: 22px;
  }
  .control-row { display: flex; flex-wrap: wrap; gap: 12px 22px; align-items: flex-start; }
  .control-row + .control-row { margin-top: 14px; padding-top: 14px; border-top: 1px solid var(--soft); }
  .control-group { min-width: 0; }
  .control-label {
    font-family: var(--mono); font-size: 10.5px; letter-spacing: .1em; text-transform: uppercase;
    color: var(--muted); margin-bottom: 7px; display: block;
  }
  .tabs { display: flex; flex-wrap: wrap; gap: 6px; }
  .tab {
    appearance: none; border: 1px solid var(--line); background: var(--panel-2); color: var(--ink);
    border-radius: 999px; padding: 6px 11px; font-family: var(--sans); font-size: 12.5px; cursor: pointer;
    line-height: 1.25; transition: background .12s ease, border-color .12s ease, color .12s ease;
  }
  .tab:hover { border-color: var(--line-strong); background: var(--soft); }
  .tab[aria-pressed="true"] { background: var(--ink); border-color: var(--ink); color: #fffdf8; }
  .regime-tabs .tab[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: #fffdf8; }
  .regime-head { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 10px; margin: 22px 2px 10px; }
  .regime-head h2 { font-family: var(--serif); font-weight: 600; font-size: 26px; margin: 0; letter-spacing: -.01em; }
  .regime-head .desc { color: var(--muted); font-size: 13px; max-width: 620px; }
  .grid-main { display: grid; grid-template-columns: minmax(0, 1fr); gap: 20px; align-items: start; }
  .panel {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 10px;
    box-shadow: var(--shadow);
    overflow: hidden;
  }
  .panel-head { padding: 15px 18px 12px; border-bottom: 1px solid var(--soft); display: flex; align-items: baseline; justify-content: space-between; gap: 10px; flex-wrap: wrap; }
  .panel-head h3 { font-family: var(--serif); font-weight: 600; font-size: 20px; margin: 0; }
  .panel-head .small { font-family: var(--mono); font-size: 10.5px; color: var(--muted); letter-spacing: .06em; text-transform: uppercase; }
  .table-scroll { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 10px 12px; border-bottom: 1px solid var(--soft); vertical-align: middle; }
  thead th {
    position: sticky; top: 0; background: var(--panel-2); z-index: 1;
    font-family: var(--mono); font-size: 10.5px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
    color: var(--muted); cursor: pointer; user-select: none; white-space: nowrap; text-align: right;
  }
  thead th.text-left, tbody td.text-left { text-align: left; }
  thead th:hover { color: var(--ink); }
  thead th .arrow { font-size: 9px; margin-left: 4px; opacity: .5; }
  thead th.sort-active .arrow { opacity: 1; color: var(--accent); }
  tbody tr:hover { background: #fcf8ef; }
  tbody tr.is-highlighted { background: var(--accent-soft); }
  tbody tr:last-child td { border-bottom: 0; }
  #board th:nth-child(1) { width: 54px; }
  #board th:nth-child(2) { min-width: 235px; }
  #board th:nth-child(3) { width: 98px; }
  #board th:nth-child(4) { width: 148px; }
  #board th:nth-child(5), #board th:nth-child(6), #board th:nth-child(7),
  #board th:nth-child(8), #board th:nth-child(9), #board th:nth-child(10) { width: 92px; }
  td.num, th.num { font-family: var(--mono); font-variant-numeric: tabular-nums; text-align: right; white-space: nowrap; }
  .rank { font-family: var(--mono); color: var(--muted); font-size: 11.5px; }
  .sub-name { font-weight: 600; font-size: 13.5px; display: block; line-height: 1.3; }
  .sub-meta { color: var(--muted); font-size: 11.5px; display: block; margin-top: 2px; }
  .chip {
    display: inline-flex; align-items: center; gap: 5px; font-family: var(--mono); font-size: 10.5px;
    border-radius: 999px; padding: 2px 8px; border: 1px solid var(--line); background: var(--panel-2); white-space: nowrap;
  }
  .chip.track-transport { background: #eef0e7; border-color: #d4dac5; color: #445134; }
  .chip.track-codec { background: #f4eade; border-color: #e2d1bd; color: #784d27; }
  .chip.track-steering { background: #ece8f0; border-color: #d6cfdf; color: #55456a; }
  .chip.track-agent { background: #f3e4df; border-color: #e2c8be; color: #7c3f2c; }
  .chip.badge-verified_open { background: var(--olive-soft); border-color: #cfd8bf; color: #425134; }
  .chip.badge-self_reported_api { background: #f1ece3; border-color: var(--line); color: var(--muted); }
  .dot { width: 6px; height: 6px; border-radius: 50%; background: currentColor; display: inline-block; }
  .muted { color: var(--muted); }
  .dash { color: var(--faint); }
  .chart-panel .panel-body { padding: 12px 14px 16px; }
  .chart-panel .panel-body { max-width: 980px; margin: 0 auto; }
  .chart-legend { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; color: var(--muted); font-size: 11.5px; margin-bottom: 8px; }
  .chart-legend .key { display: inline-flex; align-items: center; gap: 6px; }
  .chart-legend .swatch { width: 9px; height: 9px; border-radius: 50%; background: var(--olive); display: inline-block; }
  .chart-legend .swatch.diamond { border-radius: 1px; transform: rotate(45deg); background: transparent; border: 2px solid var(--accent); }
  .chart-legend .swatch.transport { background: #5d6b4d; }
  .chart-legend .swatch.codec { background: #9a6a3a; }
  .chart-legend .swatch.steering { background: #6b5a7b; }
  .chart-legend .swatch.agent { background: #9a4a30; }
  .chart-controls { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: 10px; }
  .chart-controls .control-label { margin: 0 4px 0 0; }
  svg.pareto { width: 100%; height: auto; display: block; }
  .chart-note { color: var(--muted); font-size: 11.5px; margin-top: 8px; }
  .tooltip {
    position: fixed; z-index: 20; pointer-events: none; background: var(--ink); color: #fffdf8;
    padding: 8px 10px; border-radius: 6px; font-size: 12px; max-width: 270px; line-height: 1.4;
    opacity: 0; transition: opacity .1s ease; box-shadow: 0 4px 16px rgba(33,31,26,.18);
  }
  .tooltip.visible { opacity: 1; }
  .tooltip strong { font-family: var(--mono); font-size: 11px; display: block; margin-bottom: 2px; }
  .submit-panel { margin-top: 22px; }
  .submit-grid { display: grid; grid-template-columns: minmax(0, 1.2fr) minmax(260px, 1fr); gap: 22px; padding: 18px; }
  @media (max-width: 780px) { .submit-grid { grid-template-columns: 1fr; } }
  .submit-panel h3 { font-family: var(--serif); font-size: 22px; margin: 0 0 6px; font-weight: 600; }
  .submit-panel p { color: var(--muted); margin: 0 0 12px; font-size: 13.5px; }
  pre.code {
    margin: 0 0 12px; background: #24211c; color: #f8f3e8; border-radius: 8px; padding: 14px 15px;
    overflow-x: auto; font-family: var(--mono); font-size: 12.5px; line-height: 1.7;
  }
  pre.code .prompt { color: #bcae95; user-select: none; }
  .submit-links { display: flex; flex-wrap: wrap; gap: 8px; }
  .submit-side { border-left: 1px solid var(--soft); padding-left: 20px; }
  @media (max-width: 780px) { .submit-side { border-left: 0; border-top: 1px solid var(--soft); padding-left: 0; padding-top: 16px; } }
  .submit-side ul { margin: 8px 0 0; padding-left: 18px; color: var(--muted); font-size: 13px; }
  .submit-side li { margin-bottom: 6px; }
  .empty-state { padding: 30px 20px; text-align: center; color: var(--muted); font-size: 13.5px; }
  footer { border-top: 1px solid var(--line); padding: 22px 0 34px; color: var(--muted); font-size: 12px; }
  footer .foot-inner { display: flex; flex-wrap: wrap; gap: 10px 22px; justify-content: space-between; }
  .sr-only { position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px; overflow: hidden; clip: rect(0,0,0,0); border: 0; }
</style>
</head>
<body>
<header class="masthead">
  <div class="wrap">
    <div class="masthead-inner">
      <div>
        <p class="kicker">VANT-Bench · community leaderboard</p>
        <h1>Voice-AI transport, measured end-to-end.</h1>
        <p class="deck">Verified community submissions across transports, codecs, steering policies, and agents. Every row is recomputed from raw predictions, validated traces, or committed result-table provenance before it appears here.</p>
      </div>
      <div class="mast-links" aria-label="External links">
        <a class="link-pill" href="https://github.com/ekremcet/vant-bench" target="_blank" rel="noopener">GitHub ↗</a>
        <a class="link-pill" href="https://huggingface.co/datasets/VANT-Bench/vant-bench" target="_blank" rel="noopener">HF Dataset ↗</a>
        <a class="link-pill" href="https://huggingface.co/spaces/VANT-Bench/vant-bench-leaderboard" target="_blank" rel="noopener">HF Space ↗</a>
      </div>
    </div>
    <div class="stat-strip" id="stat-strip" aria-label="Leaderboard summary"></div>
  </div>
</header>

<main class="wrap">
  <section class="controls" aria-label="Leaderboard filters">
    <div class="control-row">
      <div class="control-group" style="flex:1 1 100%">
        <span class="control-label" id="regime-label">Regime</span>
        <div class="tabs regime-tabs" id="regime-tabs" role="group" aria-labelledby="regime-label"></div>
      </div>
    </div>
    <div class="control-row">
      <div class="control-group">
        <span class="control-label" id="track-label">Track</span>
        <div class="tabs" id="track-tabs" role="group" aria-labelledby="track-label"></div>
      </div>
      <div class="control-group">
        <span class="control-label" id="badge-label">Badge</span>
        <div class="tabs" id="badge-tabs" role="group" aria-labelledby="badge-label"></div>
      </div>
    </div>
  </section>

  <div class="regime-head">
    <h2 id="regime-title">All Regimes Summary</h2>
    <div class="desc" id="regime-desc"></div>
  </div>

  <div class="grid-main">
    <section class="panel" aria-label="Leaderboard table">
      <div class="panel-head">
        <h3>Leaderboard</h3>
        <span class="small" id="table-count"></span>
      </div>
      <div class="table-scroll">
        <table id="board">
          <thead><tr id="board-head"></tr></thead>
          <tbody id="board-body"></tbody>
        </table>
      </div>
      <div class="empty-state" id="table-empty" hidden></div>
    </section>

    <section class="panel chart-panel" aria-label="Pareto scatter plot">
      <div class="panel-head">
        <h3>Pareto view</h3>
        <span class="small">Task accuracy vs. cost</span>
      </div>
      <div class="panel-body">
        <div class="chart-legend" aria-label="Pareto legend">
          <span class="key"><span class="swatch transport"></span>Transport</span>
          <span class="key"><span class="swatch codec"></span>Codec</span>
          <span class="key"><span class="swatch steering"></span>Steering</span>
          <span class="key"><span class="swatch agent"></span>Agent</span>
          <span class="key"><span class="swatch"></span>Verified Open</span>
          <span class="key"><span class="swatch diamond"></span>Self-Reported / API</span>
        </div>
        <div class="chart-controls">
          <span class="control-label" id="axis-label">X axis</span>
          <div class="tabs" id="axis-tabs" role="group" aria-labelledby="axis-label"></div>
        </div>
        <svg class="pareto" id="pareto" viewBox="0 0 720 420" role="img" aria-label="Pareto scatter plot of task accuracy against transport cost"></svg>
        <div class="chart-note" id="chart-note">Higher task accuracy is better; lower wire rate or P95 latency is better.</div>
      </div>
    </section>
  </div>

  <section class="panel submit-panel" id="submit">
    <div class="submit-grid">
      <div>
        <h3>Submit Your Stack</h3>
        <p>Scaffold a submission, run the canonical suite, and verify strictly. Then publish your verified <code>result_bundle.json</code> to the <code>VANT-Bench/vant-bench-leaderboard</code> Hugging Face Space.</p>
        <pre class="code"><span class="prompt">$ </span>vant-bench submit init my-submission --track transport
<span class="prompt">$ </span>vant-bench submit run my-submission --suite core
<span class="prompt">$ </span>vant-bench submit verify my-submission --strict</pre>
        <div class="submit-links">
          <a class="link-pill" href="https://github.com/ekremcet/vant-bench" target="_blank" rel="noopener">GitHub repository ↗</a>
          <a class="link-pill" href="https://huggingface.co/datasets/VANT-Bench/vant-bench" target="_blank" rel="noopener">HF dataset ↗</a>
          <a class="link-pill" href="https://huggingface.co/spaces/VANT-Bench/vant-bench-leaderboard" target="_blank" rel="noopener">Live Space ↗</a>
        </div>
      </div>
      <div class="submit-side">
        <p style="margin-top:0"><strong>Four community tracks</strong></p>
        <ul>
          <li><code>transport</code>: external stacks through the JSON-lines / UDP frame bridge or the 3-container Docker <code>tc</code>/<code>netem</code> testbed.</li>
          <li><code>codec</code>: frame packetization and decode/concealment replay under canonical impairments.</li>
          <li><code>steering</code>: any <code>SteeringPolicy</code> on the closed-loop simulator over multi-regime traces.</li>
          <li><code>agent</code>: <code>ToolCallAdapter</code>, HTTP endpoint, or <code>FullDuplexAdapter</code> on canonical transcripts.</li>
        </ul>
      </div>
    </div>
  </section>
</main>

<footer>
  <div class="wrap foot-inner">
    <span>VANT-Bench Leaderboard · benchmark v__VERSION__ · seeded from verified result-table provenance</span>
    <span>Static Space · no cookies, no trackers · <a href="https://github.com/ekremcet/vant-bench" target="_blank" rel="noopener">source</a></span>
  </div>
</footer>

<div class="tooltip" id="tooltip" role="status" aria-live="polite"></div>

<script id="leaderboard-data" type="application/json">__DATA__</script>
<script>
(function () {
  "use strict";
  var embedded = JSON.parse(document.getElementById("leaderboard-data").textContent);
  var DATA = embedded;
  var state = { regime: "all", track: "all", badge: "all", axis: "wire_kbps", sortKey: "task", sortDir: "desc" };
  var TRACK_COLOR = { transport: "#5d6b4d", codec: "#9a6a3a", steering: "#6b5a7b", agent: "#9a4a30" };
  var TRACK_LABEL = { transport: "Transport", codec: "Codec", steering: "Steering", agent: "Agent" };
  var BADGE_LABEL = { verified_open: "Verified Open", self_reported_api: "Self-Reported / API" };

  function el(tag, attrs, text) {
    var node = document.createElement(tag);
    if (attrs) Object.keys(attrs).forEach(function (k) { node.setAttribute(k, attrs[k]); });
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }
  function esc(value) {
    return String(value === undefined || value === null ? "" : value)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }
  function fmtNum(value, suffix, digits) {
    if (value === undefined || value === null || typeof value !== "number" || !isFinite(value)) return "—";
    return value.toFixed(digits === undefined ? 1 : digits) + (suffix || "");
  }
  function metricFor(sub, key) {
    if (state.regime === "all") return sub.summary ? sub.summary[key] : undefined;
    var regimes = sub.regimes || {};
    var row = regimes[state.regime];
    return row ? row[key] : undefined;
  }
  function taskFor(sub) {
    if (state.regime === "all") return sub.summary ? sub.summary.task_accuracy_pct : undefined;
    var row = (sub.regimes || {})[state.regime];
    if (!row) return undefined;
    if (typeof row.exact_tool_pct === "number") return row.exact_tool_pct;
    if (typeof row.guarded_rate_pct === "number") return row.guarded_rate_pct;
    return undefined;
  }
  function clipsFor(sub) {
    if (state.regime === "all") return sub.summary ? sub.summary.clip_count : undefined;
    var row = (sub.regimes || {})[state.regime];
    return row ? row.clip_count : undefined;
  }
  function passesFilters(sub) {
    if (state.track !== "all" && sub.track !== state.track) return false;
    if (state.badge !== "all" && sub.verified_badge !== state.badge) return false;
    if (state.regime !== "all") {
      var row = (sub.regimes || {})[state.regime];
      if (!row) return false;
    }
    return true;
  }
  function activeSubmissions() {
    return (DATA.submissions || []).filter(passesFilters);
  }
  function regimeLabel() {
    var found = (DATA.regimes || []).filter(function (r) { return r.id === state.regime; })[0];
    return found ? found.label : state.regime;
  }
  function regimeDescription() {
    var desc = (DATA.regime_descriptions || {})[state.regime];
    return desc || "";
  }

  function setupTabs() {
    var regimeWrap = document.getElementById("regime-tabs");
    regimeWrap.innerHTML = "";
    (DATA.regimes || []).forEach(function (regime) {
      var button = el("button", { type: "button", "class": "tab", "aria-pressed": String(regime.id === state.regime) }, regime.label);
      button.addEventListener("click", function () { state.regime = regime.id; setupTabs(); render(); });
      regimeWrap.appendChild(button);
    });
    var trackWrap = document.getElementById("track-tabs");
    trackWrap.innerHTML = "";
    [{ id: "all", label: "All" }].concat((DATA.tracks || []).map(function (t) { return { id: t, label: TRACK_LABEL[t] || t }; }))
      .forEach(function (item) {
        var button = el("button", { type: "button", "class": "tab", "aria-pressed": String(item.id === state.track) }, item.label);
        button.addEventListener("click", function () { state.track = item.id; setupTabs(); render(); });
        trackWrap.appendChild(button);
      });
    var badgeWrap = document.getElementById("badge-tabs");
    badgeWrap.innerHTML = "";
    (DATA.badges || []).forEach(function (item) {
      var button = el("button", { type: "button", "class": "tab", "aria-pressed": String(item.id === state.badge) }, item.label);
      button.addEventListener("click", function () { state.badge = item.id; setupTabs(); render(); });
      badgeWrap.appendChild(button);
    });
    var axisWrap = document.getElementById("axis-tabs");
    axisWrap.innerHTML = "";
    [{ id: "wire_kbps", label: "Wire Rate" }, { id: "latency_p95_ms", label: "Latency P95" }].forEach(function (item) {
      var button = el("button", { type: "button", "class": "tab", "aria-pressed": String(item.id === state.axis) }, item.label);
      button.addEventListener("click", function () { state.axis = item.id; setupTabs(); render(); });
      axisWrap.appendChild(button);
    });
  }

  function sortValue(sub, key) {
    if (key === "task") return taskFor(sub);
    if (key === "wer_pct") return metricFor(sub, "wer_pct");
    if (key === "latency_p95_ms") return metricFor(sub, "latency_p95_ms");
    if (key === "wire_kbps") return metricFor(sub, "wire_kbps");
    if (key === "delivery_pct") return metricFor(sub, "delivery_pct");
    if (key === "clip_count") return clipsFor(sub);
    if (key === "name") return sub.name.toLowerCase();
    if (key === "track") return sub.track;
    if (key === "badge") return sub.verified_badge;
    return undefined;
  }
  function betterDirection(key) {
    return (key === "wer_pct" || key === "latency_p95_ms" || key === "wire_kbps") ? "asc" : "desc";
  }

  function renderStats() {
    var subs = DATA.submissions || [];
    var stats = [
      { num: String(subs.length), lbl: "Verified submissions" },
      { num: String(subs.filter(function (s) { return s.verified_badge === "verified_open"; }).length), lbl: "Verified open" },
      { num: String((DATA.regimes || []).length - 1), lbl: "Regimes" },
      { num: String((DATA.tracks || []).length), lbl: "Tracks" },
      { num: "v" + (DATA.benchmark_version || ""), lbl: "Benchmark" }
    ];
    var wrap = document.getElementById("stat-strip");
    wrap.innerHTML = "";
    stats.forEach(function (item) {
      var box = el("div", { "class": "stat" });
      box.appendChild(el("div", { "class": "num" }, item.num));
      box.appendChild(el("div", { "class": "lbl" }, item.lbl));
      wrap.appendChild(box);
    });
  }

  function renderTable() {
    var rows = activeSubmissions();
    var key = state.sortKey, dir = state.sortDir === "asc" ? 1 : -1;
    rows.sort(function (a, b) {
      var av = sortValue(a, key), bv = sortValue(b, key);
      if (typeof av === "string" || typeof bv === "string") {
        return String(av || "").localeCompare(String(bv || "")) * dir;
      }
      var aMissing = av === undefined || av === null || !isFinite(av);
      var bMissing = bv === undefined || bv === null || !isFinite(bv);
      if (aMissing && bMissing) return a.id.localeCompare(b.id);
      if (aMissing) return 1;
      if (bMissing) return -1;
      return (av - bv) * dir || a.id.localeCompare(b.id);
    });
    var columns = [
      { key: "rank", label: "Rank", num: true },
      { key: "name", label: "Submission", num: false },
      { key: "track", label: "Track", num: false },
      { key: "badge", label: "Badge", num: false },
      { key: "task", label: "Task accuracy", num: true },
      { key: "wer_pct", label: "WER", num: true },
      { key: "latency_p95_ms", label: "P95 latency", num: true },
      { key: "wire_kbps", label: "Wire rate", num: true },
      { key: "delivery_pct", label: "Delivery", num: true },
      { key: "clip_count", label: "Clips", num: true }
    ];
    var head = document.getElementById("board-head");
    head.innerHTML = "";
    columns.forEach(function (col) {
      var th = el("th", { "class": (col.num ? "num " : "text-left ") + (state.sortKey === col.key ? "sort-active" : "") });
      th.appendChild(document.createTextNode(col.label));
      if (col.key !== "rank") {
        var arrow = el("span", { "class": "arrow" }, state.sortKey === col.key ? (state.sortDir === "asc" ? "▲" : "▼") : "↕");
        th.appendChild(arrow);
        th.addEventListener("click", function () {
          if (state.sortKey === col.key) state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
          else { state.sortKey = col.key; state.sortDir = betterDirection(col.key); }
          render();
        });
      }
      head.appendChild(th);
    });
    var body = document.getElementById("board-body");
    body.innerHTML = "";
    rows.forEach(function (sub, index) {
      var tr = el("tr", { "data-id": sub.id });
      var rankTd = el("td", { "class": "num" });
      rankTd.appendChild(el("span", { "class": "rank" }, "#" + (index + 1)));
      tr.appendChild(rankTd);
      var nameTd = el("td", { "class": "text-left" });
      var link = el("a", { "class": "sub-name", href: sub.code_url, target: "_blank", rel: "noopener" }, sub.name);
      nameTd.appendChild(link);
      var metaText = (sub.organization || "") + " · " + sub.id;
      if (sub.stack_config && sub.stack_config.media && sub.stack_config.transport) {
        var mc = sub.stack_config.media, tc = sub.stack_config.transport, pc = sub.stack_config.playout_sync || {};
        metaText += " · " + (mc.codec || "") + (mc.frame_ms ? " " + mc.frame_ms + "ms" : "") +
          (tc.congestion_control ? " · " + tc.congestion_control : "") +
          (pc.jitter_buffer_policy ? " · " + pc.jitter_buffer_policy : "");
      }
      nameTd.appendChild(el("span", { "class": "sub-meta" }, metaText));
      tr.appendChild(nameTd);
      var trackTd = el("td", { "class": "text-left" });
      trackTd.appendChild(el("span", { "class": "chip track-" + sub.track }, TRACK_LABEL[sub.track] || sub.track));
      tr.appendChild(trackTd);
      var badgeTd = el("td", { "class": "text-left" });
      var badge = el("span", { "class": "chip badge-" + sub.verified_badge });
      badge.appendChild(el("span", { "class": "dot" }));
      badge.appendChild(document.createTextNode(BADGE_LABEL[sub.verified_badge] || sub.verified_badge));
      badgeTd.appendChild(badge);
      tr.appendChild(badgeTd);
      var taskVal = taskFor(sub);
      tr.appendChild(el("td", { "class": "num" }, fmtNum(taskVal, "%", 1)));
      tr.appendChild(el("td", { "class": "num" }, fmtNum(metricFor(sub, "wer_pct"), "%", 1)));
      tr.appendChild(el("td", { "class": "num" }, fmtNum(metricFor(sub, "latency_p95_ms"), " ms", 1)));
      tr.appendChild(el("td", { "class": "num" }, fmtNum(metricFor(sub, "wire_kbps"), " kbit/s", 1)));
      tr.appendChild(el("td", { "class": "num" }, fmtNum(metricFor(sub, "delivery_pct"), "%", 1)));
      tr.appendChild(el("td", { "class": "num" }, fmtNum(clipsFor(sub), "", 0)));
      tr.addEventListener("mouseenter", function () { highlight(sub.id, true); });
      tr.addEventListener("mouseleave", function () { highlight(sub.id, false); });
      body.appendChild(tr);
    });
    document.getElementById("table-count").textContent = rows.length + " of " + (DATA.submissions || []).length + " submissions";
    var empty = document.getElementById("table-empty");
    if (!rows.length) {
      empty.hidden = false;
      empty.textContent = "No submissions match these filters for " + regimeLabel() + ".";
    } else { empty.hidden = true; }
  }

  function highlight(id, on) {
    document.querySelectorAll('#board-body tr').forEach(function (row) {
      if (row.getAttribute("data-id") === id) row.classList.toggle("is-highlighted", on);
    });
    document.querySelectorAll('#pareto [data-id]').forEach(function (node) {
      if (node.getAttribute("data-id") === id) node.setAttribute("opacity", on ? "1" : "0.92");
    });
  }

  function renderPareto() {
    var svg = document.getElementById("pareto");
    var W = 720, H = 420, m = { l: 62, r: 24, t: 22, b: 58 };
    var rows = activeSubmissions().map(function (sub) {
      var task = taskFor(sub);
      var x = metricFor(sub, state.axis);
      return { sub: sub, x: x, y: task };
    }).filter(function (point) { return typeof point.x === "number" && isFinite(point.x) && typeof point.y === "number" && isFinite(point.y); });
    svg.innerHTML = "";
    var ns = "http://www.w3.org/2000/svg";
    function add(tag, attrs, text) {
      var node = document.createElementNS(ns, tag);
      Object.keys(attrs || {}).forEach(function (k) { node.setAttribute(k, attrs[k]); });
      if (text !== undefined) node.textContent = text;
      svg.appendChild(node);
      return node;
    }
    var plotW = W - m.l - m.r, plotH = H - m.t - m.b;
    add("rect", { x: m.l, y: m.t, width: plotW, height: plotH, fill: "#fbf8f1", stroke: "#ddd5c6", rx: 4 });
    if (!rows.length) {
      add("text", { x: m.l + plotW / 2, y: m.t + plotH / 2, "text-anchor": "middle", fill: "#6d665a", "font-size": 13 }, "No submissions with both cost and task accuracy in this view.");
      document.getElementById("chart-note").textContent = "Higher task accuracy is better; lower cost is better.";
      return;
    }
    var xMin = Math.min.apply(null, rows.map(function (p) { return p.x; }));
    var xMax = Math.max.apply(null, rows.map(function (p) { return p.x; }));
    var yMin = Math.min.apply(null, rows.map(function (p) { return p.y; }));
    var yMax = Math.max.apply(null, rows.map(function (p) { return p.y; }));
    var xPad = (xMax - xMin) * 0.12 || Math.max(1, xMax * 0.15);
    var yPad = (yMax - yMin) * 0.15 || 5;
    xMin = state.axis === "wire_kbps" ? Math.max(0, xMin - xPad) : Math.max(0, xMin - xPad);
    xMax = xMax + xPad;
    yMin = Math.max(0, yMin - yPad);
    yMax = Math.min(100, yMax + yPad);
    if (yMax - yMin < 8) { yMin = Math.max(0, yMin - 4); yMax = Math.min(100, yMax + 4); }
    function sx(v) { return m.l + (v - xMin) / (xMax - xMin || 1) * plotW; }
    function sy(v) { return m.t + plotH - (v - yMin) / (yMax - yMin || 1) * plotH; }
    var ticks = 5;
    for (var i = 0; i <= ticks; i++) {
      var yv = yMin + (yMax - yMin) * i / ticks;
      var y = sy(yv);
      add("line", { x1: m.l, x2: m.l + plotW, y1: y, y2: y, stroke: "#e9e2d5", "stroke-width": 1 });
      add("text", { x: m.l - 9, y: y + 4, "text-anchor": "end", fill: "#6d665a", "font-family": "var(--mono)", "font-size": 10.5 }, yv.toFixed(0) + "%");
    }
    for (var j = 0; j <= ticks; j++) {
      var xv = xMin + (xMax - xMin) * j / ticks;
      var x = sx(xv);
      add("line", { x1: x, x2: x, y1: m.t, y2: m.t + plotH, stroke: "#eee7db", "stroke-width": 1 });
      add("text", { x: x, y: m.t + plotH + 20, "text-anchor": "middle", fill: "#6d665a", "font-family": "var(--mono)", "font-size": 10.5 }, xv.toFixed(1));
    }
    add("text", { x: m.l + plotW / 2, y: H - 14, "text-anchor": "middle", fill: "#211f1a", "font-size": 12, "font-weight": 600 }, state.axis === "wire_kbps" ? "Wire rate (kbit/s) — lower is better" : "P95 latency (ms) — lower is better");
    add("text", { x: 16, y: m.t + plotH / 2, "text-anchor": "middle", fill: "#211f1a", "font-size": 12, "font-weight": 600, transform: "rotate(-90 16 " + (m.t + plotH / 2) + ")" }, "Task accuracy (%) — higher is better");
    var visible = rows.slice().sort(function (a, b) { return (a.sub.verified_badge === "verified_open" ? 0 : 1) - (b.sub.verified_badge === "verified_open" ? 0 : 1); });
    visible.forEach(function (point) {
      var cx = sx(point.x), cy = sy(point.y);
      var color = TRACK_COLOR[point.sub.track] || "#8f4a30";
      var g = add("g", { "data-id": point.sub.id, style: "cursor:pointer" });
      if (point.sub.verified_badge === "verified_open") {
        var circle = document.createElementNS(ns, "circle");
        circle.setAttribute("cx", cx); circle.setAttribute("cy", cy); circle.setAttribute("r", 7);
        circle.setAttribute("fill", color); circle.setAttribute("stroke", "#fffdf8"); circle.setAttribute("stroke-width", 2);
        g.appendChild(circle);
      } else {
        var diamond = document.createElementNS(ns, "rect");
        diamond.setAttribute("x", cx - 5); diamond.setAttribute("y", cy - 5); diamond.setAttribute("width", 10); diamond.setAttribute("height", 10);
        diamond.setAttribute("transform", "rotate(45 " + cx + " " + cy + ")");
        diamond.setAttribute("fill", "#fffdf8"); diamond.setAttribute("stroke", color); diamond.setAttribute("stroke-width", 2);
        g.appendChild(diamond);
      }
      g.addEventListener("mousemove", function (event) { showTooltip(event, point); });
      g.addEventListener("mouseleave", hideTooltip);
      g.addEventListener("mouseenter", function () { highlight(point.sub.id, true); });
      g.addEventListener("mouseleave", function () { highlight(point.sub.id, false); });
      g.addEventListener("click", function () {
        var row = document.querySelector('#board-body tr[data-id="' + point.sub.id + '"]');
        if (row) { row.scrollIntoView({ behavior: "smooth", block: "center" }); row.classList.add("is-highlighted"); }
      });
      svg.appendChild(g);
      // Label only the extreme/visible points to keep the plot clean.
      var nearTop = (point.y - yMin) / (yMax - yMin || 1) > 0.62;
      if (visible.length <= 8 || nearTop) {
        var nearRight = cx > W - 180;
        var label = add("text", { x: nearRight ? cx - 10 : cx + 10, y: Math.max(cy - 9, 14), "text-anchor": nearRight ? "end" : "start", fill: "#4b463d", "font-size": 10.5, "font-family": "var(--mono)" }, point.sub.id.replace("vant-", ""));
        label.setAttribute("pointer-events", "none");
      }
    });
    document.getElementById("chart-note").textContent = rows.length + " submissions plotted · task accuracy vs. " + (state.axis === "wire_kbps" ? "wire rate" : "P95 latency") + " · " + regimeLabel();
  }

  function showTooltip(event, point) {
    var tip = document.getElementById("tooltip");
    tip.innerHTML = "<strong>" + esc(point.sub.name) + "</strong>" +
      esc((TRACK_LABEL[point.sub.track] || point.sub.track) + " · " + (BADGE_LABEL[point.sub.verified_badge] || point.sub.verified_badge)) + "<br>" +
      "Task accuracy: " + fmtNum(point.y, "%", 1) + "<br>" +
      (state.axis === "wire_kbps" ? "Wire rate: " + fmtNum(point.x, " kbit/s", 1) : "P95 latency: " + fmtNum(point.x, " ms", 1)) + "<br>" +
      "WER: " + fmtNum(metricFor(point.sub, "wer_pct"), "%", 1) + " · Delivery: " + fmtNum(metricFor(point.sub, "delivery_pct"), "%", 1);
    tip.classList.add("visible");
    var x = Math.min(event.clientX + 14, window.innerWidth - 290);
    var y = Math.max(10, event.clientY - 12);
    tip.style.left = x + "px";
    tip.style.top = y + "px";
  }
  function hideTooltip() { document.getElementById("tooltip").classList.remove("visible"); }

  function render() {
    document.getElementById("regime-title").textContent = regimeLabel();
    document.getElementById("regime-desc").textContent = regimeDescription();
    renderStats();
    renderTable();
    renderPareto();
  }

  setupTabs();
  render();
  fetch("leaderboard.json", { cache: "no-store" })
    .then(function (response) { if (!response.ok) throw new Error("no data"); return response.json(); })
    .then(function (fresh) { DATA = fresh; setupTabs(); render(); })
    .catch(function () { /* embedded data already rendered */ });
})();
</script>
</body>
</html>
"""


def build_leaderboard(submissions_dir: str | Path = "submissions", out_dir: str | Path = "leaderboard",
                      docs_out: str | Path = "docs/leaderboard.md") -> dict:
    payload = build_payload(Path(submissions_dir))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data_text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    (out / "leaderboard.json").write_text(data_text, encoding="utf-8")
    embedded = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    page = _HTML_TEMPLATE.replace("__DATA__", embedded).replace("__VERSION__", __version__)
    (out / "index.html").write_text(page, encoding="utf-8")
    (out / "README.md").write_text(_space_readme(), encoding="utf-8")
    docs_target = Path(docs_out)
    docs_target.parent.mkdir(parents=True, exist_ok=True)
    docs_target.write_text(_docs_leaderboard(payload), encoding="utf-8")
    return payload

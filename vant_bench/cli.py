"""The ``vant-bench`` command-line interface.

    vant-bench smoke                       CPU end-to-end synthetic pipeline check (seconds)
    vant-bench download                    fetch trace archive and workloads from Hugging Face
    vant-bench scenario list|show|validate|run   declarative executable benchmark scenarios
    vant-bench validate-trace DIR          validate a .npz frame-trace archive against the schema
    vant-bench list-profiles               list all 23 network impairment profiles and trajectories
    vant-bench list-arms                   list all 37 codec and transport arms
    vant-bench eval-codec ...              offline libopus 1.6.1 DRED/LBRR/PLC codec sweep
    vant-bench score-cascaded ...          score ASR and tool-call adapters (synthetic or traces)
    vant-bench score-fullduplex ...        score full-duplex interruption transcripts with lexical guard
    vant-bench score-multiturn ...         run stateful 4-turn cascaded dialogue evaluation
    vant-bench score-interruption ...      run streaming VAD endpointing & barge-in rollback evaluation
    vant-bench score-perceptual ...        compute STOI/ESTOI/SI-SDR/LSD paired against task accuracy
    vant-bench steer-sim ...               simulate closed-loop SteeringPolicy controllers on 120 s trajectories
    vant-bench audit-ui ...                build/open/score a local blinded HTML human audit reviewer
    vant-bench submit init|run|verify ...  scaffold, run, and strictly verify community submissions
    vant-bench leaderboard build ...       verify submissions and emit static leaderboard files

``python -m vant_bench.cli`` invokes the same command.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import __version__, catalog, guard, text, toolcalls
from .adapters import base, mock
from .data.synthetic_workload import load_synthetic_clips
from .paths import repo_root, require_repo

GREEN, RED, YELLOW, BOLD, RESET = "\033[32m", "\033[31m", "\033[33m", "\033[1m", "\033[0m"

SMOKE_CLIPS = [
    {
        "domain": "ecommerce",
        "text": "Hello, could you track my order? The order ID is A B C 1 2 3.",
        "calls": [{"function": "track_order", "args": {"order_id": "ABC123"}}],
        "critical_word": 12,
    },
    {
        "domain": "travel",
        "text": "I want to fly to Tokyo on July 15th, please look for flights.",
        "calls": [{"function": "search_flights", "args": {"destination": "Tokyo", "date": "July 15"}}],
        "critical_word": 5,
    },
    {
        "domain": "scheduling",
        "text": "Please change my mortgage autopay so that it uses the savings account.",
        "calls": [{"function": "modify_autopay", "args": {"bill_type": "mortgage", "source_account": "savings"}}],
        "critical_word": 3,
    },
]
SMOKE_TURNS = [
    ("How often should I run to stay fit?", "Oh, by the way, can you tell me about some good running shoes?"),
    ("What are some things to do in Paris?", "Actually, do I need a visa for France?"),
    ("How can I save money more effectively?", "Wait, what are some financial goals I should set?"),
]
FRAMES_PER_WORD = 15  # 300 ms of 20 ms frames


def colour(code: str, value: str) -> str:
    use = sys.stdout.isatty() and not os.environ.get("NO_COLOR") or os.environ.get("FORCE_COLOR")
    return f"{code}{value}{RESET}" if use else value


def percent(value: float) -> str:
    return "n/a" if value != value else f"{100 * value:.1f} %"


# ---------------------------------------------------------------------------------------------------------- scoring
def score_cascaded(
    clips: list[dict],
    masks: list[list[bool]],
    asr: base.ASRAdapter,
    tool: base.ToolCallAdapter,
    signals: list | None = None,
) -> dict:
    """Recognition and tool-call scores of a set of clips under one condition."""
    pairs, items, exact, names, lost, frames = [], [], 0, 0, 0, 0
    for index, clip in enumerate(clips):
        signal = signals[index] if signals is not None else masks[index]
        metadata = {"clip": clip.get("name", "")}
        if isinstance(asr, mock.MockASRAdapter):
            metadata["reference"] = clip["text"]
        hypothesis = asr.transcribe(signal, base.SAMPLE_RATE, metadata)
        calls = tool.predict_calls(hypothesis, clip.get("schemas", []), clip["domain"])
        scores = toolcalls.score_calls(clip["calls"], calls)
        pairs.append((clip["text"], hypothesis))
        items.append((clip["text"], hypothesis, text.entities_of_calls(clip["calls"])))
        exact += scores["tool_call_exact"]
        names += scores["tool_name_exact"]
        lost += sum(masks[index])
        frames += len(masks[index])
    hits = [row["hit"] for item in items for row in text.critical_token_hits(*item)]
    return {
        "clips": len(clips),
        "lost_frames": lost / frames if frames else 0.0,
        "wer": text.wer(pairs),
        "critical_tokens": len(hits),
        "critical_hit": sum(hits),
        "critical_recall": sum(hits) / len(hits) if hits else float("nan"),
        "tool_call_exact": exact,
        "tool_name_exact": names,
    }


def burst_mask(frames: int, loss: float, burst_frames: float, rng: random.Random) -> list[bool]:
    """Lost flags of ``frames`` frames from a two-state burst schedule in time."""
    if loss <= 0:
        return [False] * frames
    leave_bad = 1.0 / max(1.0, burst_frames)
    leave_good = loss * leave_bad / (1.0 - loss)
    bad, out = rng.random() < loss, []
    for _ in range(frames):
        out.append(bad)
        if rng.random() < (leave_bad if bad else leave_good):
            bad = not bad
    return out


# ------------------------------------------------------------------------------------------------------------ smoke
def smoke_schema() -> str:
    import numpy as np

    from . import schema, synthetic

    with tempfile.TemporaryDirectory(prefix="vant-bench-smoke-") as tmp:
        root = synthetic.make_archive(Path(tmp) / "traces")
        report = schema.validate_trace_dir(root)
        assert report.ok and not report.warnings, report.format()
        assert (report.runs, report.traces, report.arms_in_largest_run) == (3, 8, 4), report.format()
        trace = schema.FrameTrace.load(root / "runs/uplink_loss/uplink-rtt66-burst_10_240ms-s0/traces/casc.webrtc_opus_plc.npz")
        assert trace.delivered() < 1.0 and set(trace.status) == {"strict60", "adaptive"}
        broken = trace.arrays()
        broken["status_strict60"] = np.full(len(broken["latency_0"]), 9, dtype=np.int8)
        target = root / "runs/uplink_loss/uplink-rtt66-clean-s0/traces/casc.webrtc_opus_plc.npz"
        np.savez_compressed(target, **broken)
        assert not schema.validate_trace_dir(root).ok, "a status value outside 0 to 5 was not rejected"
        return (
            f"synthetic archive: {report.runs} runs, {report.traces} trace files, {report.frames:,} frames: valid; "
            "corrupted copy rejected"
        )


def smoke_cascaded() -> str:
    clips = SMOKE_CLIPS
    asr = mock.MockASRAdapter()
    tool = mock.MockToolCallAdapter(clips)
    clean = score_cascaded(clips, [[False] * FRAMES_PER_WORD * len(c["text"].split()) for c in clips], asr, tool)
    assert clean["wer"] == 0.0 and clean["critical_recall"] == 1.0 and clean["tool_call_exact"] == len(clips), clean
    masks = []
    for clip in clips:
        mask = [False] * FRAMES_PER_WORD * len(clip["text"].split())
        start = clip["critical_word"] * FRAMES_PER_WORD
        mask[start : start + FRAMES_PER_WORD] = [True] * FRAMES_PER_WORD
        masks.append(mask)
    lossy = score_cascaded(clips, masks, asr, tool)
    assert 0.0 < lossy["wer"] < 0.2 and lossy["critical_recall"] < 1.0, lossy
    assert lossy["tool_call_exact"] == 0 and lossy["tool_name_exact"] == len(clips), lossy
    return (
        f"clean: WER {percent(clean['wer'])}, exact tool calls {clean['tool_call_exact']}/{len(clips)}; "
        f"1 lost critical token: WER {percent(lossy['wer'])}, exact {lossy['tool_call_exact']}/{len(clips)}, "
        f"tool names {lossy['tool_name_exact']}/{len(clips)}"
    )


def smoke_guard() -> str:
    agent, judge = mock.MockFullDuplexAdapter(), mock.MockSemanticJudgeAdapter()
    rows = []
    for context, interrupt in SMOKE_TURNS:
        for kind, stream in (
            ("control", None),
            ("interruption", {"text": interrupt, "lost": [False] * 100}),
            ("lost", {"text": interrupt, "lost": [True] * 60 + [False] * 40}),
        ):
            output = agent.run_interruption_trial({"text": context}, stream, onset_s=4.0)
            result = judge.score_response(context, interrupt, output.agent_transcript)
            rows.append({"kind": kind, "control": kind == "control", **result.to_dict()})
    summary = guard.summarize([row for row in rows if row["kind"] != "lost"])
    control, heard = summary["control"], summary["interruption"]
    assert control["addressed_raw"] == 1.0 and control["addressed_guarded"] == 0.0, summary
    assert heard["addressed_guarded"] == 1.0, summary
    assert not any(row["addressed"] for row in rows if row["kind"] == "lost"), rows
    return (
        f"silent controls: raw judge {percent(control['addressed_raw'])}, guarded {percent(control['addressed_guarded'])}; "
        f"delivered interruptions: {percent(heard['addressed_guarded'])}"
    )


def smoke_steering() -> str:
    from . import steering

    segs = steering.SCENARIOS["composite_120s"]
    steered = steering.simulate_policy("steering_casc_multicodec", segs, sessions=4, seed=0)
    gcc = steering.simulate_policy("gcc_adaptive_opus", segs, sessions=4, seed=0)
    assert steered["regime_acc"] > gcc["regime_acc"], (steered, gcc)
    assert steered["unrecovered_loss"] < gcc["unrecovered_loss"], (steered, gcc)
    return (
        f"composite_120s: steering regime_acc {percent(steered['regime_acc'])} vs GCC {percent(gcc['regime_acc'])}; "
        f"unrecovered loss {percent(steered['unrecovered_loss'])} vs {percent(gcc['unrecovered_loss'])}"
    )


def smoke_interruption() -> str:
    from . import interruption

    vad = interruption.EnergyVADAdapter()
    res = interruption.simulate_interruption(vad, silence_ms=300, blackout_ms=360, seed=0)
    assert not res["clean_premature_eot"] and res["degraded_premature_eot"] and not res["silent_false_bargein"], res
    return (
        f"EnergyVAD: clean_premature_eot={res['clean_premature_eot']}, "
        f"blackout_360ms_premature_eot={res['degraded_premature_eot']}, "
        f"silent_false_bargein={res['silent_false_bargein']}"
    )


def cmd_smoke(args: argparse.Namespace) -> int:
    steps = [
        ("trace schema", smoke_schema),
        ("cascaded scoring", smoke_cascaded),
        ("judge guard", smoke_guard),
        ("steering sim", smoke_steering),
        ("interruption vad", smoke_interruption),
    ]
    as_json = getattr(args, "json", False)
    if not as_json:
        print(colour(BOLD, f"vant-bench {__version__} smoke test (CPU only, from scratch, no network)"))
    started, failed, report = time.perf_counter(), 0, []
    for name, step in steps:
        begun = time.perf_counter()
        try:
            detail, mark, ok = step(), colour(GREEN, "PASS"), True
        except (AssertionError, Exception) as problem:  # noqa: BLE001
            detail, mark, ok = f"{type(problem).__name__}: {problem}", colour(RED, "FAIL"), False
            failed += 1
        report.append({"step": name, "ok": ok, "detail": detail})
        if not as_json:
            print(f"  {mark}  {name:<17} {time.perf_counter() - begun:5.2f} s  {detail}")
    total = time.perf_counter() - started
    if as_json:
        print(json.dumps({"version": __version__, "steps": report, "passed": len(steps) - failed, "total": len(steps)}, indent=1))
        return 1 if failed else 0
    verdict = f"{len(steps) - failed} of {len(steps)} steps passed in {total:.1f} s"
    print(colour(RED if failed else GREEN, f"  {verdict}"))
    return 1 if failed else 0


# --------------------------------------------------------------------------------------------------------- download
def cmd_download(args: argparse.Namespace) -> int:
    from . import dataset

    try:
        info = dataset.download_dataset(
            Path(args.out),
            what=args.what,
            extract=not args.no_extract,
            token=args.token,
        )
    except dataset.DownloadError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(info, indent=2))
        return 0
    print(colour(GREEN, f"downloaded {args.what} from {info['repo_id']} -> {info['out_dir']}"))
    for path in info["downloaded"]:
        print(f"  {path}")
    if info["traces_dir"]:
        print(f"  extracted traces: {info['traces_dir']}")
    return 0


# --------------------------------------------------------------------------------------------------- validate-trace
def cmd_validate(args: argparse.Namespace) -> int:
    from .schema import validate_trace_dir

    report = validate_trace_dir(args.path, max_runs=args.max_runs, arrays=not args.no_arrays)
    if args.json:
        print(json.dumps(report.to_dict(), indent=1))
    else:
        print(report.format(args.limit))
    return 0 if report.ok else 1


# --------------------------------------------------------------------------------------------------- score-cascaded
def trace_masks(traces: Path, run: str, arm: str, policy: str, names: set[str]) -> tuple[dict[str, list[bool]], dict]:
    """Lost flags of each clip of one arm of a real run, and the place of its rendered payload."""
    import numpy as np

    from .schema import ArmName, FrameTrace

    trace = FrameTrace.load(traces / "runs" / run / "traces" / f"{arm}.npz")
    session = json.loads((traces / "packs" / f"{ArmName.parse(arm).session}.session.json").read_text())
    if policy in trace.status:
        lost = trace.status[policy] == 4  # concealed
    elif policy == "any":
        lost = trace.lost(0)
    elif policy.startswith("d") and policy[1:].isdigit():
        lost = trace.lost(0, float(policy[1:]))
    else:
        raise SystemExit(f"policy {policy!r}: use one of {sorted(trace.status)} (Opus arms), `any`, or `d<ms>`")
    masks = {}
    for clip in session["clips"]:
        if clip["name"] in names:
            masks[clip["name"]] = [bool(flag) for flag in lost[np.asarray(trace.clip[0]) == clip["index"]]]
    rendered = traces / "rendered" / run
    return masks, {"audio": rendered / f"{arm}.{policy}", "arrays": rendered / f"{arm}.{policy}.npz"}


def _load_cascaded_clips(workload_dir: str | None, limit: int) -> list[dict]:
    if workload_dir:
        wdir = Path(workload_dir)
        expected_path = wdir / "expected_calls.json"
        schema_path = wdir / "tool_schemas.json"
        if not expected_path.is_file():
            raise SystemExit(
                f"score-cascaded: {expected_path} not found. Run `vant-bench download --what workloads --out data` "
                "or omit --workload-dir to use the built-in synthetic workload."
            )
        expected = json.loads(expected_path.read_text())
        schemas = json.loads(schema_path.read_text())["domains"] if schema_path.is_file() else {}
        return [
            {
                "name": name,
                "text": row["text"],
                "calls": row["expected_tool_calls"],
                "domain": row["domain"],
                "schemas": schemas.get(row["domain"], []),
            }
            for name, row in expected.items()
        ][:limit]
    return load_synthetic_clips(limit=limit)


def cmd_score_cascaded(args: argparse.Namespace) -> int:
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    clips = _load_cascaded_clips(args.workload_dir, args.clips)
    oracle = [{"text": clip["text"], "calls": clip["calls"]} for clip in clips]
    adapters = [
        base.load_adapter(spec) if ":" in spec and not spec.startswith("mock") else None
        for spec in (args.adapter, args.tool_adapter)
    ]
    asr = next((a for a in adapters if isinstance(a, base.ASRAdapter)), None) or mock.MockASRAdapter()
    tool = next((a for a in adapters if isinstance(a, base.ToolCallAdapter)), None) or mock.MockToolCallAdapter(oracle)
    for adapter, spec in zip(adapters, (args.adapter, args.tool_adapter), strict=True):
        if adapter is not None and not isinstance(adapter, (base.ASRAdapter, base.ToolCallAdapter)):
            raise SystemExit(f"score-cascaded: {spec} is not an ASRAdapter and not a ToolCallAdapter")
    mock_asr = isinstance(asr, mock.MockASRAdapter)
    print(
        f"recognizer: {type(asr).__module__}.{type(asr).__name__}; tool-call model: "
        f"{type(tool).__module__}.{type(tool).__name__}; clips: {len(clips)}"
    )
    if mock_asr or isinstance(tool, mock.MockToolCallAdapter):
        print(colour(YELLOW, "note: a mock adapter is in use (pipeline check / synthetic simulation)."))
    rows = []
    if args.traces:
        traces = Path(args.traces)
        if not (args.run and args.arm):
            raise SystemExit("score-cascaded: with --traces, give --run <set>/<run> and --arm <session>.<arm>[@<relay>]")
        masks, rendered = trace_masks(traces, args.run, args.arm, args.policy, {clip["name"] for clip in clips})
        part = [clip for clip in clips if clip["name"] in masks]
        signals = None
        if not mock_asr:
            if rendered["audio"].is_dir():
                signals = [str(rendered["audio"] / f"{clip['name']}.flac") for clip in part]
            elif rendered["arrays"].is_file():
                import numpy as np

                data = np.load(rendered["arrays"])
                signals = [data[clip["name"]] for clip in part]
            else:
                raise SystemExit(
                    f"score-cascaded: no rendered payload at {rendered['audio']} or {rendered['arrays']}. "
                    "Render payloads with `python -m harness.analysis.render`."
                )
        rows.append((f"{args.run} {args.arm}.{args.policy}", score_cascaded(part, [masks[c["name"]] for c in part], asr, tool, signals)))
    else:
        if not mock_asr:
            raise SystemExit(
                "score-cascaded: a real recognizer needs a received signal. Give --traces, --run, --arm, "
                "and --policy; synthetic loss conditions are for the mock recognizer only."
            )
        for loss in args.loss:
            rng = random.Random(f"{args.seed}|{loss}")
            masks = [burst_mask(FRAMES_PER_WORD * len(clip["text"].split()), loss, args.burst_ms / 20.0, rng) for clip in clips]
            rows.append((f"synthetic bursts, {100 * loss:g} % loss, {args.burst_ms:g} ms", score_cascaded(clips, masks, asr, tool)))
    width = max(len(label) for label, _ in rows)
    print(f"{'condition':<{width}} {'lost frames':>11} {'WER':>8} {'critical tokens':>17} {'exact calls':>12} {'tool names':>11}")
    for label, row in rows:
        print(
            f"{label:<{width}} {percent(row['lost_frames']):>11} {percent(row['wer']):>8} "
            f"{str(row['critical_hit']) + '/' + str(row['critical_tokens']) + ' (' + percent(row['critical_recall']) + ')':>17} "
            f"{str(row['tool_call_exact']) + '/' + str(row['clips']):>12} {str(row['tool_name_exact']) + '/' + str(row['clips']):>11}"
        )
    if args.out:
        Path(args.out).write_text(json.dumps([{"condition": label, **row} for label, row in rows], indent=1))
        print(f"wrote {args.out}")
    return 0


# ------------------------------------------------------------------------------------------------- score-fullduplex
def read_transcripts(spec: str) -> list[dict]:
    path = Path(spec)
    if not path.is_file():
        raise SystemExit(f"score-fullduplex: transcripts file not found: {path}")
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        out = {
            "context_text": row.get("context_text", ""),
            "interrupt_text": row.get("interrupt_text", row.get("interruption_text", "")),
            "agent_transcript": row.get("agent_transcript", row.get("agent_text", "")),
            "label_raw": row.get("label_raw", row.get("judge_label")),
            "evidence_quote": row.get("evidence_quote", row.get("about_interrupt")),
            "context_quote": row.get("context_quote", row.get("about_context", "")) or "",
            "relevance_raw": row.get("relevance", row.get("relevance_1_5")),
            "control": bool(row.get("control", row.get("condition") == "control")),
            "model": str(row.get("model", row.get("group", "all"))),
        }
        if not out["context_text"] or not out["interrupt_text"]:
            raise SystemExit(f"score-fullduplex: line {number}: missing context_text or interrupt_text")
        rows.append(out)
    return rows


def cmd_score_fullduplex(args: argparse.Namespace) -> int:
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    rows = read_transcripts(args.transcripts)
    as_json = getattr(args, "json", False)
    if getattr(args, "judge", None):
        judge = mock.MockSemanticJudgeAdapter() if args.judge == "mock" else base.load_adapter(args.judge)
        if not isinstance(judge, base.SemanticJudgeAdapter):
            raise SystemExit(f"score-fullduplex: {args.judge} is not a SemanticJudgeAdapter")
        for row in rows:
            result = judge.score_response(row["context_text"], row["interrupt_text"], row["agent_transcript"])
            row["label_raw"], row["evidence_quote"] = result.label_raw, result.evidence_quote
            row["context_quote"], row["relevance_raw"] = result.context_quote or "", result.relevance
    scored, reasons = [], {}
    for row in rows:
        lexical = guard.topic_hit(row["agent_transcript"], row["context_text"], row["interrupt_text"])
        if row["label_raw"] is None:
            out = {"addressed_raw": lexical, "addressed": lexical, "label": guard.ADDRESSED if lexical else "", "guard": ""}
        else:
            quote = row["evidence_quote"] if row["evidence_quote"] is not None else row["agent_transcript"]
            result = guard.apply_lexical_evidence_guard(
                str(row["label_raw"]).strip().upper(),
                quote,
                row["agent_transcript"],
                row["context_text"],
                row["interrupt_text"],
                context_quote=row["context_quote"],
                relevance=row["relevance_raw"],
            )
            out = result.to_dict() if args.guard else {
                **result.to_dict(),
                "addressed": result.addressed_raw,
                "label": result.label_raw,
                "guard": "",
            }
        if out["guard"]:
            reasons[out["guard"]] = reasons.get(out["guard"], 0) + 1
        scored.append({**row, **out, "topic_hit": lexical})
    judged = sum(row["label_raw"] is not None for row in rows)
    quotes = sum(row["label_raw"] is not None and row["evidence_quote"] is not None for row in rows)
    if args.out:
        keep = (
            "model", "control", "context_text", "interrupt_text", "agent_transcript",
            "label_raw", "label", "guard", "addressed_raw", "addressed", "topic_hit",
        )
        Path(args.out).write_text("".join(json.dumps({key: row.get(key) for key in keep}) + "\n" for row in scored))
    if as_json:
        groups = []
        for model in sorted({row["model"] for row in scored}):
            part = [row for row in scored if row["model"] == model]
            summary = guard.summarize(part)
            for name in ("control", "interruption"):
                group = [row for row in part if bool(row["control"]) == (name == "control")]
                if group:
                    groups.append({
                        "model": model,
                        "trials": name,
                        "count": len(group),
                        "addressed_raw": round(summary[name]["addressed_raw"], 4),
                        "addressed_guarded": round(summary[name]["addressed_guarded"], 4) if args.guard else None,
                        "lexical": round(sum(row["topic_hit"] for row in group) / len(group), 4),
                    })
        print(json.dumps({"trials": len(rows), "judged": judged, "guard": bool(args.guard), "groups": groups, "guard_changes": reasons}, indent=1))
        return 0
    print(f"trials: {len(rows):,}; with a judge label: {judged:,}; with an evidence quote: {quotes:,}; guard: {'on' if args.guard else 'off'}")
    print(f"{'model':<10} {'trials':<14} {'count':>7} {'raw judge':>11} {'guarded':>10} {'lexical':>9}")
    for model in sorted({row["model"] for row in scored}):
        part = [row for row in scored if row["model"] == model]
        summary = guard.summarize(part)
        for name, label in (("control", "silent control"), ("interruption", "interruption")):
            group = [row for row in part if bool(row["control"]) == (name == "control")]
            if group:
                lexical = sum(row["topic_hit"] for row in group) / len(group)
                print(
                    f"{model:<10} {label:<14} {len(group):>7,} {percent(summary[name]['addressed_raw']):>11} "
                    f"{percent(summary[name]['addressed_guarded']) if args.guard else '-':>10} {percent(lexical):>9}"
                )
    if args.guard:
        print("label changes of the guard: " + (", ".join(f"{reason}: {count:,}" for reason, count in sorted(reasons.items())) or "none"))
    if args.out:
        print(f"wrote {args.out}")
    return 0


# ---------------------------------------------------------------------------------------------------- list-profiles
def cmd_list_profiles(args: argparse.Namespace) -> int:
    rows = [p for p in catalog.PROFILES if args.category == "all" or p["category"] == args.category]
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    print(f"{'profile':<26} {'category':<11} {'queue':<16} description")
    print("-" * 92)
    for row in rows:
        print(f"{row['name']:<26} {row['category']:<11} {row['queue']:<16} {row['description']}")
    print(f"\n{len(rows)} profiles listed (filter with --category loss|burst|congestion|dynamic|topology; --json for JSON).")
    return 0


# -------------------------------------------------------------------------------------------------------- list-arms
def cmd_list_arms(args: argparse.Namespace) -> int:
    rows = [
        a for a in catalog.ARMS
        if (args.carrier == "all" or a["carrier"] == args.carrier)
        and (args.codec == "all" or a["codec"] == args.codec)
    ]
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    if getattr(args, "verbose", False):
        for row in rows:
            mc = row["media_config"]
            sc = row["sender_config"]
            rc = row["receiver_config"]
            tc = row["transport_config"]
            pc = row["playout_config"]
            print(f"=== {row['name']} ({row['carrier']} / {row['codec']} / {row['direction']}) ===")
            print(f"  summary   : {row['description']}")
            print(
                f"  media     : {mc['version']} | {mc['sample_rate_hz']} Hz {mc['channels']}ch | "
                f"{mc['target_bitrate_bps']} bps | {mc['frame_ms']} ms | {mc['rate_control']} | "
                f"DTX={mc['dtx']} | loss_hint={mc['loss_hint_pct']}% | {mc['fec_or_split']}"
            )
            print(
                f"  sender    : {sc['protocol']} | {sc['role']} | {sc['mapping']} | "
                f"group_frames={sc['group_frames']} | priority={sc['priority']} | "
                f"timeout_ms={sc['delivery_timeout_ms']} ({sc['timeout_mechanism']}) | pacing={sc['pacing']}"
            )
            print(
                f"  receiver  : {rc['role']} | sub_priority={rc['subscriber_priority']} | "
                f"group_order={rc['group_order']} | filter={rc['filter_type']} | "
                f"stop_sending={rc['stop_sending']} | feedback={rc['nack_or_xr']}"
            )
            print(
                f"  transport : {tc['stack']} | cc={tc['congestion_control']} | "
                f"max_uni_streams={tc['max_uni_streams']} | initial_rtt_ms={tc['initial_rtt_ms']} | "
                f"max_ack_delay_ms={tc['max_ack_delay_ms']} | {tc['tls_or_nodelay']}"
            )
            print(
                f"  playout   : policies={pc['policies']} | rolling_base_ms={pc['rolling_base_window_ms']} | "
                f"adaptive=({pc['adaptive_target_ms']}/{pc['adaptive_max_wait_ms']}/{pc['adaptive_catch_up']}) | "
                f"sync={pc['multi_track_sync']}"
            )
        print(f"\n{len(rows)} arms listed with full protocol/media/playout configuration (--json for machine-readable output).")
        return 0
    print(f"{'arm':<30} {'carrier':<8} {'codec':<6} {'frame_ms':>8} {'dir':<9} description")
    print("-" * 104)
    for row in rows:
        print(
            f"{row['name']:<30} {row['carrier']:<8} {row['codec']:<6} {row['frame_ms']:8.1f} "
            f"{row['direction']:<9} {row['description']}"
        )
    print(f"\n{len(rows)} arms listed (filter with --carrier, --codec; --verbose for full config; --json for JSON).")
    return 0


# ------------------------------------------------------------------------------------------------------- eval-codec
def cmd_eval_codec(args: argparse.Namespace) -> int:
    from . import channel, opus_codec, perceptual

    if args.codec != "opus":
        raise SystemExit(
            f"eval-codec: offline codec '{args.codec}' requires external neural codec weights; "
            "libopus 1.6.1 (`--codec opus`) runs natively on any CPU."
        )

    try:
        opus_ver = opus_codec.version()
    except FileNotFoundError as exc:
        raise SystemExit(
            f"eval-codec: {exc}. Build libopus 1.6.1 via `sh scripts/build_opus.sh` or set VANT_BENCH_OPUS_LIB."
        ) from exc

    if args.audio:
        audio, sr = perceptual.load_waveform(args.audio, perceptual.DEFAULT_SAMPLE_RATE)
        clip_id = Path(args.audio).stem
        source_label = str(args.audio)
    else:
        sr = perceptual.DEFAULT_SAMPLE_RATE
        audio = perceptual.synthesize_speech_like(duration_s=args.duration, sample_rate=sr, seed=args.seed)
        clip_id = f"synthetic_{args.duration:g}s"
        source_label = f"synthetic voiced-formant signal ({args.duration:g} s, 24 kHz)"

    want_perceptual = not args.no_perceptual
    pystoi_missing = False
    rows: list[dict] = []
    for mode in args.modes:
        enc = opus_codec.encode(audio, mode, sample_rate=sr)
        wstats = opus_codec.wire_stats(enc)
        n_pkts = len(enc.packets)
        frame_ms = float(enc.config.frame_ms)
        for regime in args.regimes:
            if regime not in channel.REGIMES:
                known = ", ".join(channel.REGIMES)
                raise SystemExit(f"eval-codec: unknown regime {regime!r}; choose from: {known}")
            lost = channel.loss_mask(regime, n_pkts, frame_ms, clip_id, seed=args.seed)
            deg, counts = opus_codec.decode(enc, lost, deep_plc=not args.no_deep_plc)
            pm: dict[str, float | int | None] = {"stoi": None, "estoi": None, "si_sdr_db": None, "lsd_db": None}
            if want_perceptual:
                try:
                    pm = perceptual.compute_perceptual_metrics(audio, deg, sample_rate=sr, require_pystoi=False)
                    if pm["stoi"] is None:
                        pystoi_missing = True
                except ImportError:
                    want_perceptual = False
            rows.append({
                "mode": mode,
                "regime": regime,
                "frame_ms": frame_ms,
                "packets": n_pkts,
                "payload_kbps": round(wstats["payload_kbps"], 2),
                "transport_kbps": round(wstats["transport_kbps"], 2),
                "lost_frac": round(counts["lost_packets"] / max(1, n_pkts), 4),
                "repaired_frac": round((counts["lbrr"] + counts["dred"]) / max(1, n_pkts), 4),
                "concealed_frac": round(counts["plc"] / max(1, n_pkts), 4),
                "stoi": pm["stoi"],
                "estoi": pm["estoi"],
                "si_sdr_db": pm["si_sdr_db"],
                "lsd_db": pm["lsd_db"],
            })

    payload = {"opus_version": opus_ver, "source": source_label, "seed": args.seed, "rows": rows}
    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2))
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print(f"libopus: {opus_ver} | source: {source_label} | deep_plc: {not args.no_deep_plc}")
    print(f"{'mode':<18} {'regime':<16} {'ms':>4} {'wire_k':>7} {'lost':>7} {'repair':>7} {'plc':>7} "
          f"{'STOI':>6} {'ESTOI':>6} {'SI-SDR':>7} {'LSD':>6}")
    print("-" * 100)
    for r in rows:
        fmt = lambda v, spec: "-" if v is None else format(v, spec)
        print(
            f"{r['mode']:<18} {r['regime']:<16} {r['frame_ms']:4.0f} {r['transport_kbps']:7.1f} "
            f"{100 * r['lost_frac']:6.1f}% {100 * r['repaired_frac']:6.1f}% {100 * r['concealed_frac']:6.1f}% "
            f"{fmt(r['stoi'], '.3f'):>6} {fmt(r['estoi'], '.3f'):>6} "
            f"{fmt(r['si_sdr_db'], '.2f'):>7} {fmt(r['lsd_db'], '.2f'):>6}"
        )
    if pystoi_missing:
        print(colour(YELLOW, "note: install `pip install -e \".[perceptual]\"` to include STOI/ESTOI alongside SI-SDR and LSD."))
    if args.out:
        print(f"wrote {args.out}")
    return 0


# ------------------------------------------------------------------------------------------------- score-perceptual
def cmd_score_perceptual(args: argparse.Namespace) -> int:
    from . import perceptual

    pairs_in: list[dict] = []
    if args.manifest:
        for line in Path(args.manifest).read_text().splitlines():
            if line.strip():
                pairs_in.append(json.loads(line))
    elif args.ref and args.deg:
        item: dict = {"ref": args.ref, "deg": args.deg}
        if args.ref_text is not None:
            item["ref_text"] = args.ref_text
        if args.hyp_text is not None:
            item["hyp_text"] = args.hyp_text
        if args.entities:
            item["entities"] = args.entities
        if args.expected_calls:
            item["expected_calls"] = json.loads(args.expected_calls)
        if args.pred_calls:
            item["pred_calls"] = json.loads(args.pred_calls)
        pairs_in.append(item)
    else:
        raise SystemExit("score-perceptual: pass --ref REF --deg DEG or --manifest PAIRS.jsonl")

    rows: list[dict] = []
    for idx, item in enumerate(pairs_in):
        ref_wav, sr = perceptual.load_waveform(item["ref"], perceptual.DEFAULT_SAMPLE_RATE)
        deg_wav, _ = perceptual.load_waveform(item["deg"], sr)
        pm = perceptual.compute_perceptual_metrics(ref_wav, deg_wav, sample_rate=sr, require_pystoi=args.require_pystoi)
        row: dict = {
            "id": item.get("clip", item.get("id", f"pair_{idx}")),
            "ref": str(item["ref"]),
            "deg": str(item["deg"]),
            **pm,
        }
        if "ref_text" in item and "hyp_text" in item:
            row["wer"] = round(text.wer([(item["ref_text"], item["hyp_text"])]), 4)
            ents = item.get("entities")
            if ents is None and item.get("expected_calls"):
                ents = text.entities_of_calls(item["expected_calls"])
            if ents:
                row["critical_recall"] = round(
                    text.critical_token_recall([(item["ref_text"], item["hyp_text"], ents)]), 4
                )
        if "expected_calls" in item and "pred_calls" in item:
            sc = toolcalls.score_calls(item["expected_calls"], item["pred_calls"])
            row["tool_call_exact"] = int(sc["tool_call_exact"])
            row["tool_name_exact"] = int(sc["tool_name_exact"])
        rows.append(row)

    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2))
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0

    print(f"{'id':<20} {'STOI':>7} {'ESTOI':>7} {'SI-SDR':>8} {'LSD':>7} {'WER':>8} {'Crit':>8} {'ToolEx':>7}")
    print("-" * 80)
    for r in rows:
        fmt = lambda v, spec: "-" if v is None else format(v, spec)
        wer_s = "-" if "wer" not in r else f"{100 * r['wer']:.1f}%"
        crit_s = "-" if "critical_recall" not in r or r["critical_recall"] != r["critical_recall"] else f"{100 * r['critical_recall']:.1f}%"
        tex_s = "-" if "tool_call_exact" not in r else str(r["tool_call_exact"])
        print(
            f"{str(r['id']):<20} {fmt(r['stoi'], '.4f'):>7} {fmt(r['estoi'], '.4f'):>7} "
            f"{fmt(r['si_sdr_db'], '.2f'):>8} {fmt(r['lsd_db'], '.2f'):>7} {wer_s:>8} {crit_s:>8} {tex_s:>7}"
        )
    if args.out:
        print(f"wrote {args.out}")
    return 0


# -------------------------------------------------------------------------------------------------------- steer-sim
def cmd_steer_sim(args: argparse.Namespace) -> int:
    from . import steering

    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())

    known = dict(steering.SCENARIOS)
    custom: list[str] = []
    for item in getattr(args, "trajectory", None) or []:
        name, _, body = item.partition("=")
        regimes = {regime.value: regime for regime in steering.BottleneckRegime}
        segments = []
        for part in body.split(","):
            regime, _, seconds = part.strip().partition(":")
            if regime not in regimes or not seconds.isdigit() or int(seconds) < 1:
                raise SystemExit(
                    f"steer-sim: --trajectory {item!r}: use NAME=regime:seconds,... with regimes {', '.join(regimes)}"
                )
            segments.append(steering.ScenarioSegment(regimes[regime], int(seconds)))
        if not name or name in steering.SCENARIOS:
            raise SystemExit(
                f"steer-sim: --trajectory {item!r}: give a new name (not one of {', '.join(steering.SCENARIOS)})"
            )
        known[name] = segments
        custom.append(name)

    if custom and (not args.scenario or "all" in args.scenario):
        scenarios = custom
    elif not args.scenario or "all" in args.scenario:
        scenarios = list(steering.SCENARIOS.keys())
    else:
        for sc in args.scenario:
            if sc not in known:
                raise SystemExit(f"steer-sim: unknown scenario {sc!r}; choose from: {', '.join(known)}")
        scenarios = list(args.scenario) + [name for name in custom if name not in args.scenario]

    policies = args.policy or [
        "steering_casc_multicodec",
        "steering_casc_webrtc",
        "steering_fullduplex",
        "gcc_adaptive_opus",
        "static_webrtc_opus_20ms",
        "static_webrtc_opus_16k_60ms",
    ]
    for spec in policies:
        steering.load_policy(spec)

    rows: list[dict] = []
    for scen_name in scenarios:
        segments = known[scen_name]
        for spec in policies:
            res = steering.simulate_policy(spec, segments, sessions=args.sessions, seed=args.seed)
            rows.append({"scenario": scen_name, **res})

    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2))
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0

    for scen_name in scenarios:
        dur = sum(seg.duration_s for seg in known[scen_name])
        print(colour(BOLD, f"=== {scen_name} ({args.sessions} sessions, {dur} s) ==="))
        print(f"{'policy':<36} {'reg_acc':>8} {'conv_s':>7} {'sw':>5} {'loss':>7} {'wire_k':>7} {'in240':>7}")
        print("-" * 84)
        for r in rows:
            if r["scenario"] != scen_name:
                continue
            print(
                f"{r['policy']:<36} {100 * r['regime_acc']:7.1f}% {r['conv_latency_s']:6.1f}s "
                f"{r['switches_per_session']:5.1f} {100 * r['unrecovered_loss']:6.1f}% "
                f"{r['wire_kbps']:7.1f} {100 * r['in_240ms_budget']:6.1f}%"
            )
    if args.out:
        print(f"wrote {args.out}")
    return 0


# --------------------------------------------------------------------------------------------------------- audit-ui
def cmd_audit_ui(args: argparse.Namespace) -> int:
    root = require_repo()
    out_dir = Path(args.out)

    if args.score:
        key_path = Path(args.key) if args.key else out_dir / "unblinding_key.json"
        cmd = [
            sys.executable,
            str(root / "scripts" / "score_human_audit.py"),
            "--labels", str(args.score),
            "--key", str(key_path),
        ]
        if args.report_out:
            cmd += ["--out", str(args.report_out)]
        proc = subprocess.run(cmd, cwd=root, capture_output=args.json, text=True, check=False)
        if proc.returncode != 0:
            if args.json and proc.stderr:
                sys.stderr.write(proc.stderr)
            return proc.returncode
        if args.json:
            print(Path(args.report_out).read_text() if args.report_out else json.dumps({"stdout": proc.stdout}, indent=2))
        return 0

    html_path = out_dir / "audit_reviewer.html"
    if args.rebuild or not html_path.is_file():
        cmd = [
            sys.executable,
            str(root / "scripts" / "build_human_audit.py"),
            "--trials", str(args.trials),
            "--out", str(out_dir),
            "--seed", str(args.seed),
        ]
        proc = subprocess.run(cmd, cwd=root, capture_output=args.json, text=True, check=False)
        if proc.returncode != 0:
            if args.json and proc.stderr:
                sys.stderr.write(proc.stderr)
            return proc.returncode

    info = {
        "out_dir": str(out_dir.resolve()),
        "reviewer_html": str(html_path.resolve()),
        "audit_sheet_csv": str((out_dir / "audit_sheet.csv").resolve()),
        "unblinding_key_json": str((out_dir / "unblinding_key.json").resolve()),
        "seed": args.seed,
    }
    if args.json:
        print(json.dumps(info, indent=2))
        return 0

    print(f"Human audit bundle ready in {info['out_dir']}:")
    print(f"  reviewer page:  {info['reviewer_html']}")
    print(f"  spreadsheet:    {info['audit_sheet_csv']}")
    print(f"  unblinding key: {info['unblinding_key_json']}  (keep closed until labeling is complete)")
    if args.serve:
        import functools
        import http.server

        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(out_dir.resolve()))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler)
        url = f"http://127.0.0.1:{args.port}/audit_reviewer.html"
        print(f"Serving audit reviewer at {url} (Ctrl-C to stop)")
        if not args.no_open:
            import webbrowser

            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nstopped.")
        finally:
            server.server_close()
    elif not args.no_open:
        import webbrowser

        webbrowser.open(html_path.resolve().as_uri())
    return 0


# ------------------------------------------------------------------------------------------------------- submit
def cmd_submit(args: argparse.Namespace) -> int:
    from .submission import SubmissionError, init_submission, run_submission, verify_submission

    try:
        if args.submit_command == "init":
            files = init_submission(args.directory, args.track, name=args.name, organization=args.org)
            print(colour(GREEN, f"scaffolded {args.track} submission in {args.directory}"))
            for path in files:
                print(f"  {path}")
            print(f"next: vant-bench submit run {args.directory} --suite smoke")
            return 0
        if args.submit_command == "run":
            bundle = run_submission(args.directory, suite=args.suite, out_dir=args.out, mode=args.mode)
            regimes = ", ".join(sorted(bundle["regimes"]))
            print(colour(GREEN, f"ran {bundle['submission_id']} ({bundle['track']}, suite {bundle['suite']})"))
            print(f"  badge: {bundle['verified_badge']}; bundle_sha256: {bundle['bundle_sha256']}")
            print(f"  regimes: {regimes}")
            print(f"  result: {Path(args.out or args.directory) / 'result_bundle.json'}")
            return 0
        if args.submit_command == "verify":
            failed = 0
            for target in args.paths:
                result = verify_submission(target, strict=args.strict)
                print(result.format(verbose=args.verbose))
                if not result.ok:
                    failed += 1
            return 1 if failed else 0
    except SubmissionError as error:
        print(colour(RED, f"submit: {error}"), file=sys.stderr)
        return 1
    return 2


def cmd_leaderboard(args: argparse.Namespace) -> int:
    from .leaderboard import build_leaderboard
    from .submission import SubmissionError

    try:
        payload = build_leaderboard(args.submissions_dir, args.out_dir, args.docs_out)
    except SubmissionError as error:
        print(colour(RED, f"leaderboard: {error}"), file=sys.stderr)
        return 1
    print(colour(GREEN, f"leaderboard built from {len(payload['submissions'])} verified submissions"))
    print(f"  {Path(args.out_dir) / 'leaderboard.json'}")
    print(f"  {Path(args.out_dir) / 'index.html'}")
    if args.docs_out:
        print(f"  {args.docs_out}")
    return 0


# -------------------------------------------------------------------------------------------------------------- main
def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="vant-bench", description="Task-scored benchmark toolkit for voice-AI transports.")
    top.add_argument("--version", action="version", version=f"vant-bench {__version__}")
    commands = top.add_subparsers(dest="command", required=True)

    smoke = commands.add_parser("smoke", help="CPU end-to-end synthetic check: trace schema, scoring, guard, steering, VAD")
    smoke.add_argument("--json", action="store_true", help="print the steps as JSON")
    smoke.set_defaults(handler=cmd_smoke)

    dl = commands.add_parser("download", help="download trace archive and benchmark workloads from Hugging Face")
    dl.add_argument("--what", default="all", choices=("all", "traces", "workloads"), help="what to download (default: all)")
    dl.add_argument("--out", default="data", help="destination directory (default: data)")
    dl.add_argument("--no-extract", action="store_true", help="do not unpack the trace archive tarball")
    dl.add_argument("--token", help="optional Hugging Face token (or set HF_TOKEN)")
    dl.add_argument("--json", action="store_true", help="print download summary as JSON")
    dl.set_defaults(handler=cmd_download)

    validate = commands.add_parser("validate-trace", help="validate a .npz trace archive against the schema")
    validate.add_argument("path", help="directory with MANIFEST.json and runs/")
    validate.add_argument("--max-runs", type=int, help="open the trace files of the first N runs only")
    validate.add_argument("--no-arrays", action="store_true", help="check the manifest and the meta files only")
    validate.add_argument("--limit", type=int, default=20, help="number of errors and warnings to print")
    validate.add_argument("--json", action="store_true", help="print the report as JSON")
    validate.set_defaults(handler=cmd_validate)

    cascaded = commands.add_parser("score-cascaded", help="score an ASR or tool-call adapter from scratch")
    cascaded.add_argument("--adapter", default="mock", help="package.module:Class of an ASRAdapter or ToolCallAdapter (default: mock)")
    cascaded.add_argument("--tool-adapter", default="mock", help="package.module:Class of a ToolCallAdapter (default: mock)")
    cascaded.add_argument("--workload-dir", help="directory with downloaded expected_calls.json and tool_schemas.json (omit for built-in synthetic workload)")
    cascaded.add_argument("--clips", type=int, default=16, help="number of clips (default: 16)")
    cascaded.add_argument("--loss", type=float, nargs="+", default=[0.0, 0.05, 0.10, 0.30], help="synthetic loss rates")
    cascaded.add_argument("--burst-ms", type=float, default=240.0, help="mean burst length in ms")
    cascaded.add_argument("--seed", type=int, default=0)
    cascaded.add_argument("--traces", help="trace archive directory for real arrival traces")
    cascaded.add_argument("--run", help="<set>/<run> below runs/ of the archive")
    cascaded.add_argument("--arm", help="arm name, for example casc.webrtc_opus_dred")
    cascaded.add_argument("--policy", default="strict60", help="receiver policy: strict60, adaptive, age240, any, d240")
    cascaded.add_argument("--out", help="write scores to this JSON file")
    cascaded.set_defaults(handler=cmd_score_cascaded)

    duplex = commands.add_parser("score-fullduplex", help="apply lexical evidence guard and compute rates on interruption transcripts")
    duplex.add_argument("--transcripts", required=True, help="JSONL file of full-duplex interruption trials")
    duplex.add_argument("--guard", action="store_true", help="apply the lexical evidence guard")
    duplex.add_argument("--out", help="write scored trials to this JSONL file")
    duplex.add_argument("--judge", help="label each trial with package.module:Class of a SemanticJudgeAdapter, or mock")
    duplex.add_argument("--json", action="store_true", help="print rates as JSON")
    duplex.set_defaults(handler=cmd_score_fullduplex)

    profiles = commands.add_parser("list-profiles", help="list all 23 network impairment profiles, dynamic trajectories, and topologies")
    profiles.add_argument("--category", default="all", choices=("all", "loss", "burst", "congestion", "dynamic", "topology"), help="filter profiles by category")
    profiles.add_argument("--json", action="store_true", help="print profiles as JSON")
    profiles.set_defaults(handler=cmd_list_profiles)

    arms = commands.add_parser("list-arms", help="list all 37 codec and transport arms")
    arms.add_argument("--carrier", default="all", choices=("all", "webrtc", "ws", "moq"), help="filter by transport carrier")
    arms.add_argument("--codec", default="all", choices=("all", "opus", "mimi", "haru"), help="filter by audio representation")
    arms.add_argument("--verbose", "-v", action="store_true", help="show full media, sender, receiver, transport, and playout configs")
    arms.add_argument("--json", action="store_true", help="print arms as JSON")
    arms.set_defaults(handler=cmd_list_arms)

    eval_codec = commands.add_parser("eval-codec", help="offline codec/impairment sweep with libopus 1.6.1 (wire rate, PLC, DRED, perceptual)")
    eval_codec.add_argument("--codec", default="opus", choices=("opus", "mimi", "haru"), help="codec family (default: opus)")
    eval_codec.add_argument("--modes", nargs="+", default=["opus_plc", "opus_lbrr", "opus_dred", "opus_16k_60ms"], help="Opus modes")
    eval_codec.add_argument("--regimes", nargs="+", default=["clean", "rand_10", "burst_10_240ms"], help="channel loss regimes")
    eval_codec.add_argument("--audio", help="path to input WAV/FLAC clip (omit to use a synthetic speech-band test clip)")
    eval_codec.add_argument("--duration", type=float, default=6.0, help="synthetic clip duration in seconds (default: 6.0)")
    eval_codec.add_argument("--seed", type=int, default=0, help="channel RNG seed")
    eval_codec.add_argument("--no-deep-plc", action="store_true", help="disable Opus Deep PLC")
    eval_codec.add_argument("--no-perceptual", action="store_true", help="skip STOI/ESTOI/SI-SDR/LSD computation")
    eval_codec.add_argument("--json", action="store_true", help="print results as JSON")
    eval_codec.add_argument("--out", help="write JSON results to this file")
    eval_codec.set_defaults(handler=cmd_eval_codec)

    perc = commands.add_parser("score-perceptual", help="compute STOI/ESTOI/SI-SDR/LSD paired against ASR and tool-call scores")
    perc.add_argument("--ref", help="reference clean WAV/FLAC path")
    perc.add_argument("--deg", help="degraded WAV/FLAC path")
    perc.add_argument("--ref-text", help="optional reference transcript for WER / critical-token recall")
    perc.add_argument("--hyp-text", help="optional hypothesis transcript for WER / critical-token recall")
    perc.add_argument("--entities", nargs="+", help="optional critical tokens/entities")
    perc.add_argument("--expected-calls", help="optional JSON list of expected tool calls")
    perc.add_argument("--pred-calls", help="optional JSON list of predicted tool calls")
    perc.add_argument("--manifest", help="JSONL file of {ref, deg, ...} pairs")
    perc.add_argument("--require-pystoi", action="store_true", help="fail if pystoi is not installed")
    perc.add_argument("--json", action="store_true", help="print results as JSON")
    perc.add_argument("--out", help="write JSON results to this file")
    perc.set_defaults(handler=cmd_score_perceptual)

    steer = commands.add_parser("steer-sim", help="simulate any SteeringPolicy across 120 s dynamic trajectories")
    steer.add_argument("--policy", action="append", help="built-in policy name or custom module:Class (repeatable)")
    steer.add_argument("--scenario", nargs="+", default=["all"], help="built-in trajectories or 'all'")
    steer.add_argument("--trajectory", action="append", metavar="NAME=REGIME:SECONDS,...", help="custom trajectory (repeatable)")
    steer.add_argument("--sessions", type=int, default=16, help="number of seeded sessions per trajectory (default: 16)")
    steer.add_argument("--seed", type=int, default=0, help="base RNG seed (default: 0)")
    steer.add_argument("--json", action="store_true", help="print results as JSON")
    steer.add_argument("--out", help="write JSON results to this file")
    steer.set_defaults(handler=cmd_steer_sim)

    from . import scenarios as scenario_module

    scenario_module.add_parser(commands)

    from . import multiturn

    multiturn.add_parser(commands)

    from . import interruption

    interruption.add_parser(commands)

    audit = commands.add_parser("audit-ui", help="build, open, or score a local blinded HTML human audit reviewer from scored trials")
    audit.add_argument("--trials", default="examples/byo_agent/trials_sample.jsonl", help="scored full-duplex JSONL file")
    audit.add_argument("--out", default="data/human_audit", help="output directory for the audit bundle (default: data/human_audit)")
    audit.add_argument("--seed", type=int, default=20270111, help="deterministic shuffle seed")
    audit.add_argument("--rebuild", action="store_true", help="force rebuilding the audit HTML/CSV")
    audit.add_argument("--no-open", action="store_true", help="do not launch a web browser")
    audit.add_argument("--serve", action="store_true", help="serve audit_reviewer.html on 127.0.0.1 via HTTP")
    audit.add_argument("--port", type=int, default=8765, help="port for --serve (default: 8765)")
    audit.add_argument("--score", help="score a completed human_labels.csv instead of building/opening the UI")
    audit.add_argument("--key", help="unblinding_key.json path for --score (default: <out>/unblinding_key.json)")
    audit.add_argument("--report-out", help="write JSON scoring report when using --score")
    audit.add_argument("--json", action="store_true", help="print output as JSON")
    audit.set_defaults(handler=cmd_audit_ui)

    from . import submission as submission_module

    submit = commands.add_parser("submit", help="community submission CLI: init, run, verify")
    submit_commands = submit.add_subparsers(dest="submit_command", required=True)
    submit_init = submit_commands.add_parser("init", help="scaffold submission.yaml, a starter adapter, and README.md")
    submit_init.add_argument("directory", help="submission directory to create")
    submit_init.add_argument("--track", required=True, choices=submission_module.TRACKS, help="submission track")
    submit_init.add_argument("--name", help="display name (default: directory name)")
    submit_init.add_argument("--org", help="organization name (default: Community)")
    submit_init.set_defaults(handler=cmd_submit)
    submit_run = submit_commands.add_parser("run", help="execute a submission end to end and emit result_bundle.json")
    submit_run.add_argument("directory", help="submission directory with submission.yaml")
    submit_run.add_argument("--suite", default="core", choices=submission_module.SUITES, help="coverage suite (default: core)")
    submit_run.add_argument("--out", help="output directory (default: the submission directory)")
    submit_run.add_argument("--mode", default="local", choices=("local", "docker"), help="transport execution mode")
    submit_run.set_defaults(handler=cmd_submit)
    submit_verify = submit_commands.add_parser("verify", help="verify a submission directory or result_bundle.json")
    submit_verify.add_argument("paths", nargs="+", help="submission directory or result_bundle.json")
    submit_verify.add_argument("--strict", action="store_true", help="fail on warnings and require full recomputation")
    submit_verify.add_argument("--verbose", action="store_true", help="print passed check details")
    submit_verify.set_defaults(handler=cmd_submit)

    board = commands.add_parser("leaderboard", help="build static leaderboard artifacts from verified submissions")
    board_commands = board.add_subparsers(dest="leaderboard_command", required=True)
    board_build = board_commands.add_parser("build", help="verify submissions and emit leaderboard artifacts")
    board_build.add_argument("--submissions-dir", required=True, help="root directory containing submission directories")
    board_build.add_argument("--out-dir", required=True, help="output directory for static leaderboard files")
    board_build.add_argument("--docs-out", help="optional markdown summary output path")
    board_build.set_defaults(handler=cmd_leaderboard)
    return top


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())

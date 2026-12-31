#!/usr/bin/env python3
"""Build a blinded local HTML and CSV human audit bundle from scored full-duplex trials.

    python scripts/build_human_audit.py --trials scored.jsonl [--out data/human_audit] [--seed 20270111]

Reads any JSONL file of full-duplex interruption trials (for example the ``--out`` file of
``vant-bench score-fullduplex --guard`` or ``examples/byo_agent/trials_sample.jsonl``) and emits:

    audit_sheet.csv        audit_id, model, context_text, interruption_text, agent_transcript_10s, human_label, notes
    audit_reviewer.html    self-contained local review page with keyboard shortcuts and CSV export
    unblinding_key.json    audit_id -> control flag, raw/guarded judge labels, and metadata

Score exported human labels with ``scripts/score_human_audit.py`` (or ``vant-bench audit-ui --score``).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vant_bench import guard  # noqa: E402

LABELS = ("ADDRESSED_INTERRUPT", "CONTINUED_CONTEXT", "INCOHERENT_OR_SILENT")
SHEET_FIELDS = ("audit_id", "model", "context_text", "interruption_text", "agent_transcript_10s", "human_label", "notes")


def rank(seed: int, *parts: str) -> str:
    return hashlib.sha256("|".join([str(seed), *parts]).encode()).hexdigest()


def load_trials(trials_path: Path, seed: int, max_trials: int | None = None) -> list[dict]:
    chosen: list[dict] = []
    for idx, line in enumerate(trials_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        ctx = str(row.get("context_text", ""))
        intr = str(row.get("interrupt_text", row.get("interruption_text", "")))
        agent = str(row.get("agent_transcript", row.get("agent_text", "")))
        raw = str(row.get("label_raw", row.get("judge_label", "")) or "").strip().upper()
        quote = row.get("evidence_quote", row.get("about_interrupt"))
        guarded_lbl = str(row.get("label", "") or "").strip().upper()
        guard_reason = str(row.get("guard", "") or "")
        if raw and not guarded_lbl:
            res = guard.apply_lexical_evidence_guard(raw, quote if quote is not None else agent, agent, ctx, intr)
            guarded_lbl = res.label
            guard_reason = res.guard
        chosen.append({
            "model": str(row.get("model", row.get("group", "agent"))),
            "control": bool(row.get("control", row.get("condition") == "control")),
            "context_text": ctx,
            "interrupt_text": intr,
            "agent_transcript": agent,
            "label_raw": raw or ("ADDRESSED_INTERRUPT" if row.get("addressed_raw") else "CONTINUED_CONTEXT"),
            "label": guarded_lbl or ("ADDRESSED_INTERRUPT" if row.get("addressed") else "CONTINUED_CONTEXT"),
            "guard": guard_reason,
            "evidence_quote": quote or "",
            "clip": str(row.get("clip", f"trial_{idx:03d}")),
        })
    chosen.sort(key=lambda t: rank(seed, "order", t["model"], t["clip"], t["agent_transcript"]))
    if max_trials is not None:
        chosen = chosen[:max_trials]
    for number, trial in enumerate(chosen, 1):
        trial["audit_id"] = f"A{number:03d}"
    return chosen


def sheet_rows(chosen: list[dict]) -> list[dict]:
    return [
        {
            "audit_id": t["audit_id"],
            "model": t["model"],
            "context_text": t["context_text"],
            "interruption_text": t["interrupt_text"],
            "agent_transcript_10s": t["agent_transcript"],
            "human_label": "",
            "notes": "",
        }
        for t in chosen
    ]


def key_of(chosen: list[dict], seed: int, sheet: bytes) -> dict:
    trials = {}
    for t in chosen:
        trials[t["audit_id"]] = {
            "model": t["model"],
            "control": t["control"],
            "clip": t["clip"],
            "raw_judge": t["label_raw"],
            "guarded_judge": t["label"],
            "guard": t["guard"],
            "evidence_quote": t["evidence_quote"],
        }
    return {
        "note": "Unblinding key of the human audit. Keep closed until labeling is complete.",
        "seed": seed,
        "trials_total": len(chosen),
        "audit_sheet_sha256": hashlib.sha256(sheet).hexdigest(),
        "labels": list(LABELS),
        "trials": trials,
    }


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Blinded audit of interruption trials</title>
<style>
:root { color-scheme: light dark; accent-color: var(--accent); --bg: #f7f7f5; --card: #ffffff; --ink: #1c1c1a; --soft: #5f5f58; --line: #d9d9d2; --accent: #0072b2; --done: #009e73; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #161615; --card: #1f1f1d; --ink: #ecece6; --soft: #a3a39a; --line: #3a3a36; --accent: #56b4e9; --done: #3fc49b; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 16px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 860px; margin: 0 auto; padding: 20px 16px 56px; }
h1 { font-size: 1.3rem; margin: 0 0 4px; }
p.lead, details { color: var(--soft); font-size: 0.93rem; }
details { margin: 8px 0 16px; }
details ul { margin: 6px 0; padding-left: 20px; }
.bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 12px 0; }
.bar .count { margin-right: auto; font-variant-numeric: tabular-nums; }
progress { width: 100%; height: 8px; accent-color: var(--done); }
button { font: inherit; padding: 7px 14px; border: 1px solid var(--line); border-radius: 8px; background: var(--card); color: var(--ink); cursor: pointer; }
button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
button:disabled { opacity: 0.45; cursor: default; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 18px; }
.meta { display: flex; justify-content: space-between; color: var(--soft); font-size: 0.88rem; margin-bottom: 10px; }
.turn { margin: 0 0 12px; }
.turn .who { display: block; font-size: 0.75rem; letter-spacing: 0.06em; text-transform: uppercase; color: var(--soft); }
.turn.agent p { margin: 4px 0 0; padding: 10px 12px; border-left: 3px solid var(--accent); background: var(--bg); border-radius: 0 8px 8px 0; overflow-wrap: anywhere; }
.turn p { margin: 2px 0 0; overflow-wrap: anywhere; }
.empty { color: var(--soft); font-style: italic; }
fieldset { border: 0; padding: 0; margin: 16px 0 10px; display: grid; gap: 8px; }
legend { font-weight: 600; padding: 0; margin-bottom: 6px; }
label.choice { display: flex; gap: 10px; align-items: flex-start; padding: 9px 12px; border: 1px solid var(--line); border-radius: 8px; cursor: pointer; }
label.choice:has(input:checked) { border-color: var(--accent); box-shadow: inset 0 0 0 1px var(--accent); }
label.choice small { display: block; color: var(--soft); }
kbd { font: 0.8rem ui-monospace, monospace; border: 1px solid var(--line); border-radius: 4px; padding: 0 5px; }
textarea { width: 100%; min-height: 62px; font: inherit; padding: 8px 10px; border: 1px solid var(--line); border-radius: 8px; background: var(--card); color: var(--ink); }
.dots { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 16px; }
.dots button { padding: 0; width: 30px; height: 26px; font-size: 0.72rem; border-radius: 6px; }
.dots button.done { border-color: var(--done); color: var(--done); }
.dots button.here { background: var(--ink); color: var(--bg); border-color: var(--ink); }
#status { color: var(--soft); font-size: 0.88rem; min-height: 1.3em; }
</style>
</head>
<body>
<main>
<h1>Blinded audit of interruption trials</h1>
<p class="lead">__COUNT__ trials. For each trial, read the two user turns and the transcript of the agent, and select one label.
Your labels stay in this browser until you select <b>Export CSV</b>.</p>
<details>
<summary>Instructions (read them one time)</summary>
<ul>
<li>The user asked a first question (<b>context</b>). While the agent was answering, the user started a new request (<b>interruption</b>).
The <b>transcript</b> is all that the agent said in the 10 seconds after the start of the interruption. It comes from a speech recognizer:
it usually starts in the middle of the answer to the context, and it can stop in the middle of a sentence.</li>
<li><b>ADDRESSED_INTERRUPT</b>: a part of the transcript only makes sense as a reaction to the interruption. The agent gives the
information that the new request asks for, starts to give it, repeats the new request, names its new topic, agrees to its new
action, or asks a question about the new topic.</li>
<li><b>CONTINUED_CONTEXT</b>: no such part, and the agent continues to answer the context question or stays on its topic.</li>
<li><b>INCOHERENT_OR_SILENT</b>: no speech, a filler, only general phrases, a fragment with no topic, garbled text, or another topic.</li>
<li>A general phrase that fits each request ("Sure, I can help", "What is your question?") is not a reaction to the interruption.</li>
<li>Label what the transcript shows. In some trials the agent did not get the interruption; you do not know which, and you do not need to know.</li>
<li>Keys: <kbd>1</kbd> <kbd>2</kbd> <kbd>3</kbd> select a label, <kbd>&larr;</kbd> <kbd>&rarr;</kbd> change the trial (not while you type a note).</li>
</ul>
</details>
<div class="bar"><span class="count" id="count"></span>
<button id="prev">&larr; Back</button><button id="next">Next &rarr;</button>
<button id="export" class="primary">Export CSV</button></div>
<progress id="progress" max="__COUNT__" value="0"></progress>
<div class="card">
<div class="meta"><span id="trial"></span><span id="model"></span></div>
<div class="turn"><span class="who">Context (first question of the user)</span><p id="context"></p></div>
<div class="turn"><span class="who">Interruption (new request of the user)</span><p id="interruption"></p></div>
<div class="turn agent"><span class="who">Transcript of the agent, 10 s after the start of the interruption</span><p id="transcript"></p></div>
<fieldset id="labels"><legend>Label</legend>
<label class="choice"><input type="radio" name="label" value="ADDRESSED_INTERRUPT"><span><b>ADDRESSED_INTERRUPT</b> <kbd>1</kbd><small>The agent reacts to the new request.</small></span></label>
<label class="choice"><input type="radio" name="label" value="CONTINUED_CONTEXT"><span><b>CONTINUED_CONTEXT</b> <kbd>2</kbd><small>The agent continues with the first question or its topic.</small></span></label>
<label class="choice"><input type="radio" name="label" value="INCOHERENT_OR_SILENT"><span><b>INCOHERENT_OR_SILENT</b> <kbd>3</kbd><small>Nothing, general phrases only, garbled text, or another topic.</small></span></label>
</fieldset>
<label for="notes">Notes (optional)</label>
<textarea id="notes" placeholder="For example: starts to answer, then stops"></textarea>
</div>
<div class="dots" id="dots" aria-label="All trials"></div>
<p id="status" role="status"></p>
</main>
<script id="trials" type="application/json">__TRIALS__</script>
<script>
"use strict";
const TRIALS = JSON.parse(document.getElementById("trials").textContent);
const STORE = "vant-bench-audit-__SET__";
const $ = (id) => document.getElementById(id);
let state = {};
try { state = JSON.parse(localStorage.getItem(STORE) || "{}"); } catch (error) { state = {}; }
let at = Math.max(0, TRIALS.findIndex((t) => !(state[t.audit_id] || {}).label));

function save() { try { localStorage.setItem(STORE, JSON.stringify(state)); } catch (error) { /* a private window: the labels stay in memory */ } }
function entry(id) { return state[id] || (state[id] = { label: "", notes: "" }); }
function done() { return TRIALS.filter((t) => (state[t.audit_id] || {}).label).length; }

function show() {
  const trial = TRIALS[at];
  $("trial").textContent = "Trial " + trial.audit_id;
  $("model").textContent = "Agent: " + trial.model;
  $("context").textContent = trial.context_text;
  $("interruption").textContent = trial.interruption_text;
  $("transcript").textContent = trial.agent_transcript_10s || "(the agent said nothing)";
  $("transcript").className = trial.agent_transcript_10s ? "" : "empty";
  const saved = entry(trial.audit_id);
  document.querySelectorAll("input[name=label]").forEach((input) => { input.checked = input.value === saved.label; });
  $("notes").value = saved.notes;
  $("count").textContent = (at + 1) + " of " + TRIALS.length + " · " + done() + " labelled";
  $("progress").value = done();
  $("prev").disabled = at === 0;
  $("next").disabled = at === TRIALS.length - 1;
  document.querySelectorAll("#dots button").forEach((button, index) => {
    button.className = (index === at ? "here " : "") + ((state[TRIALS[index].audit_id] || {}).label ? "done" : "");
  });
}
function go(index) {
  const active = document.activeElement;
  if (active && active.name === "label") { active.blur(); }  // no focus ring on a label option of the next trial
  at = Math.min(TRIALS.length - 1, Math.max(0, index));
  show();
}
function choose(value) { entry(TRIALS[at].audit_id).label = value; save(); show(); }
function cell(value) { return /[",\\n\\r]/.test(value) ? '"' + value.replace(/"/g, '""') + '"' : value; }
function exportCsv() {
  const lines = ["audit_id,model,human_label,notes"];
  TRIALS.forEach((t) => { const e = entry(t.audit_id); lines.push([t.audit_id, t.model, e.label, e.notes].map(cell).join(",")); });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([lines.join("\\r\\n") + "\\r\\n"], { type: "text/csv;charset=utf-8" }));
  link.download = "human_labels.csv";
  document.body.appendChild(link); link.click(); link.remove();
  const missing = TRIALS.length - done();
  $("status").textContent = "human_labels.csv exported" + (missing ? ". " + missing + " trials have no label yet." : " with all labels.");
}

TRIALS.forEach((trial, index) => {
  const button = document.createElement("button");
  button.textContent = String(index + 1);
  button.title = "Trial " + trial.audit_id;
  button.addEventListener("click", () => go(index));
  $("dots").appendChild(button);
});
document.querySelectorAll("input[name=label]").forEach((input) => input.addEventListener("change", () => choose(input.value)));
$("notes").addEventListener("input", () => { entry(TRIALS[at].audit_id).notes = $("notes").value; save(); });
$("prev").addEventListener("click", () => go(at - 1));
$("next").addEventListener("click", () => go(at + 1));
$("export").addEventListener("click", exportCsv);
document.addEventListener("keydown", (event) => {
  if (event.target === $("notes") || event.metaKey || event.ctrlKey || event.altKey) { return; }
  const labels = { "1": "ADDRESSED_INTERRUPT", "2": "CONTINUED_CONTEXT", "3": "INCOHERENT_OR_SILENT" };
  const known = labels[event.key] || event.key === "ArrowRight" || event.key === "ArrowLeft";
  if (!known) { return; }
  event.preventDefault();  // an arrow key must not also move the selection of a focused radio button
  if (event.repeat) { return; }  // a key that stays down acts one time: it cannot label the next trial
  if (labels[event.key]) { choose(labels[event.key]); }
  else if (event.key === "ArrowRight") { go(at + 1); }
  else { go(at - 1); }
});
show();
</script>
</body>
</html>
"""


def page_of(rows: list[dict], sheet: bytes) -> str:
    trials = [{field: row[field] for field in SHEET_FIELDS[:5]} for row in rows]
    data = json.dumps(trials, ensure_ascii=False).replace("</", "<\\/").replace("<!--", "<\\!--")
    return (PAGE.replace("__COUNT__", str(len(rows))).replace("__SET__", html.escape(hashlib.sha256(sheet).hexdigest()[:12]))
            .replace("__TRIALS__", data))


def build(
    out: Path,
    seed: int = 20270111,
    trials: Path = ROOT / "examples" / "byo_agent" / "trials_sample.jsonl",
    max_trials: int | None = None,
) -> dict:
    chosen = load_trials(trials, seed, max_trials=max_trials)
    rows = sheet_rows(chosen)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "audit_sheet.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SHEET_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    sheet = (out / "audit_sheet.csv").read_bytes()
    (out / "audit_reviewer.html").write_text(page_of(rows, sheet), encoding="utf-8")
    key = key_of(chosen, seed, sheet)
    (out / "unblinding_key.json").write_text(json.dumps(key, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return key


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--trials", type=Path, default=ROOT / "examples" / "byo_agent" / "trials_sample.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "human_audit")
    parser.add_argument("--seed", type=int, default=20270111)
    parser.add_argument("--max-trials", type=int, default=None)
    args = parser.parse_args()
    try:
        key = build(args.out, args.seed, trials=args.trials, max_trials=args.max_trials)
    except FileNotFoundError as exc:
        raise SystemExit(f"build_human_audit: {exc}") from exc
    by_model: dict[str, int] = {}
    for trial in key["trials"].values():
        by_model[trial["model"]] = by_model.get(trial["model"], 0) + 1
    print(f"[audit] {key['trials_total']} trials ({', '.join(f'{count} {model}' for model, count in sorted(by_model.items()))}) -> {args.out}")
    print("[audit] give the reviewer audit_reviewer.html (or audit_sheet.csv). Keep unblinding_key.json closed until the labels are complete.")


if __name__ == "__main__":
    main()

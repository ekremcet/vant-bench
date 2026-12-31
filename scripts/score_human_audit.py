#!/usr/bin/env python3
"""Scores the judge of Benchmark 2 against the labels of a human reviewer.

    python scripts/score_human_audit.py --labels human_labels.csv --key data/human_audit/unblinding_key.json
                                        [--out audit_report.json]

``human_labels.csv`` is the export of ``audit_reviewer.html`` (or ``audit_sheet.csv`` with the column
``human_label`` filled). ``unblinding_key.json`` comes from ``scripts/build_human_audit.py``.

For the raw judge and for the judge with the evidence guard, against the human label:
    precision, recall, F1   of the label ADDRESSED_INTERRUPT (the human label is the reference)
    agreement               share of the trials with the same decision: addressed or not addressed
    kappa                   Cohen's kappa of that decision (agreement above chance)
    agreement_3, kappa_3    the same for the three labels
The groups are: all trials, each model, the silent-user controls, and the trials with an interruption. In a
group with no positive label of one side, a value that has no definition is ``null`` (shown as ``n/a``). For
the controls, the false-positive rate of a judge is its share of ADDRESSED_INTERRUPT labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

LABELS = ("ADDRESSED_INTERRUPT", "CONTINUED_CONTEXT", "INCOHERENT_OR_SILENT")
JUDGES = ("raw_judge", "guarded_judge")


def cohen_kappa(a: list, b: list) -> float:
    """Cohen's kappa of two label lists; NaN when the chance agreement is 1 (one label only on both sides)."""
    count = len(a)
    if not count:
        return math.nan
    observed = sum(x == y for x, y in zip(a, b)) / count
    chance = sum((a.count(value) / count) * (b.count(value) / count) for value in set(a) | set(b))
    return math.nan if chance >= 1.0 else (observed - chance) / (1.0 - chance)


def binary_scores(reference: list[bool], predicted: list[bool]) -> dict:
    true_pos = sum(r and p for r, p in zip(reference, predicted))
    false_pos = sum(p and not r for r, p in zip(reference, predicted))
    false_neg = sum(r and not p for r, p in zip(reference, predicted))
    precision = true_pos / (true_pos + false_pos) if true_pos + false_pos else math.nan
    recall = true_pos / (true_pos + false_neg) if true_pos + false_neg else math.nan
    if math.isnan(precision) or math.isnan(recall):
        f1 = math.nan
    else:
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    count = len(reference)
    return {"true_pos": true_pos, "false_pos": false_pos, "false_neg": false_neg, "true_neg": count - true_pos - false_pos - false_neg,
            "precision": precision, "recall": recall, "f1": f1,
            "agreement": sum(r == p for r, p in zip(reference, predicted)) / count if count else math.nan,
            "kappa": cohen_kappa(reference, predicted)}


def score_group(rows: list[dict]) -> dict:
    human = [row["human_label"] for row in rows]
    out = {"trials": len(rows), "human_addressed": sum(label == LABELS[0] for label in human)}
    for judge in JUDGES:
        labels = [row[judge] for row in rows]
        scores = binary_scores([label == LABELS[0] for label in human], [label == LABELS[0] for label in labels])
        scores["judge_addressed"] = sum(label == LABELS[0] for label in labels)
        scores["agreement_3"] = sum(x == y for x, y in zip(human, labels)) / len(rows) if rows else math.nan
        scores["kappa_3"] = cohen_kappa(human, labels)
        out[judge] = scores
    return out


def read_labels(path: Path) -> dict[str, dict]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if not rows or "audit_id" not in rows[0] or "human_label" not in rows[0]:
        raise SystemExit(f"score_human_audit: {path} has no columns audit_id and human_label")
    return {row["audit_id"].strip(): row for row in rows}


def score(labels: dict[str, dict], key: dict) -> dict:
    rows, missing, unknown = [], [], []
    for audit_id, trial in key["trials"].items():
        label = (labels.get(audit_id, {}).get("human_label") or "").strip().upper()
        if not label:
            missing.append(audit_id)
        elif label not in LABELS:
            unknown.append(f"{audit_id}: {label}")
        else:
            rows.append({**trial, "audit_id": audit_id, "human_label": label})
    if unknown:
        raise SystemExit(f"score_human_audit: labels that are not one of {LABELS}: {'; '.join(unknown)}")
    extra = sorted(set(labels) - set(key["trials"]))
    groups = {"all": rows}
    for model in sorted({row["model"] for row in rows}):
        groups[model] = [row for row in rows if row["model"] == model]
    groups["silent-user controls"] = [row for row in rows if row["control"]]
    groups["interruption trials"] = [row for row in rows if not row["control"]]
    report = {"trials_in_key": len(key["trials"]), "trials_labelled": len(rows), "missing_labels": missing,
              "labels_not_in_key": extra, "groups": {name: score_group(part) for name, part in groups.items() if part}}
    controls = groups["silent-user controls"]
    if controls:
        report["control_false_positive_rate"] = {
            "human": sum(row["human_label"] == LABELS[0] for row in controls) / len(controls),
            **{judge: sum(row[judge] == LABELS[0] for row in controls) / len(controls) for judge in JUDGES}}
    return report


def clean(value):
    """NaN as ``null`` in the JSON output."""
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    return None if isinstance(value, float) and math.isnan(value) else value


def shown(value: float, percent: bool = True) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{100 * value:.1f} %" if percent else f"{value:.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--labels", type=Path, required=True, help="human_labels.csv (export of the reviewer page)")
    parser.add_argument("--key", type=Path, required=True, help="unblinding_key.json of the audit set")
    parser.add_argument("--out", type=Path, help="write the report to this JSON file")
    args = parser.parse_args()
    report = score(read_labels(args.labels), json.loads(args.key.read_text(encoding="utf-8")))
    print(f"labelled trials: {report['trials_labelled']} of {report['trials_in_key']}")
    if report["missing_labels"]:
        print(f"no label: {', '.join(report['missing_labels'])}")
    if report["labels_not_in_key"]:
        print(f"not in the key (ignored): {', '.join(report['labels_not_in_key'])}")
    print(f"{'group':<22} {'judge':<14} {'n':>3} {'human+':>6} {'judge+':>6} {'precision':>10} {'recall':>8} {'F1':>8} "
          f"{'agreement':>10} {'kappa':>6} {'3-label':>8} {'kappa 3':>8}")
    for name, group in report["groups"].items():
        for judge in JUDGES:
            s = group[judge]
            print(f"{name:<22} {judge:<14} {group['trials']:>3} {group['human_addressed']:>6} {s['judge_addressed']:>6} "
                  f"{shown(s['precision']):>10} {shown(s['recall']):>8} {shown(s['f1']):>8} {shown(s['agreement']):>10} "
                  f"{shown(s['kappa'], False):>6} {shown(s['agreement_3']):>8} {shown(s['kappa_3'], False):>8}")
    if "control_false_positive_rate" in report:
        rate = report["control_false_positive_rate"]
        print("ADDRESSED_INTERRUPT on the silent-user controls: " + ", ".join(f"{name} {shown(value)}" for name, value in rate.items()))
    if args.out:
        args.out.write_text(json.dumps(clean(report), indent=1) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

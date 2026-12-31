#!/usr/bin/env python3
"""Joins the ``summary.json`` files of all runs into the tables of the repository.

    python3 -m harness.analysis.collect RUNS_DIR [RUNS_DIR ...] --out OUT_DIR

Output (text only):
    uplink_arms.csv     one row for each run and uplink arm (all fields of ``metrics.py``)
    downlink_utts.csv   one row for each run, downlink arm, playout policy, and utterance
    runs.csv            one row for each run: cell, probe result, failed arms, load
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    uplink, downlink, runs, errors = [], [], [], []
    for root in args.runs:
        for path in sorted(root.rglob("summary.json")):
            data = json.loads(path.read_text())
            meta = data["meta"]
            run = {k: meta[k] for k in ("set", "run", "mode", "topology", "rtt_ms", "profile", "seed", "seconds")}
            run["failed_arms"] = " ".join(meta["failed_arms"])
            run["loadavg_start"] = meta["loadavg_start"][0]
            run["loadavg_end"] = meta["loadavg_end"][0]
            for key, value in (data.get("probe") or {}).items():
                run[f"probe_{key}"] = value
            runs.append(run)
            for row in data["rows"]:
                if "error" in row:
                    errors.append(row)
                elif row["mode"] == "uplink":
                    uplink.append(row)
                else:
                    downlink.append(row)
    write_csv(args.out / "uplink_arms.csv", uplink)
    write_csv(args.out / "downlink_utts.csv", downlink)
    write_csv(args.out / "runs.csv", runs)
    (args.out / "errors.json").write_text(json.dumps(errors, indent=1))
    print(f"[collect] {len(runs)} runs, {len(uplink)} uplink rows, {len(downlink)} downlink rows, {len(errors)} errors")


if __name__ == "__main__":
    main()

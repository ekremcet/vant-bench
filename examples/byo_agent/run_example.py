#!/usr/bin/env python3
"""Bring your own agent, end to end: no model download, no API key, about 5 seconds.

    python examples/byo_agent/run_example.py

Step 1 runs a tool-call model that is a Python class. Step 2 runs the same model behind an
OpenAI-compatible HTTP server (a local stub). Step 3 runs a judge with the lexical evidence guard.
Each step is one ``vant-bench scenario run`` command; the script prints it. The exit code is 0
when all steps ran and the two tool-call paths give the same scores.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # the checkout, if the package is not installed

from examples.byo_agent import stub_server  # noqa: E402


def run(label: str, arguments: list[str], out: Path, env: dict | None = None) -> dict:
    command = [sys.executable, "-m", "vant_bench.cli", "scenario", "run", *arguments, "--out", str(out), "--json"]
    print(f"\n[{label}] vant-bench scenario run {' '.join(arguments)}")
    done = subprocess.run(command, cwd=ROOT, env={**os.environ, **(env or {})}, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        sys.exit(f"[{label}] FAILED with exit code {done.returncode}:\n{done.stdout}\n{done.stderr}")
    result = json.loads(done.stdout)["results"][0]
    file = out / result["scenario"] / "result.json"
    print(f"[{label}] status: {result['status']}; result file: {os.path.relpath(file)}")
    return result["measured"]


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "out" / "byo_agent"

    direct = run("1 python class", ["cascaded-burst-synthetic", "--tool-adapter",
                                    "examples.byo_agent.my_agent:RuleToolCaller"], out / "python")
    for loss in ("loss_0pct", "loss_10pct", "loss_30pct"):
        print(f"    {loss:<11} WER {100 * direct[f'{loss}.wer']:5.1f} %   critical tokens "
              f"{direct[f'{loss}.critical_tokens_hit']}/{direct[f'{loss}.critical_tokens']}   exact tool calls "
              f"{direct[f'{loss}.exact_tool_calls']}/{direct[f'{loss}.clips']}   tool names {direct[f'{loss}.tool_names']}/{direct[f'{loss}.clips']}")

    server, url = stub_server.start()
    try:
        http = run("2 HTTP server", ["cascaded-burst-synthetic", "--tool-adapter",
                                     "vant_bench.adapters.openai_http:OpenAIHTTPToolCallAdapter"], out / "http",
                   env={"OPENAI_BASE_URL": url, "OPENAI_API_KEY": "none"})
    finally:
        server.shutdown()
    same = http == direct
    print(f"    the HTTP path gives {'the same scores as' if same else 'OTHER scores than'} the Python class")

    judge = run("3 judge + guard", ["fullduplex-guard-sample", "--judge", "examples.byo_agent.my_agent:KeywordJudge"],
                out / "judge")
    for group in ("control", "interruption"):
        print(f"    {group:<13} trials {judge[f'toy-agent.{group}.count']:>2}   raw judge "
              f"{100 * judge[f'toy-agent.{group}.addressed_raw']:5.1f} %   with the guard "
              f"{100 * judge[f'toy-agent.{group}.addressed_guarded']:5.1f} %")

    print("\n" + ("OK: all three steps ran." if same else "FAILED: the two tool-call paths differ."))
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())

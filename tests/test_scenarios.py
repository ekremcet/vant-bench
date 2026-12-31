"""Scenario spec files, the ``scenario`` command, the worked example of an own agent, and the agent runbook."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from unittest import mock

import pytest

from vant_bench import scenarios

ROOT = Path(__file__).resolve().parents[1]
SPECS = sorted((ROOT / "scenarios").glob("*.yaml"))
NAMES = [path.stem for path in SPECS]
# Snapshot the process environment before other test modules mutate env defaults.
CLEAN_ENV = dict(os.environ)


def cli(*args: str, env: dict | None = None, cwd: Path = ROOT) -> subprocess.CompletedProcess:
    full = {**CLEAN_ENV, "PYTHONPATH": str(ROOT), "NO_COLOR": "1", **(env or {})}
    return subprocess.run([sys.executable, "-m", "vant_bench.cli", *args], cwd=cwd, env=full, capture_output=True,
                          text=True, check=False)


def runnable(path: Path) -> bool:
    spec = scenarios.load_spec(path)
    traces = CLEAN_ENV.get(scenarios.TRACES_ENV)
    with mock.patch.dict(os.environ, CLEAN_ENV, clear=True):
        return not any(scenarios.missing_requirement(item, traces) for item in spec.get("requires", []))


def test_there_are_scenarios_and_each_spec_is_valid():
    assert len(SPECS) >= 12
    for path in SPECS:
        assert scenarios.validate_spec(path, scenarios.load_spec(path)) == [], path.name


def test_each_requirement_of_the_schema_has_a_check():
    schema = json.loads((ROOT / "scenarios" / "schema.json").read_text())
    for name in schema["properties"]["requires"]["items"]["enum"]:
        reason = scenarios.missing_requirement(name, None)
        assert reason is None or "unknown requirement" not in reason, name
    assert set(schema["properties"]["kind"]["enum"]) == set(scenarios.KINDS)


def test_quickstart_scenarios_need_nothing_but_the_package():
    quick = [path for path in SPECS if "quickstart" in (scenarios.load_spec(path).get("tags") or [])]
    assert len(quick) >= 5
    for path in quick:
        assert not scenarios.load_spec(path).get("requires"), path.name


@pytest.mark.parametrize("name", NAMES)
def test_scenario_gives_its_expected_values(name: str, tmp_path: Path):
    path = ROOT / "scenarios" / f"{name}.yaml"
    if not runnable(path):
        done = cli("scenario", "run", name, "--out", str(tmp_path), "--json")
        assert done.returncode == scenarios.EXIT_MISSING, done.stdout + done.stderr
        pytest.skip(json.loads(done.stdout)["results"][0]["message"])
    done = cli("scenario", "run", name, "--out", str(tmp_path), "--json")
    report = json.loads(done.stdout)
    assert done.returncode == 0 and report["results"][0]["status"] == "pass", json.dumps(report, indent=1)
    written = json.loads((tmp_path / name / "result.json").read_text())
    assert written["checks"] and all(row["ok"] for row in written["checks"])
    assert (tmp_path / name / "stdout.txt").is_file()


def test_exit_codes(tmp_path: Path):
    spec = (ROOT / "scenarios" / "trace-synthetic.yaml").read_text()
    wrong = tmp_path / "wrong-value.yaml"
    wrong.write_text(spec.replace("name: trace-synthetic", "name: wrong-value").replace('"frames": 4800', '"frames": 4801'))
    done = cli("scenario", "run", str(wrong), "--out", str(tmp_path / "out"))
    assert done.returncode == scenarios.EXIT_FAIL and "DIFF frames: expected 4801, measured 4800" in done.stdout

    invalid = tmp_path / "not-valid.yaml"
    invalid.write_text(spec.replace("name: trace-synthetic", "name: not-valid").replace("kind: trace", "kind: nothing"))
    done = cli("scenario", "run", str(invalid), "--out", str(tmp_path / "out"))
    assert done.returncode == scenarios.EXIT_USAGE and "INVALID" in done.stdout
    assert cli("scenario", "validate", str(invalid)).returncode == scenarios.EXIT_FAIL

    missing = cli("scenario", "run", "trace-archive-v1", "--out", str(tmp_path / "out"), env={scenarios.TRACES_ENV: ""})
    assert missing.returncode == scenarios.EXIT_MISSING and "SKIPPED" in missing.stdout

    unknown = cli("scenario", "run", "no-such-scenario")
    assert unknown.returncode != 0 and "Known scenarios" in unknown.stderr
    assert cli("scenario", "run").returncode != 0


def test_list_show_validate():
    listed = json.loads(cli("scenario", "list", "--json").stdout)
    assert [row["name"] for row in listed] == NAMES
    assert all(row["expected_values"] >= 3 for row in listed)
    shown = cli("scenario", "show", "steering-composite")
    assert shown.returncode == 0 and "vant-bench steer-sim --sessions 16 --seed 0 --json --scenario composite_120s" in shown.stdout
    done = cli("scenario", "validate")
    assert done.returncode == 0 and f"{len(NAMES)} of {len(NAMES)} spec files are valid" in done.stdout


def test_scenarios_run_from_another_working_directory(tmp_path: Path):
    done = cli("scenario", "run", "byo-toolcall-example", "--out", str(tmp_path / "out"), cwd=tmp_path,
               env={"VANT_BENCH_ROOT": str(ROOT)})
    assert done.returncode == 0, done.stdout + done.stderr


def test_own_adapter_is_measured_and_not_checked(tmp_path: Path):
    done = cli("scenario", "run", "cascaded-burst-synthetic", "--tool-adapter",
               "examples.byo_agent.my_agent:RuleToolCaller", "--out", str(tmp_path), "--json")
    result = json.loads(done.stdout)["results"][0]
    assert done.returncode == 0 and result["status"] == "measured" and result["checks"] == []
    assert result["overridden"] == ["tool_adapter"] and result["measured"]["loss_0pct.tool_names"] == 16

    done = cli("scenario", "run", "fullduplex-guard-sample", "--judge", "examples.byo_agent.my_agent:KeywordJudge",
               "--out", str(tmp_path), "--json")
    measured = json.loads(done.stdout)["results"][0]["measured"]
    assert measured["toy-agent.control.addressed_raw"] > 0.5 and measured["toy-agent.control.addressed_guarded"] == 0.0

    done = cli("scenario", "run", "steering-composite", "--policy",
               "examples.custom_steering_policy:LatencyFirstSteeringPolicy", "--out", str(tmp_path), "--json")
    measured = json.loads(done.stdout)["results"][0]["measured"]
    assert "examples.custom_steering_policy:LatencyFirstSteeringPolicy.regime_acc" in measured


def test_an_option_for_an_own_model_changes_the_scenarios_of_its_kind_only(tmp_path: Path):
    done = cli("scenario", "run", "trace-synthetic", "cascaded-burst-synthetic", "--policy",
               "examples.custom_steering_policy:LatencyFirstSteeringPolicy", "--out", str(tmp_path), "--json")
    assert [result["status"] for result in json.loads(done.stdout)["results"]] == ["pass", "pass"]


def test_custom_trajectory_of_steer_sim():
    done = cli("steer-sim", "--trajectory", "short_outage=clean:20,burst_loss:10,clean:20", "--sessions", "5", "--json",
               "--policy", "steering_casc_multicodec")
    rows = json.loads(done.stdout)
    assert done.returncode == 0 and rows[0]["scenario"] == "short_outage" and rows[0]["duration_s"] == 50
    assert cli("steer-sim", "--trajectory", "composite_120s=clean:5").returncode != 0
    assert cli("steer-sim", "--trajectory", "x=fog:5").returncode != 0


def test_worked_example_of_an_own_agent(tmp_path: Path):
    done = subprocess.run([sys.executable, str(ROOT / "examples/byo_agent/run_example.py"), str(tmp_path)], cwd=tmp_path,
                          env={**CLEAN_ENV, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "the HTTP path gives the same scores as the Python class" in done.stdout
    assert "OK: all three steps ran." in done.stdout


def test_missing_transcripts_file_gives_a_plain_message(tmp_path: Path):
    done = cli("score-fullduplex", "--transcripts", str(tmp_path / "missing.jsonl"), "--guard")
    assert done.returncode != 0 and "Traceback" not in done.stderr


def test_runbook_has_the_scenario_table_and_the_docs_copy_is_equal():
    runbook = (ROOT / "AGENTS.md").read_text()
    table = cli("scenario", "list", "--markdown").stdout.strip()
    assert table in runbook, "AGENTS.md: update the table with `vant-bench scenario list --markdown`"
    assert (ROOT / "docs" / "agents.md").read_text() == runbook, "run `make sync-docs` (docs/agents.md is a copy of AGENTS.md)"
    for name in NAMES:
        assert f"`{name}`" in runbook

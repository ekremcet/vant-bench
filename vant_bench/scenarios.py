"""Named benchmark scenarios: a fixed config, a seed, and an expected output that a command checks.

    vant-bench scenario list                  all scenarios of ``scenarios/*.yaml``
    vant-bench scenario show NAME             the config, the equivalent command, and the expected values
    vant-bench scenario validate [NAME ...]   check the spec files against ``scenarios/schema.json``
    vant-bench scenario run NAME [...]        run, write ``result.json``, and compare with the expected values

A scenario file is YAML. Its ``kind`` selects one command of this package; ``config`` and ``seed``
give the arguments; ``expected`` gives the key values of the output. A new scenario is one new file.

Exit codes of ``scenario run``: 0 = all checks passed, 1 = a check failed or the command failed,
2 = wrong usage or a spec file that is not valid, 3 = nothing failed, and one scenario or more did
not run because a requirement is missing on this machine.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import __version__
from .paths import repo_root

EXIT_PASS, EXIT_FAIL, EXIT_USAGE, EXIT_MISSING = 0, 1, 2, 3
DEFAULT_TOL = 1e-6
TRACES_ENV = "VANT_BENCH_TRACES"
KINDS = ("smoke", "trace", "cascaded", "fullduplex", "multiturn", "steering", "interruption", "codec")
OVERRIDE_KIND = {"tool_adapter": "cascaded", "judge": "fullduplex", "policy": "steering", "vad_adapter": "interruption"}


# ------------------------------------------------------------------------------------------------------- spec files
def scenario_dir() -> Path:
    """The directory of the spec files: ``VANT_BENCH_SCENARIOS``, or ``scenarios/`` of the checkout."""
    if os.environ.get("VANT_BENCH_SCENARIOS"):
        return Path(os.environ["VANT_BENCH_SCENARIOS"])
    root = repo_root()
    if root is None:
        raise SystemExit("vant-bench scenario: the directory scenarios/ is in the checkout of the repository. "
                         "Run the command in the checkout, or set VANT_BENCH_ROOT.")
    return root / "scenarios"


def _yaml():
    try:
        import yaml
    except ImportError as problem:  # the core commands run without it
        raise SystemExit("vant-bench scenario: needs PyYAML and jsonschema. Install the package "
                         "(`uv sync` or `pip install -e .`), or add `--with pyyaml --with jsonschema` to `uv run`.") from problem
    return yaml


def spec_path(name_or_path: str) -> Path:
    path = Path(name_or_path)
    if path.suffix in (".yaml", ".yml") and path.is_file():
        return path
    path = scenario_dir() / f"{name_or_path}.yaml"
    if not path.is_file():
        known = ", ".join(sorted(p.stem for p in scenario_dir().glob("*.yaml")))
        raise SystemExit(f"vant-bench scenario: no scenario {name_or_path!r}. Known scenarios: {known}")
    return path


def load_spec(path: Path) -> dict:
    spec = _yaml().safe_load(path.read_text())
    if not isinstance(spec, dict):
        raise SystemExit(f"vant-bench scenario: {path} is not a YAML mapping")
    return spec


def all_specs() -> list[tuple[Path, dict]]:
    return [(path, load_spec(path)) for path in sorted(scenario_dir().glob("*.yaml"))]


def validate_spec(path: Path, spec: dict) -> list[str]:
    """Problems of one spec file (an empty list = valid)."""
    try:
        import jsonschema
    except ImportError as problem:
        raise SystemExit("vant-bench scenario: needs jsonschema (`uv sync` or `pip install -e .`)") from problem
    schema = json.loads((scenario_dir() / "schema.json").read_text())
    validator = jsonschema.Draft202012Validator(schema)
    problems = [f"{'/'.join(str(part) for part in error.absolute_path) or '(top level)'}: {error.message}"
                for error in sorted(validator.iter_errors(spec), key=lambda e: list(e.absolute_path))]
    if not problems and spec["name"] != path.stem:
        problems.append(f"name: {spec['name']!r} is not the file name {path.stem!r}")
    return problems


# ----------------------------------------------------------------------------------------------------- requirements
def opus_library() -> Path:
    from .paths import find_opus_lib

    return find_opus_lib()


def missing_requirement(name: str, traces: str | None) -> str | None:
    """Why the requirement ``name`` is not met on this machine, with the fix; ``None`` if it is met."""
    if name == "libopus":
        if not opus_library().is_file():
            return ("libopus 1.6.1 is not built. Run `sh scripts/build_opus.sh` (needs cmake and a C compiler, "
                    "about 2 minutes), or use the Docker image (`docker/Dockerfile.eval`), which has it.")
    elif name in ("pystoi", "scipy", "soundfile"):
        if importlib.util.find_spec(name) is None:
            return f"the Python package {name} is not installed. Run `uv sync --extra dev` or `pip install -e \".[dev]\"`."
    elif name == "trace-archive":
        if not traces:
            return (f"no trace archive. Run `vant-bench download --what traces --out data`, then pass "
                    f"`--traces data/vant-bench-traces-v1.0` or set {TRACES_ENV}.")
        if not (Path(traces) / "MANIFEST.json").is_file():
            return f"{traces} has no MANIFEST.json: it is not an unpacked trace archive."
    elif name == "linux-netem":
        if not sys.platform.startswith("linux") or os.geteuid() != 0 or shutil.which("tc") is None:
            return ("needs Linux with root rights and `tc` (network namespaces and netem). Use a Linux host, or "
                    "`docker run --privileged` with the image of docker/Dockerfile.harness.")
    else:
        return f"unknown requirement {name!r}"
    return None


# ------------------------------------------------------------------------------------------------ kinds -> commands
def _percent_key(loss: float) -> str:
    return f"loss_{100 * float(loss):g}pct"


def build_command(spec: dict, work: Path, overrides: dict) -> list[str]:
    """The arguments of ``vant-bench`` for one scenario. ``work`` is the output directory of the scenario."""
    kind, config, seed = spec["kind"], spec.get("config") or {}, int(spec.get("seed", 0))
    if kind == "smoke":
        return ["smoke", "--json"]
    if kind == "trace":
        if config.get("source", "synthetic") == "synthetic":
            return ["validate-trace", str(work / "traces"), "--json"]
        command = ["validate-trace", str(overrides.get("traces") or f"${TRACES_ENV}"), "--json"]
        return command + (["--max-runs", str(config["max_runs"])] if config.get("max_runs") else [])
    if kind == "cascaded":
        command = ["score-cascaded", "--loss", *[f"{float(loss):g}" for loss in config["loss"]],
                   "--burst-ms", f"{float(config.get('burst_ms', 240.0)):g}", "--clips", str(config.get("clips", 40)),
                   "--seed", str(seed), "--out", str(work / "scores.json")]
        tool = overrides.get("tool_adapter") or config.get("tool_adapter")
        return command + (["--tool-adapter", tool] if tool else [])
    if kind == "fullduplex":
        transcripts = str((repo_root() or Path.cwd()) / config["transcripts"])
        command = ["score-fullduplex", "--transcripts", transcripts, "--json", "--out", str(work / "scored.jsonl")]
        judge = overrides.get("judge") or config.get("judge")
        return command + (["--judge", judge] if judge else []) + (["--guard"] if config.get("guard", True) else [])
    if kind == "steering":
        sessions = int(config.get("sessions", config.get("clips", 16)))
        command = ["steer-sim", "--sessions", str(sessions), "--seed", str(seed), "--json"]
        if config.get("segments"):
            body = ",".join(f"{segment['regime']}:{segment['seconds']}" for segment in config["segments"])
            command += ["--trajectory", f"{config['trajectory']}={body}"]
        else:
            command += ["--scenario", config["trajectory"]]
        for policy in list(config["policies"]) + list(overrides.get("policy") or []):
            command += ["--policy", policy]
        return command
    if kind == "codec":
        command = ["eval-codec", "--modes", *config["modes"], "--regimes", *config["regimes"],
                   "--duration", f"{float(config.get('duration', 6.0)):g}", "--seed", str(seed), "--json"]
        return command + ([] if config.get("perceptual", True) else ["--no-perceptual"])
    if kind == "multiturn":
        return ["score-multiturn", "--script", config["script"], "--loss", *[f"{float(loss):g}" for loss in config["loss"]],
                "--burst-ms", f"{float(config.get('burst_ms', 240.0)):g}", "--sessions", str(config.get("sessions", 40)),
                "--seed", str(seed), "--json"]
    if kind == "interruption":
        vad = overrides.get("vad_adapter") or config.get("vad_adapter", "energy")
        return ["score-interruption", "--simulate", "--vad-adapter", str(vad),
                "--silence-ms", str(int(config.get("silence_ms", 300))),
                "--blackout-ms", str(int(config.get("blackout_ms", 360))),
                "--seed", str(seed), "--json"]
    raise SystemExit(f"vant-bench scenario: unknown kind {kind!r}")


def _json_of(stdout: str):
    """The JSON document at the end of the output of a command."""
    for opener in ("{", "["):
        for match in re.finditer(r"^\%s" % opener, stdout, flags=re.MULTILINE):
            try:
                return json.loads(stdout[match.start():])
            except json.JSONDecodeError:
                continue
    raise ValueError("the command printed no JSON document")


def measure(spec: dict, work: Path, stdout: str) -> dict:
    """The key values of the output of one scenario, as a flat mapping ``key -> value``."""
    kind, out = spec["kind"], {}
    if kind == "smoke":
        report = _json_of(stdout)
        out.update(steps_passed=report["passed"], steps_total=report["total"])
        out.update({f"step.{step['step'].replace(' ', '_')}": bool(step["ok"]) for step in report["steps"]})
    elif kind == "trace":
        report = _json_of(stdout)
        out.update(valid=bool(report["ok"]), runs=report["runs"], trace_files=report["traces"], frames=report["frames"],
                   arms_in_largest_run=report["arms_in_largest_run"], errors=len(report["errors"]),
                   warnings=len(report["warnings"]))
    elif kind == "cascaded":
        for loss, row in zip((spec.get("config") or {})["loss"], json.loads((work / "scores.json").read_text()), strict=True):
            key = _percent_key(loss)
            out[f"{key}.clips"] = row["clips"]
            out[f"{key}.lost_frames"] = round(row["lost_frames"], 4)
            out[f"{key}.wer"] = round(row["wer"], 4)
            out[f"{key}.critical_tokens_hit"] = row["critical_hit"]
            out[f"{key}.critical_tokens"] = row["critical_tokens"]
            out[f"{key}.exact_tool_calls"] = row["tool_call_exact"]
            out[f"{key}.tool_names"] = row["tool_name_exact"]
    elif kind == "fullduplex":
        report = _json_of(stdout)
        out["trials"] = report["trials"]
        for group in report["groups"]:
            key = f"{group['model']}.{group['trials']}"
            out[f"{key}.count"] = group["count"]
            out[f"{key}.addressed_raw"] = group["addressed_raw"]
            if group["addressed_guarded"] is not None:
                out[f"{key}.addressed_guarded"] = group["addressed_guarded"]
            out[f"{key}.lexical"] = group["lexical"]
    elif kind == "steering":
        rows = _json_of(stdout)
        out["sessions"], out["duration_s"] = rows[0]["sessions"], rows[0]["duration_s"]
        for row in rows:
            for field in ("regime_acc", "conv_latency_s", "switches_per_session", "wire_kbps",
                          "unrecovered_loss", "in_240ms_budget"):
                if row.get(field) is not None:
                    out[f"{row['policy']}.{field}"] = row[field]
    elif kind == "codec":
        report = _json_of(stdout)
        out["opus_version"] = report["opus_version"]
        for row in report["rows"]:
            key = f"{row['mode']}.{row['regime']}"
            for field in ("transport_kbps", "lost_frac", "repaired_frac", "concealed_frac", "stoi", "si_sdr_db"):
                if row[field] is not None:
                    out[f"{key}.{field}"] = round(float(row[field]), 4)
    elif kind == "interruption":
        report = _json_of(stdout)
        for field in ("vad", "clean_premature_eot", "degraded_premature_eot", "silent_false_bargein"):
            if field in report:
                out[field] = report[field]
    elif kind == "multiturn":
        for row in _json_of(stdout):
            key = _percent_key(row["loss"])
            out[f"{key}.sessions"] = row["sessions"]
            out[f"{key}.lost_frames"] = row["lost_frames"]
            for index, value in enumerate(row["turn_exact"], start=1):
                out[f"{key}.turn{index}_exact"] = value
            out[f"{key}.session_exact"] = row["session_exact"]
            out[f"{key}.own_errors"] = row["own_errors"]
            out[f"{key}.carried_errors"] = row["carried_errors"]
            out[f"{key}.tool_names"] = row["tool_names"]
    return out


def check(expected: dict, measured: dict) -> list[dict]:
    rows = []
    for key, want in expected.items():
        tol = None
        if isinstance(want, dict):
            want, tol = want["value"], want.get("tol")
        have = measured.get(key)
        if isinstance(want, bool) or isinstance(want, str) or want is None or have is None or isinstance(have, (bool, str)):
            ok = key in measured and have == want and type(have) is type(want)
        else:
            tol = DEFAULT_TOL if tol is None else tol
            ok = abs(float(have) - float(want)) <= float(tol) + 1e-12
        rows.append({"key": key, "expected": want, "tol": tol, "measured": have, "ok": bool(ok)})
    return rows


# -------------------------------------------------------------------------------------------------------------- run
def display_command(command: list[str]) -> str:
    root = str(repo_root() or "")
    parts = [part[len(root) + 1:] if root and part.startswith(root + os.sep) else part for part in command]
    return "vant-bench " + " ".join(part if part.startswith("$") else shlex.quote(part) for part in parts)


def run_scenario(path: Path, out_dir: Path, overrides: dict) -> dict:
    """Run one scenario and return its result (also written to ``<out_dir>/<name>/result.json``)."""
    spec = load_spec(path)
    problems = validate_spec(path, spec)
    # An option for your own model applies to the scenarios of its kind only; the other scenarios are checked as usual.
    overrides = {key: value for key, value in overrides.items()
                 if key == "traces" or OVERRIDE_KIND[key] == spec.get("kind")}
    name = spec.get("name", path.stem) if isinstance(spec.get("name"), str) else path.stem
    work = (out_dir / name).resolve()
    work.mkdir(parents=True, exist_ok=True)
    result = {"scenario": name, "kind": spec.get("kind"), "status": "error", "exit_code": EXIT_USAGE,
              "version": __version__, "seed": spec.get("seed"), "spec": str(path), "command": None, "seconds": 0.0,
              "overridden": sorted(key for key, value in overrides.items() if value and key != "traces"),
              "missing_requirements": [], "measured": {}, "checks": [], "message": ""}

    def finish(status: str, code: int, message: str = "") -> dict:
        result.update(status=status, exit_code=code, message=message)
        (work / "result.json").write_text(json.dumps(result, indent=1) + "\n")
        return result

    if problems:
        return finish("invalid", EXIT_USAGE, "the spec file is not valid: " + "; ".join(problems))
    config = spec.get("config") or {}
    traces = overrides.get("traces") or os.environ.get(TRACES_ENV)
    missing = [reason for reason in (missing_requirement(item, traces) for item in spec.get("requires", [])) if reason]
    if missing:
        result["missing_requirements"] = missing
        return finish("skipped", EXIT_MISSING, "a requirement is missing: " + " ".join(missing))

    started = time.perf_counter()
    if spec["kind"] == "trace" and config.get("source", "synthetic") == "synthetic":
        from . import synthetic

        shutil.rmtree(work / "traces", ignore_errors=True)
        synthetic.make_archive(work / "traces", seed=int(spec.get("seed", 0)))
    command = build_command(spec, work, {**overrides, "traces": traces})
    result["command"] = display_command(command)
    root = repo_root()
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "NO_COLOR": "1"}
    if root is not None:  # the examples and the code of the paper are importable from each working directory
        env["VANT_BENCH_ROOT"] = str(root)
        env["PYTHONPATH"] = os.pathsep.join(part for part in (str(root), env.get("PYTHONPATH", "")) if part)
    done = subprocess.run([sys.executable, "-m", "vant_bench.cli", *command], capture_output=True, text=True,
                          env=env, check=False)
    result["seconds"] = round(time.perf_counter() - started, 2)
    (work / "stdout.txt").write_text(done.stdout)
    (work / "stderr.txt").write_text(done.stderr)
    if done.returncode != 0:
        tail = (done.stderr.strip() or done.stdout.strip()).splitlines()[-1:] or ["no output"]
        return finish("error", EXIT_FAIL, f"the command ended with exit code {done.returncode}: {tail[0]}")
    try:
        result["measured"] = measure(spec, work, done.stdout)
    except (ValueError, KeyError, OSError) as problem:
        return finish("error", EXIT_FAIL, f"the output of the command has no key values: {problem}")
    if result["overridden"]:
        return finish("measured", EXIT_PASS, "your adapter or policy ran. The expected values are for the config of the "
                                             "spec file, so they are not checked.")
    result["checks"] = check(spec["expected"], result["measured"])
    failed = [row for row in result["checks"] if not row["ok"]]
    if failed:
        return finish("fail", EXIT_FAIL, f"{len(failed)} of {len(result['checks'])} expected values differ")
    return finish("pass", EXIT_PASS, f"{len(result['checks'])} of {len(result['checks'])} expected values match")


def write_expected(path: Path, measured: dict) -> None:
    """Replace the ``expected:`` block of a spec file (the last block of the file) with the measured values."""
    text = path.read_text()
    head = text.split("\nexpected:", 1)[0].rstrip("\n")
    lines = [f"  {json.dumps(key)}: {json.dumps(value)}" for key, value in measured.items()]
    path.write_text(head + "\nexpected:\n" + "\n".join(lines) + "\n")


# --------------------------------------------------------------------------------------------------------- commands
def _select(args: argparse.Namespace) -> list[Path]:
    paths = [spec_path(name) for name in args.names]
    tag = getattr(args, "tag", None)
    if getattr(args, "all", False) or tag:
        paths += [path for path, spec in all_specs() if (not tag or tag in (spec.get("tags") or [])) and path not in paths]
    if paths:
        return paths
    raise SystemExit("vant-bench scenario run: give one scenario name or more, `--tag TAG`, or `--all` "
                     "(`vant-bench scenario list` shows the names)")


def cmd_list(args: argparse.Namespace) -> int:
    rows = [{"name": spec.get("name", path.stem), "kind": spec.get("kind", ""), "tags": spec.get("tags") or [],
             "requires": spec.get("requires") or [], "seed": spec.get("seed"),
             "seconds": (spec.get("resources") or {}).get("seconds"), "title": spec.get("title", ""),
             "expected_values": len(spec.get("expected") or {})} for path, spec in all_specs()]
    if args.json:
        print(json.dumps(rows, indent=1))
    elif args.markdown:
        print("| Scenario | Kind | Needs | Time | What it runs |")
        print("|---|---|---|---|---|")
        for row in rows:
            print(f"| `{row['name']}` | {row['kind']} | {', '.join(row['requires']) or 'nothing'} | "
                  f"{row['seconds']} s | {row['title']} |")
    else:
        width = max(len(row["name"]) for row in rows)
        print(f"{'scenario':<{width}}  {'kind':<10} {'needs':<14} {'time':>6}  title")
        for row in rows:
            print(f"{row['name']:<{width}}  {row['kind']:<10} {(', '.join(row['requires']) or '-'):<14} "
                  f"{str(row['seconds']) + ' s':>6}  {row['title']}")
        print(f"{len(rows)} scenarios in {scenario_dir()}. Run one: vant-bench scenario run NAME")
    return EXIT_PASS


def cmd_show(args: argparse.Namespace) -> int:
    path = spec_path(args.name)
    spec = load_spec(path)
    if args.json:
        print(json.dumps(spec, indent=1))
        return EXIT_PASS
    print(path.read_text().rstrip())
    if not validate_spec(path, spec):
        command = build_command(spec, Path("out/scenarios") / spec["name"], {})
        print(f"\n# The command that `scenario run {spec['name']}` runs:\n#   {display_command(command)}")
    return EXIT_PASS


def cmd_validate(args: argparse.Namespace) -> int:
    paths = [spec_path(name) for name in args.names] or [path for path, _ in all_specs()]
    bad = 0
    for path in paths:
        problems = validate_spec(path, load_spec(path))
        bad += bool(problems)
        print(f"{'INVALID' if problems else 'valid  '}  {path.name}" + "".join(f"\n    {problem}" for problem in problems))
    print(f"{len(paths) - bad} of {len(paths)} spec files are valid (schema: {scenario_dir() / 'schema.json'})")
    return EXIT_FAIL if bad else EXIT_PASS


def cmd_run(args: argparse.Namespace) -> int:
    paths = _select(args)
    overrides = {
        "tool_adapter": args.tool_adapter,
        "judge": args.judge,
        "policy": args.policy,
        "vad_adapter": getattr(args, "vad_adapter", None),
        "traces": args.traces,
    }
    out_dir = Path(args.out)
    results = []
    for path in paths:
        result = run_scenario(path, out_dir, overrides)
        results.append(result)
        if args.write_expected and result["status"] in ("pass", "fail") and not result["overridden"]:
            write_expected(path, result["measured"])
            result["message"] += f" The expected block of {path.name} now has the measured values."
        if not args.json:
            print(f"{result['status'].upper():<8} {result['scenario']}  ({result['seconds']} s)  {result['message']}")
            if result["command"]:
                print(f"         command: {result['command']}")
            for row in result["checks"]:
                if not row["ok"] or args.verbose:
                    print(f"         {'ok  ' if row['ok'] else 'DIFF'} {row['key']}: expected {row['expected']!r}, "
                          f"measured {row['measured']!r}")
            if result["status"] == "measured" or (args.verbose and not result["checks"]):
                for key, value in result["measured"].items():
                    print(f"         {key} = {value!r}")
            print(f"         result: {out_dir / result['scenario'] / 'result.json'}")
    codes = {result["exit_code"] for result in results}
    code = EXIT_USAGE if EXIT_USAGE in codes else EXIT_FAIL if EXIT_FAIL in codes else EXIT_MISSING if EXIT_MISSING in codes else EXIT_PASS
    counts = {status: sum(result["status"] == status for result in results)
              for status in ("pass", "measured", "fail", "error", "invalid", "skipped")}
    if args.json:
        print(json.dumps({"exit_code": code, "counts": counts, "results": results}, indent=1))
    else:
        print(f"{len(results)} scenarios: " + ", ".join(f"{count} {status}" for status, count in counts.items() if count)
              + f". Exit code {code}.")
    return code


def add_parser(commands) -> None:
    scenario = commands.add_parser("scenario", help="named benchmark scenarios: list, show, validate, run",
                                   description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = scenario.add_subparsers(dest="action", required=True, metavar="action")

    listing = actions.add_parser("list", help="list the scenarios of scenarios/*.yaml")
    listing.add_argument("--json", action="store_true", help="print the list as JSON")
    listing.add_argument("--markdown", action="store_true", help="print the list as a Markdown table")
    listing.set_defaults(handler=cmd_list)

    show = actions.add_parser("show", help="print one spec file and the command that it runs")
    show.add_argument("name", help="scenario name, or the path of a spec file")
    show.add_argument("--json", action="store_true", help="print the spec as JSON")
    show.set_defaults(handler=cmd_show)

    validate = actions.add_parser("validate", help="check spec files against scenarios/schema.json (default: all)")
    validate.add_argument("names", nargs="*", help="scenario names or paths of spec files")
    validate.set_defaults(handler=cmd_validate)

    run = actions.add_parser("run", help="run scenarios and compare the output with the expected values")
    run.add_argument("names", nargs="*", help="scenario names or paths of spec files")
    run.add_argument("--all", action="store_true", help="run each scenario")
    run.add_argument("--tag", help="run each scenario with this tag, for example quickstart")
    run.add_argument("--out", default="out/scenarios", help="output directory (default: out/scenarios)")
    run.add_argument("--json", action="store_true", help="print the results as JSON")
    run.add_argument("--verbose", action="store_true", help="print each expected value, not only the differences")
    run.add_argument("--tool-adapter", help="cascaded scenarios: package.module:Class of your ToolCallAdapter")
    run.add_argument("--judge", help="fullduplex scenarios: package.module:Class of your SemanticJudgeAdapter")
    run.add_argument("--policy", action="append", help="steering scenarios: add your module:Class SteeringPolicy (repeatable)")
    run.add_argument("--vad-adapter", help="interruption scenarios: energy, silero, or module:Class VADAdapter")
    run.add_argument("--traces", help=f"trace scenarios: the unpacked trace archive (default: ${TRACES_ENV})")
    run.add_argument("--write-expected", action="store_true",
                     help="maintainers: write the measured values into the expected block of the spec file")
    run.set_defaults(handler=cmd_run)

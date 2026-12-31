"""Core from-scratch benchmark tests: schema, scoring, guard, steering, audit UI, ABCs, docs, and repo hygiene."""

from __future__ import annotations

import importlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import urllib.error
from pathlib import Path

import numpy as np
import pytest

from vant_bench import catalog, cli, dataset, guard, perceptual, schema, steering, synthetic, text, toolcalls
from vant_bench.adapters.base import (
    ASRAdapter,
    CodecAdapter,
    FullDuplexAdapter,
    SemanticJudgeAdapter,
    ToolCallAdapter,
    TransportAdapter,
)
from vant_bench.interruption import SAMPLE_RATE_VAD, VADAdapter, load_vad_adapter

ROOT = Path(__file__).resolve().parent.parent
ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "NO_COLOR": "1"}
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
MARKDOWN = sorted(p for p in [*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md")])


def test_synthetic_trace_archive_roundtrip_and_validation(tmp_path):
    root = synthetic.make_archive(tmp_path / "traces", seed=0)
    report = schema.validate_trace_dir(root)
    assert report.ok and not report.warnings
    assert (report.runs, report.traces, report.arms_in_largest_run) == (3, 8, 4)


def test_cli_smoke_json():
    res = subprocess.run(
        [sys.executable, "-m", "vant_bench.cli", "smoke", "--json"],
        cwd=ROOT, env=ENV, capture_output=True, text=True, check=True,
    )
    payload = json.loads(res.stdout)
    assert payload["passed"] == payload["total"] == 5


def test_catalog_counts():
    assert len(catalog.ARMS) == 37
    assert len(catalog.PROFILES) == 23
    for arm in catalog.ARMS:
        for section in ("media_config", "sender_config", "receiver_config", "transport_config", "playout_config"):
            assert isinstance(arm.get(section), dict) and arm[section], f"{arm['name']}: missing {section}"


def test_list_arms_verbose_and_json_expose_full_configs(capsys):
    assert cli.main(["list-arms", "--verbose"]) == 0
    verbose_out = capsys.readouterr().out
    assert "37 arms listed with full protocol/media/playout configuration" in verbose_out
    assert "sub_priority=128" in verbose_out
    assert "DTX=False" in verbose_out

    assert cli.main(["list-arms", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 37
    moq_split = next(r for r in rows if r["name"] == "moq_mimi32_split_1500")
    assert moq_split["sender_config"]["priority"] == {"track_a_semantic": 1, "track_b_acoustic": 128}
    assert moq_split["receiver_config"]["subscriber_priority"] == 128
    assert moq_split["transport_config"]["max_uni_streams"] == 100_000


def test_moqx_config_templates_congestion_controller():
    from harness.run import net

    bbr_cfg = net.MOQX_CONFIG.format(port=4433, certs="/certs", path="/moq-relay", cc="bbr")
    cubic_cfg = net.MOQX_CONFIG.format(port=4433, certs="/certs", path="/moq-relay", cc="cubic")
    assert "cc_algo: bbr" in bbr_cfg
    assert "cc_algo: cubic" in cubic_cfg


def test_steering_simulation_from_scratch():
    segs = steering.SCENARIOS["composite_120s"]
    steered = steering.simulate_policy("steering_casc_multicodec", segs, sessions=8, seed=0)
    gcc = steering.simulate_policy("gcc_adaptive_opus", segs, sessions=8, seed=0)
    assert steered["regime_acc"] > gcc["regime_acc"]
    assert steered["unrecovered_loss"] < gcc["unrecovered_loss"]


def test_perceptual_metrics_on_synthetic_waveforms():
    clean = perceptual.synthesize_speech_like(duration_s=2.0, sample_rate=24_000, seed=0)
    noisy = (clean + 0.05 * np.random.default_rng(1).standard_normal(len(clean))).astype(np.float32)
    same = perceptual.compute_perceptual_metrics(clean, clean, sample_rate=24_000, require_pystoi=False)
    deg = perceptual.compute_perceptual_metrics(clean, noisy, sample_rate=24_000, require_pystoi=False)
    assert same["si_sdr_db"] > deg["si_sdr_db"]
    assert same["lsd_db"] < deg["lsd_db"]


def test_human_audit_build_and_score_from_sample_jsonl(tmp_path):
    out_dir = tmp_path / "audit"
    subprocess.run(
        [sys.executable, "scripts/build_human_audit.py",
         "--trials", str(ROOT / "examples" / "byo_agent" / "trials_sample.jsonl"),
         "--out", str(out_dir), "--seed", "7"],
        cwd=ROOT, env=ENV, capture_output=True, text=True, check=True,
    )
    assert (out_dir / "audit_reviewer.html").is_file()
    assert (out_dir / "audit_sheet.csv").is_file()
    key = json.loads((out_dir / "unblinding_key.json").read_text())
    assert key["trials_total"] == 14

    labels = tmp_path / "human_labels.csv"
    labels.write_text(
        "audit_id,model,human_label,notes\r\n" + "".join(
            f'{aid},{t["model"]},{t["guarded_judge"]},"ok"\r\n'
            for aid, t in key["trials"].items()
        )
    )
    report_path = tmp_path / "report.json"
    subprocess.run(
        [sys.executable, "scripts/score_human_audit.py",
         "--labels", str(labels), "--key", str(out_dir / "unblinding_key.json"),
         "--out", str(report_path)],
        cwd=ROOT, env=ENV, capture_output=True, text=True, check=True,
    )
    report = json.loads(report_path.read_text())
    assert report["trials_labelled"] == 14


def test_llms_and_agents_abc_signatures_match_code():
    """Every abstract method of all 8 plug-in ABCs must appear verbatim in llms.txt and AGENTS.md."""
    abcs = (
        ASRAdapter, ToolCallAdapter, FullDuplexAdapter, SemanticJudgeAdapter,
        CodecAdapter, TransportAdapter, steering.SteeringPolicy, VADAdapter,
    )
    stale_tokens = ("call_tool(", "frame_speech_probs", "SteeringPolicy.decide", "decide(window")
    for rel in ("llms.txt", "AGENTS.md"):
        content = (ROOT / rel).read_text()
        for cls in abcs:
            assert cls.__name__ in content, f"{rel}: missing ABC {cls.__name__}"
            for method in sorted(cls.__abstractmethods__):
                assert method in content, f"{rel}: missing abstract method {cls.__name__}.{method}"
        for bad in stale_tokens:
            assert bad not in content, f"{rel}: stale ABC token {bad!r}"
    assert (ROOT / "docs" / "llms.txt").read_text() == (ROOT / "llms.txt").read_text(), "run `make sync-docs`"
    assert (ROOT / "docs" / "agents.md").read_text() == (ROOT / "AGENTS.md").read_text(), "run `make sync-docs`"


def test_load_vad_adapter_imports_from_cwd(tmp_path, monkeypatch):
    mod_name = "_tmp_cwd_vad_plugin_test"
    (tmp_path / f"{mod_name}.py").write_text(
        "import numpy as np\n"
        "from vant_bench.interruption import SAMPLE_RATE_VAD, VADAdapter\n"
        "class TinyVAD(VADAdapter):\n"
        "    def speech_probs(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE_VAD) -> list[float]:\n"
        "        return [0.5]\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p not in ("", str(tmp_path))])
    sys.modules.pop(mod_name, None)
    try:
        inst = load_vad_adapter(f"{mod_name}:TinyVAD")
        assert inst.speech_probs(np.zeros(512, dtype=np.float32)) == [0.5]
    finally:
        sys.modules.pop(mod_name, None)


def test_agents_plugin_template_runs_all_four_cli_commands(tmp_path):
    """The minimal plug-in template in AGENTS.md must run cleanly through all 4 CLI flags from CWD without PYTHONPATH."""
    agents = (ROOT / "AGENTS.md").read_text()
    match = re.search(r"```python\n(import numpy as np.*?)\n```", agents, flags=re.S)
    assert match, "AGENTS.md missing runnable plug-in Python template"
    (tmp_path / "my_module.py").write_text(match.group(1))
    env = {**ENV, "VANT_BENCH_ROOT": str(ROOT)}
    env.pop("PYTHONPATH", None)
    commands = (
        [sys.executable, "-m", "vant_bench.cli", "scenario", "run", "cascaded-burst-synthetic",
         "--tool-adapter", "my_module:MyToolCaller", "--out", str(tmp_path / "out1")],
        [sys.executable, "-m", "vant_bench.cli", "scenario", "run", "fullduplex-guard-sample",
         "--judge", "my_module:MyJudge", "--out", str(tmp_path / "out2")],
        [sys.executable, "-m", "vant_bench.cli", "scenario", "run", "steering-composite",
         "--policy", "my_module:MyPolicy", "--out", str(tmp_path / "out3")],
        [sys.executable, "-m", "vant_bench.cli", "score-interruption", "--simulate",
         "--vad-adapter", "my_module:MyVAD", "--json"],
    )
    for cmd in commands:
        res = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"{cmd} failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


@pytest.mark.parametrize("path", MARKDOWN, ids=lambda p: str(p.relative_to(ROOT)))
def test_local_markdown_links_resolve(path):
    body = re.sub(r"```.*?```", "", path.read_text(), flags=re.S)
    for target in LINK.findall(body):
        if re.match(r"[a-z]+:", target) or target.startswith("#"):
            continue
        local = (path.parent / target.split("#")[0]).resolve()
        assert local.exists(), f"{path.relative_to(ROOT)}: broken link {target!r}"
        if path.parent.name == "docs":
            assert (ROOT / "docs") in local.parents, f"{path.relative_to(ROOT)}: {target} escapes docs/"


def test_llms_links_resolve():
    body = re.sub(r"```.*?```", "", (ROOT / "llms.txt").read_text(), flags=re.S)
    for target in LINK.findall(body):
        if re.match(r"[a-z]+:", target) or target.startswith("#"):
            continue
        local = (ROOT / target.split("#")[0]).resolve()
        assert local.exists(), f"llms.txt: broken link {target!r}"


def test_documented_python_modules_resolve():
    """Every `vant_bench.<dotted>` reference in README.md, llms.txt, AGENTS.md, and docs/*.md must resolve."""
    doc_files = [ROOT / "README.md", ROOT / "llms.txt", ROOT / "AGENTS.md", *sorted((ROOT / "docs").glob("*.md"))]
    mod_re = re.compile(r"\b(vant_bench(?:\.[A-Za-z_][A-Za-z0-9_]*)+)\b")
    for path in doc_files:
        for ref in sorted(set(mod_re.findall(path.read_text()))):
            if importlib.util.find_spec(ref) is not None:
                continue
            parent, _, attr = ref.rpartition(".")
            assert importlib.util.find_spec(parent) is not None, (
                f"{path.relative_to(ROOT)}: unresolved module reference {ref!r}"
            )
            mod = importlib.import_module(parent)
            assert hasattr(mod, attr), f"{path.relative_to(ROOT)}: {parent!r} has no attribute {attr!r} ({ref!r})"


def test_resolve_hf_token_precedence(tmp_path, monkeypatch):
    cache_home = tmp_path / "hf_home"
    cache_home.mkdir()
    (cache_home / "token").write_text("hf_from_cache\n", encoding="utf-8")
    monkeypatch.setenv("HF_HOME", str(cache_home))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)

    assert dataset.resolve_hf_token("hf_explicit") == "hf_explicit"
    assert dataset.resolve_hf_token("") is None
    assert dataset.resolve_hf_token(None) == "hf_from_cache"

    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hf_legacy_env")
    assert dataset.resolve_hf_token(None) == "hf_legacy_env"

    monkeypatch.setenv("HF_TOKEN", "hf_primary_env")
    assert dataset.resolve_hf_token(None) == "hf_primary_env"
    assert dataset.resolve_hf_token("") is None


def test_download_cli_401_clean_error_without_traceback(tmp_path, monkeypatch, capsys):
    def fake_urlopen(req, timeout=120):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", hdrs={}, fp=io.BytesIO(b"Unauthorized"))

    monkeypatch.setattr(importlib.util, "find_spec", lambda name, orig=importlib.util.find_spec: None if name == "huggingface_hub" else orig(name))
    monkeypatch.setattr(dataset.urllib.request, "urlopen", fake_urlopen)

    rc = cli.main(["download", "--what", "workloads", "--out", str(tmp_path), "--token", ""])
    captured = capsys.readouterr()
    assert rc == 1
    assert "HTTP 401" in captured.err
    assert "HF_TOKEN" in captured.err and "--token" in captured.err and "hf auth login" in captured.err
    assert "Traceback" not in captured.err
    assert "ModuleNotFoundError" not in captured.err


def test_repo_is_clean_from_scratch_software_only():
    """Verify no CI workflows, paper/blog/results/submissions dirs, media binaries, or internal strings exist."""
    for forbidden_dir in (".github", "results", "paper", "blog", "submissions", "leaderboard",
                          "src", "stage1", "stage2", "stage3", "stage5", "stage6", "stage7", "stage8", "stage9"):
        assert not (ROOT / forbidden_dir).exists(), f"{forbidden_dir}/ must not exist in the software repo"

    for required in ("LICENSE", "README.md", "AGENTS.md", "llms.txt", "DATASET_CARD.md", "CITATION.cff",
                     "assets/fig1_architecture.png", "assets/fig_paradigms.png",
                     "docs/assets/fig1_architecture.png", "docs/assets/fig_paradigms.png",
                     "harness/voicebench/Cargo.toml", "testbed/docker-compose.yml"):
        assert (ROOT / required).is_file(), f"missing {required}"

    nav = (ROOT / "mkdocs.yml").read_text()
    for page in (ROOT / "docs").glob("*.md"):
        assert page.name in nav, f"docs/{page.name} missing from mkdocs.yml nav"

    done = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    if done.returncode != 0:
        pytest.skip("not a git checkout")
    home = "/" + "Users" + "/"
    media = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".pcm", ".safetensors", ".bin", ".pt", ".pth", ".npz", ".npy", ".gguf", ".evt", ".vbp"}
    internal_re = re.compile(
        r"\bves" + r"ika\b|100\.109\.|100\.94\.|\bod" + r"alr\b|\bwi" + r"te\.com\b|mac of" + r"is|m5 m" + r"ax|"
        r"\bover" + r"leaf\b|\bhot" + r"crp\b|single-bl" + r"ind|double-bl" + r"ind|anon-sub" + r"mission|"
        r"after the rev" + r"iew|ai assis" + r"tant|blind ai-ag" + r"ent|blog dr" + r"aft|draft for publi" + r"cation|"
        r"vm_tear" + r"down|cleanup_prove" + r"nance|\.github/work" + r"flows",
        re.I,
    )
    self_path = Path(__file__).resolve()
    for name in filter(None, done.stdout.splitlines()):
        path = ROOT / name
        if not path.is_file():
            continue
        assert path.suffix not in media, f"binary media/trace tracked: {name}"
        assert path.stat().st_size <= 5 * 1024 * 1024, f"oversized tracked file: {name}"
        if path.suffix in {".png", ".pdf", ".zip"} or path.resolve() == self_path:
            continue
        content = path.read_text(errors="replace")
        assert home not in content, f"local home path in {name}"
        assert not re.search("/" + "home/(?!anon|ubuntu|root|runner)[a-z]", content), f"home path in {name}"
        match = internal_re.search(content)
        assert not match, f"{name}: matched internal/review string {match.group(0)!r}"

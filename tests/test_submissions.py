"""Tests of the community submission kit, frame bridge, leaderboard, and seeded baselines."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

from vant_bench import cli
from vant_bench.leaderboard import build_leaderboard
from vant_bench.schema import validate_trace_dir
from vant_bench.submission import (
    SubmissionError,
    compute_bundle_sha256,
    init_submission,
    load_json,
    load_yaml,
    required_regimes,
    run_submission,
    schema_errors,
    verify_submission,
)

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_BASELINES = {
    "vant-webrtc-opus-plc",
    "vant-webrtc-opus-dred",
    "vant-webrtc-nack-rtx",
    "vant-webrtc-rtcp-xr-steering",
    "vant-websocket-opus",
    "vant-moqt-opus",
    "vant-moqt-mimi-split",
    "vant-moqt-haru-int8",
}


@pytest.mark.parametrize("track", ["agent", "codec", "steering", "transport"])
def test_submit_init_run_verify_all_tracks(tmp_path, track, capsys):
    directory = tmp_path / f"my-{track}"
    assert cli.main(["submit", "init", str(directory), "--track", track, "--name", "Test Stack",
                     "--org", "Test Org"]) == 0
    capsys.readouterr()
    assert (directory / "submission.yaml").is_file()
    assert (directory / "README.md").is_file()
    if track == "transport":
        assert (directory / "Dockerfile").is_file() and (directory / "bridge_transport.py").is_file()
    else:
        assert (directory / "adapter.py").is_file()
    manifest = load_yaml(directory / "submission.yaml")
    assert schema_errors(manifest, "submission.schema.json") == []
    assert manifest["track"] == track and manifest["access"] == "open"

    assert cli.main(["submit", "run", str(directory), "--suite", "smoke"]) == 0
    run_output = capsys.readouterr().out
    assert "ran " in run_output and "bundle_sha256" in run_output
    bundle_path = directory / "result_bundle.json"
    assert bundle_path.is_file()
    bundle = load_json(bundle_path)
    assert schema_errors(bundle, "result_bundle.schema.json") == []
    assert bundle["bundle_sha256"] == compute_bundle_sha256(bundle)
    assert bundle["submission_id"] == manifest["id"] and bundle["track"] == track
    assert bundle["verified_badge"] == "verified_open"
    assert bundle["recomputed_metrics_match"] is True
    assert set(required_regimes(track, "smoke")) <= set(bundle["regimes"])
    for metrics in bundle["regimes"].values():
        assert metrics["clip_count"] >= 3
        assert metrics["recomputed_metrics_match"] is True
    raw = directory / ("traces" if track == "transport" else "predictions.jsonl")
    assert raw.exists()

    assert cli.main(["submit", "verify", str(directory), "--strict"]) == 0
    verify_output = capsys.readouterr().out
    assert "PASS" in verify_output and "[strict]" in verify_output

    # Deterministic bundle_sha256 across repeated runs.
    first_sha = bundle["bundle_sha256"]
    assert cli.main(["submit", "run", str(directory), "--suite", "smoke"]) == 0
    capsys.readouterr()
    assert load_json(bundle_path)["bundle_sha256"] == first_sha


def test_submit_run_core_agent_coverage(tmp_path, capsys):
    directory = tmp_path / "core-agent"
    init_submission(directory, "agent")
    assert cli.main(["submit", "run", str(directory), "--suite", "core"]) == 0
    capsys.readouterr()
    bundle = load_json(directory / "result_bundle.json")
    assert bundle["suite"] == "core"
    assert set(required_regimes("agent", "core")) <= set(bundle["regimes"])
    for name in required_regimes("agent", "core"):
        assert bundle["regimes"][name]["clip_count"] >= 4
    assert cli.main(["submit", "verify", str(directory), "--strict"]) == 0


def test_submit_run_supports_separate_out_dir(tmp_path, capsys):
    directory = tmp_path / "separate-source"
    out = tmp_path / "separate-out"
    init_submission(directory, "agent")
    assert cli.main(["submit", "run", str(directory), "--suite", "smoke", "--out", str(out)]) == 0
    capsys.readouterr()
    assert (out / "result_bundle.json").is_file()
    assert (out / "submission.yaml").is_file()
    assert not (directory / "result_bundle.json").exists()
    assert verify_submission(out, strict=True).ok


def test_tampered_bundle_and_raw_artifacts_are_rejected(tmp_path):
    directory = tmp_path / "tamper-agent"
    init_submission(directory, "agent")
    run_submission(directory, suite="smoke")
    bundle_path = directory / "result_bundle.json"
    predictions_path = directory / "predictions.jsonl"
    original_bundle = bundle_path.read_text()
    original_predictions = predictions_path.read_text()

    # 1. Manual metric edit without hash update: bundle_sha256 mismatch.
    bundle = json.loads(original_bundle)
    first = next(iter(bundle["regimes"]))
    bundle["regimes"][first]["wer_pct"] = round(bundle["regimes"][first]["wer_pct"] + 1.0, 4)
    bundle_path.write_text(json.dumps(bundle, indent=2, sort_keys=True))
    result = verify_submission(directory, strict=True)
    assert not result.ok
    assert any("bundle_sha256 mismatch" in error for error in result.errors), result.format()

    # 2. Metric edit plus rehashed bundle: recomputation still catches the lie.
    bundle["bundle_sha256"] = compute_bundle_sha256(bundle)
    bundle_path.write_text(json.dumps(bundle, indent=2, sort_keys=True))
    result = verify_submission(directory, strict=True)
    assert not result.ok
    assert any("recompute" in error and "bundle has" in error for error in result.errors), result.format()

    # 3. Raw predictions edit with the original bundle: artifact hash and recomputation fail.
    bundle_path.write_text(original_bundle)
    predictions_path.write_text(original_predictions.replace("Hello", "Hullo", 1))
    result = verify_submission(directory, strict=True)
    assert not result.ok
    assert any("SHA-256 mismatch" in error or "recompute" in error for error in result.errors), result.format()
    predictions_path.write_text(original_predictions)
    assert verify_submission(directory, strict=True).ok


def test_verify_blocks_cherry_picking_and_badge_mismatch(tmp_path):
    directory = tmp_path / "coverage-agent"
    init_submission(directory, "agent")
    run_submission(directory, suite="core")
    bundle_path = directory / "result_bundle.json"
    original = json.loads(bundle_path.read_text())

    # Missing a required core regime.
    cherry = json.loads(json.dumps(original))
    cherry["regimes"].pop("shared_pfifo")
    cherry["bundle_sha256"] = compute_bundle_sha256(cherry)
    bundle_path.write_text(json.dumps(cherry, indent=2, sort_keys=True))
    result = verify_submission(directory, strict=True)
    assert not result.ok
    assert any("coverage" in error and "shared_pfifo" in error for error in result.errors), result.format()

    # Below-minimum clip count.
    low = json.loads(json.dumps(original))
    regime = next(iter(low["regimes"]))
    low["regimes"][regime]["clip_count"] = 1
    low["bundle_sha256"] = compute_bundle_sha256(low)
    bundle_path.write_text(json.dumps(low, indent=2, sort_keys=True))
    result = verify_submission(directory, strict=True)
    assert not result.ok
    assert any("coverage" in error and "clip_count" in error for error in result.errors), result.format()

    # Badge mismatch: access=open must be verified_open.
    wrong_badge = json.loads(json.dumps(original))
    wrong_badge["verified_badge"] = "self_reported_api"
    wrong_badge["bundle_sha256"] = compute_bundle_sha256(wrong_badge)
    bundle_path.write_text(json.dumps(wrong_badge, indent=2, sort_keys=True))
    result = verify_submission(directory, strict=True)
    assert not result.ok
    assert any("verified_badge" in error for error in result.errors), result.format()

    bundle_path.write_text(json.dumps(original, indent=2, sort_keys=True))
    assert verify_submission(directory, strict=True).ok


def test_verify_hygiene_rejects_secrets_audio_and_local_paths(tmp_path):
    directory = tmp_path / "hygiene-agent"
    init_submission(directory, "agent")
    run_submission(directory, suite="smoke")
    assert verify_submission(directory, strict=True).ok

    (directory / "clip.wav").write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
    result = verify_submission(directory, strict=True)
    assert not result.ok and any("raw audio" in error for error in result.errors), result.format()
    (directory / "clip.wav").unlink()

    leak = "/" + "Users" + "/" + "alice" + "/project"
    (directory / "notes.txt").write_text(f"local path: {leak}\n")
    result = verify_submission(directory, strict=True)
    assert not result.ok and any("local absolute path" in error for error in result.errors), result.format()
    (directory / "notes.txt").unlink()

    (directory / "notes.txt").write_text("token = '" + "hf_" + "a" * 30 + "'\n")
    result = verify_submission(directory, strict=True)
    assert not result.ok and any("possible secret" in error for error in result.errors), result.format()
    (directory / "notes.txt").unlink()

    assert verify_submission(directory, strict=True).ok


def test_submit_http_endpoint_agent_gets_self_reported_api_badge(tmp_path, capsys):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            calls = []
            if "track" in payload["transcript"].lower() and "order" in payload["transcript"].lower():
                calls = [{"function": "track_order", "args": {"order_id": "ABC123"}}]
            body = json.dumps({"calls": calls}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        directory = tmp_path / "http-agent"
        init_submission(directory, "agent")
        manifest = load_yaml(directory / "submission.yaml")
        manifest["entrypoint"] = f"http://127.0.0.1:{server.server_port}/calls"
        manifest["access"] = "api"
        (directory / "submission.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
        assert cli.main(["submit", "run", str(directory), "--suite", "smoke"]) == 0
        capsys.readouterr()
        bundle = load_json(directory / "result_bundle.json")
        assert bundle["verified_badge"] == "self_reported_api"
        assert all("exact_tool_pct" in metrics for metrics in bundle["regimes"].values())
        assert cli.main(["submit", "verify", str(directory), "--strict"]) == 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_full_duplex_agent_adapter(tmp_path):
    directory = tmp_path / "fd-agent"
    init_submission(directory, "agent")
    (directory / "adapter.py").write_text(
        '''from vant_bench.adapters import FullDuplexAdapter, FullDuplexOutput
from vant_bench.guard import topic_hit


class MyDuplexAgent(FullDuplexAdapter):
    def run_interruption_trial(self, context_audio, interrupt_stream, onset_s, window_s=10.0):
        context = context_audio["text"]
        lost = interrupt_stream["lost"] if interrupt_stream else [True] * 20
        delivered = 1.0 - sum(lost) / len(lost)
        interrupt = interrupt_stream["text"] if interrupt_stream else ""
        if interrupt and delivered >= 0.5 and topic_hit(context, context, interrupt):
            return FullDuplexOutput(f"Sure, let us talk about {interrupt}.", [False] * 500, 0.8)
        return FullDuplexOutput("Sure, I can help with that.", [True] * 500, None)
''')
    manifest = load_yaml(directory / "submission.yaml")
    manifest["entrypoint"] = "adapter:MyDuplexAgent"
    (directory / "submission.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    run_submission(directory, suite="smoke")
    bundle = load_json(directory / "result_bundle.json")
    assert bundle["recomputed_metrics_match"] is True
    for metrics in bundle["regimes"].values():
        assert "guarded_rate_pct" in metrics and "delivery_pct" in metrics
    assert verify_submission(directory, strict=True).ok


def test_steering_decide_only_policy(tmp_path):
    directory = tmp_path / "decide-steering"
    init_submission(directory, "steering")
    (directory / "adapter.py").write_text(
        '''from vant_bench.steering import OperatingMode


class DecideOnlyPolicy:
    def __init__(self):
        self._mode = OperatingMode.WEBRTC_OPUS_20MS_LBRR

    @property
    def mode(self):
        return self._mode

    def decide(self, telemetry):
        if telemetry.rtt_inflation_ms >= 45.0 and telemetry.offered_kbps <= 28.0:
            self._mode = OperatingMode.WEBRTC_OPUS_DRED_ADAPTIVE
        elif telemetry.rtt_inflation_ms >= 45.0:
            self._mode = OperatingMode.WEBRTC_OPUS_12K_40MS
        else:
            self._mode = OperatingMode.WEBRTC_OPUS_20MS_LBRR
        return self._mode
''')
    manifest = load_yaml(directory / "submission.yaml")
    manifest["entrypoint"] = "adapter:DecideOnlyPolicy"
    (directory / "submission.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    run_submission(directory, suite="smoke")
    bundle = load_json(directory / "result_bundle.json")
    assert "closed_loop_steering" in bundle["regimes"]
    assert bundle["regimes"]["closed_loop_steering"]["clip_count"] == 3
    assert verify_submission(directory, strict=True).ok


def test_frame_bridge_echo_trace_and_submit_loop(tmp_path, capsys):
    echo_out = tmp_path / "echo-traces"
    done = subprocess.run([sys.executable, str(ROOT / "testbed" / "examples" / "udp_echo_transport.py"),
                           "--out", str(echo_out)], cwd=ROOT, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr + done.stdout
    report = validate_trace_dir(echo_out)
    assert report.ok and report.runs == 1 and report.traces == 1 and report.frames == 25
    assert list(echo_out.rglob("*.npz"))

    # frame_bridge replay CLI from JSON-lines events.
    replay_out = tmp_path / "replay-traces"
    events = [{"type": "frame", "seq": i, "send_ms": i * 20.0,
               "recv_ms": None if i == 3 else i * 20.0 + 16.0, "clip": 0, "payload_bytes": 80}
              for i in range(20)]
    events_path = tmp_path / "events.jsonl"
    events_path.write_text("\n".join(json.dumps(row) for row in events) + "\n")
    from testbed import frame_bridge

    assert frame_bridge.main(["replay", "--events", str(events_path), "--out", str(replay_out),
                              "--arm", "casc.echo_udp", "--profile", "burst_240ms", "--json"]) == 0
    replay_report = validate_trace_dir(replay_out)
    assert replay_report.ok and replay_report.traces == 1 and replay_report.frames == 20

    # Full loop: submit init -> run -> traces -> validate-trace -> submit verify.
    directory = tmp_path / "loop-transport"
    init_submission(directory, "transport")
    assert cli.main(["submit", "run", str(directory), "--suite", "smoke"]) == 0
    capsys.readouterr()
    assert (directory / "traces" / "MANIFEST.json").is_file()
    assert validate_trace_dir(directory / "traces").ok
    assert cli.main(["submit", "verify", str(directory), "--strict"]) == 0
    assert "PASS" in capsys.readouterr().out


def test_leaderboard_build_emits_all_artifacts_and_rejects_tamper(tmp_path, capsys):
    subs_root = tmp_path / "submissions"
    for track, name in (("transport", "demo-transport"), ("agent", "demo-agent")):
        sub_dir = subs_root / name
        init_submission(sub_dir, track, name=name, organization="TestOrg")
        run_submission(sub_dir, suite="smoke")

    out_dir = tmp_path / "leaderboard"
    docs_out = tmp_path / "docs" / "leaderboard.md"
    payload = build_leaderboard(subs_root, out_dir, docs_out)
    assert payload["links"]["space"] == "https://huggingface.co/spaces/VANT-Bench/vant-bench-leaderboard"
    assert payload["links"]["github"] == "https://github.com/ekremcet/vant-bench"
    assert payload["links"]["dataset"] == "https://huggingface.co/datasets/VANT-Bench/vant-bench"
    assert {entry["id"] for entry in payload["submissions"]} == {"demo-transport", "demo-agent"}
    labels = [item["label"] for item in payload["regimes"]]
    assert labels == ["All Regimes Summary", "Burst 240 ms", "32 kbit/s Uplink", "Shared Packet FIFO",
                      "1.2 s Handover", "Full-Duplex", "Closed-Loop Steering", "Two-Hop MOQT",
                      "Multi-Turn & Noisy Multilingual"]
    assert payload["tracks"] == ["transport", "codec", "steering", "agent"]
    assert [b["label"] for b in payload["badges"]] == ["All", "Verified Open", "Self-Reported / API"]
    html = (out_dir / "index.html").read_text()
    for needle in ("All Regimes Summary", "Multi-Turn & Noisy Multilingual", "Submit Your Stack",
                   "vant-bench submit init", "vant-bench submit run", "vant-bench submit verify",
                   "https://github.com/ekremcet/vant-bench",
                   "https://huggingface.co/datasets/VANT-Bench/vant-bench",
                   "https://huggingface.co/spaces/VANT-Bench/vant-bench-leaderboard",
                   "<svg", "pareto", "Wire Rate", "Latency P95"):
        assert needle in html, needle
    data = load_json(out_dir / "leaderboard.json")
    assert len(data["submissions"]) == 2
    readme = (out_dir / "README.md").read_text()
    assert readme.startswith("---\n")
    front = yaml.safe_load(readme.split("---", 2)[1])
    assert front == {"title": "VANT-Bench Leaderboard", "emoji": "🎙️", "colorFrom": "blue",
                     "colorTo": "indigo", "sdk": "static", "app_file": "index.html",
                     "pinned": False, "license": "apache-2.0"}
    docs = docs_out.read_text()
    assert "https://huggingface.co/spaces/VANT-Bench/vant-bench-leaderboard" in docs
    assert "vant-bench leaderboard build" in docs

    # Tampered submission directory makes the leaderboard build fail.
    bad_root = tmp_path / "bad-submissions"
    bad_dir = bad_root / "demo-agent"
    shutil.copytree(subs_root / "demo-agent", bad_dir)
    bundle = load_json(bad_dir / "result_bundle.json")
    first = next(iter(bundle["regimes"]))
    bundle["regimes"][first]["wer_pct"] = round(bundle["regimes"][first]["wer_pct"] + 2.0, 4)
    bad_dir.joinpath("result_bundle.json").write_text(json.dumps(bundle, indent=2, sort_keys=True))
    with pytest.raises(SubmissionError):
        build_leaderboard(bad_root, tmp_path / "bad-leaderboard", tmp_path / "bad-docs.md")
    assert cli.main(["leaderboard", "build", "--submissions-dir", str(bad_root),
                     "--out-dir", str(tmp_path / "bad-leaderboard"), "--docs-out", str(tmp_path / "bad-docs.md")]) == 1
    capsys.readouterr()


def test_init_rejects_unknown_track_and_nonempty_directory(tmp_path):
    with pytest.raises(SubmissionError):
        init_submission(tmp_path / "bad-track", "bogus")
    target = tmp_path / "occupied"
    target.mkdir()
    (target / "something.txt").write_text("x")
    with pytest.raises(SubmissionError):
        init_submission(target, "agent")


@pytest.mark.parametrize("track", ["transport", "codec"])
def test_strict_verify_requires_stack_config_for_transport_and_codec(tmp_path, track):
    directory = tmp_path / f"strict-{track}"
    init_submission(directory, track)
    run_submission(directory, suite="smoke")

    # Baseline scaffolded submission has full stack_config and passes strict verification.
    manifest = load_yaml(directory / "submission.yaml")
    bundle = load_json(directory / "result_bundle.json")
    assert isinstance(manifest.get("stack_config"), dict)
    assert bundle.get("stack_config") == manifest["stack_config"]
    assert verify_submission(directory, strict=True).ok

    # Removing stack_config from submission.yaml & result_bundle.json fails --strict.
    manifest_no_cfg = {k: v for k, v in manifest.items() if k != "stack_config"}
    (directory / "submission.yaml").write_text(yaml.safe_dump(manifest_no_cfg, sort_keys=False))
    bundle_no_cfg = {k: v for k, v in bundle.items() if k != "stack_config"}
    bundle_no_cfg["bundle_sha256"] = compute_bundle_sha256(bundle_no_cfg)
    (directory / "result_bundle.json").write_text(json.dumps(bundle_no_cfg, indent=2, sort_keys=True))

    strict_res = verify_submission(directory, strict=True)
    assert not strict_res.ok
    assert any("stack_config" in err for err in strict_res.errors), strict_res.format()

    # Non-strict mode warns instead of failing hard so legacy 1.0 manifests stay inspectable.
    soft_res = verify_submission(directory, strict=False)
    assert soft_res.ok and any("stack_config" in w for w in soft_res.warnings)

    # Empty section inside stack_config also fails --strict.
    manifest_partial = {**manifest, "stack_config": {**manifest["stack_config"], "receiver": {}}}
    (directory / "submission.yaml").write_text(yaml.safe_dump(manifest_partial, sort_keys=False))
    bundle_partial = {**bundle, "stack_config": manifest_partial["stack_config"]}
    bundle_partial["bundle_sha256"] = compute_bundle_sha256(bundle_partial)
    (directory / "result_bundle.json").write_text(json.dumps(bundle_partial, indent=2, sort_keys=True))
    partial_res = verify_submission(directory, strict=True)
    assert not partial_res.ok
    assert any("receiver" in err and "stack_config" in err for err in partial_res.errors), partial_res.format()

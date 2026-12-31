"""Unit tests for the closed-loop interruption, VAD endpointing, playback cursor, and flow-pivot suite."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from vant_bench import interruption

ROOT = Path(__file__).resolve().parent.parent


def test_interruption_corpus_integrity():
    corpus = interruption.load_corpus()
    assert corpus["license"] == "Apache-2.0"
    dialogues = corpus["dialogues"]
    assert len(dialogues) == 36
    ids = [d["id"] for d in dialogues]
    assert len(set(ids)) == 36

    by_arch: dict[str, int] = {}
    domains = corpus["domains"]
    for dlg in dialogues:
        by_arch[dlg["archetype"]] = by_arch.get(dlg["archetype"], 0) + 1
        assert dlg["domain"] in domains
        tool_names = {t["function"]["name"] for t in domains[dlg["domain"]]["tools"]}
        assert dlg["expected_calls"], dlg["id"]
        for call in dlg["expected_calls"]:
            assert call["function"] in tool_names, (dlg["id"], call["function"])
        if dlg["archetype"] == "bargein_tool_pivot":
            assert dlg["unheard_values"] or dlg["unheard_functions"], dlg["id"]
        else:
            assert dlg["stale_values"] or dlg["stale_functions"], dlg["id"]
        assert dlg["assistant_heard_prefix"].strip()
        assert dlg["assistant_unheard_suffix"].strip()
        assert dlg["bargein_utterance"].strip()

    assert by_arch == {
        "in_context_override": 12,
        "bargein_tool_pivot": 12,
        "sudden_context_drop": 12,
    }


def test_energy_vad_premature_eot_and_false_bargein():
    vad = interruption.EnergyVADAdapter()
    res_300 = interruption.simulate_interruption(vad, silence_ms=300, blackout_ms=380, seed=0)
    assert res_300["clean_premature_eot"] is False
    assert res_300["degraded_premature_eot"] is True
    assert res_300["silent_false_bargein"] is False

    # Longer 600 ms silence threshold rides through a 380 ms mid-sentence blackout without premature cut-off
    res_600 = interruption.simulate_interruption(vad, silence_ms=600, blackout_ms=380, seed=0)
    assert res_600["degraded_premature_eot"] is False

    # High-amplitude noise triggers false barge-in on a silent window
    noisy = np.full(16_000 * 2, 0.08, dtype=np.float32)
    ev = interruption.InterruptionFlowEvaluator(vad=vad)
    out = ev.evaluate_audio_turn(noisy)
    assert out["false_bargein"] is True


def test_playback_cursor_policies_and_flow_scoring():
    corpus = interruption.load_corpus()
    piv = next(d for d in corpus["dialogues"] if d["id"] == "piv_01")
    service = corpus["domains"][piv["domain"]]["service"]

    msgs_naive = interruption.build_interrupted_messages(piv, piv["bargein_utterance"], "burst_5x_naive", service)
    msgs_aligned = interruption.build_interrupted_messages(piv, piv["bargein_utterance"], "burst_5x_cursor_aligned", service)
    msgs_paced = interruption.build_interrupted_messages(piv, piv["bargein_utterance"], "paced_1x_webrtc", service)

    assert "GOLD88" in msgs_naive[-2]["content"]
    assert "GOLD88" not in msgs_aligned[-2]["content"]
    assert "[interrupted mid-speech]" in msgs_aligned[-2]["content"]
    assert "GOLD88" not in msgs_paced[-2]["content"]

    # Exact pivoted call passes cleanly
    exact_score = interruption.score_interruption_turn(piv, piv["expected_calls"])
    assert exact_score["pivoted_tool_exact"] == 1
    assert exact_score["unheard_context_contamination"] == 0
    assert exact_score["stale_context_bleed"] == 0

    # Calling the unheard offer marks unheard_context_contamination=1 and fails pivoted_tool_exact
    contaminated = [
        {"function": "enable_overdraft", "args": {"tier": "Premier", "promo_code": "GOLD88"}},
        {"function": "update_billing_zip", "args": {"zip_code": "94107"}},
    ]
    bad_score = interruption.score_interruption_turn(piv, contaminated)
    assert bad_score["unheard_context_contamination"] == 1
    assert bad_score["pivoted_tool_exact"] == 0

    # Sudden context drop: bleeding superseded transfer fails stale_context_bleed
    drp = next(d for d in corpus["dialogues"] if d["id"] == "drp_01")
    bleed_calls = [
        {"function": "transfer_funds", "args": {"recipient": "Victor", "amount": 500, "source_account": "checking"}},
        {"function": "freeze_card", "args": {"last4": "7391", "reason": "fraud"}},
    ]
    bleed_score = interruption.score_interruption_turn(drp, bleed_calls)
    assert bleed_score["stale_context_bleed"] == 1
    assert bleed_score["pivoted_tool_exact"] == 0


def test_cli_score_interruption_simulate():
    done = subprocess.run(
        [sys.executable, "-m", "vant_bench.cli", "score-interruption", "--simulate", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(done.stdout)
    assert payload["vad"] == "energy_vad"
    assert payload["clean_premature_eot"] is False
    assert payload["degraded_premature_eot"] is True
    assert payload["silent_false_bargein"] is False

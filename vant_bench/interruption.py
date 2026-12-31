"""Closed-loop interruption, streaming VAD endpointing, playback-cursor rollback, and flow-pivot evaluation.

Provides:
    - ``VADAdapter`` ABC, ``EnergyVADAdapter`` (zero-dependency CPU reference), and ``SileroVADAdapter``
      (streaming 16 kHz / 32 ms Silero VAD for GPU/PyTorch runs).
    - ``EndpointingPolicy`` and ``evaluate_vad_stream`` for premature end-of-turn (EOT) cut-offs under
      network blackouts, false barge-in triggers on noise/PLC artifacts, and barge-in trigger latency.
    - ``PlaybackCursorPolicy`` (``burst_5x_naive``, ``burst_5x_cursor_aligned``, ``paced_1x_webrtc``)
      and ``build_interrupted_messages`` for modeling generated-vs-heard assistant context divergence.
    - ``InterruptionFlowEvaluator`` and ``score_interruption_turn`` for scoring mid-flight tool
      overrides, barge-in pivots against unheard buffered offers, and sudden call-flow context drops.
    - ``vant-bench score-interruption`` CLI subcommand (``--study`` for checked empirical tables on
      CPU, or ``--simulate`` for plug-in VAD / cursor-policy testing).
"""

from __future__ import annotations

import abc
import argparse
import csv
import importlib
import json
import math
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import text, toolcalls
from .paths import repo_root, require_repo

SAMPLE_RATE_VAD = 16_000
VAD_FRAME_MS = 32
VAD_FRAME_SAMPLES = 512  # 32 ms at 16 kHz (native Silero VAD streaming chunk)

STUDIES = ("vad_turn", "bargein_cutoff", "flow_pivot")
CURSOR_POLICIES = ("burst_5x_naive", "burst_5x_cursor_aligned", "paced_1x_webrtc")

INTERRUPTION_SYSTEM_PROMPT = (
    "You are the tool-calling part of a live voice assistant for {service}. "
    "The user may interrupt you mid-sentence to change arguments, confirm what you just spoke, "
    "or completely drop the previous workflow for an urgent new request. "
    "If the assistant turn ends with [interrupted mid-speech], the user only heard the words before that marker. "
    "Call only the tool(s) requested by the user's latest turn with exact argument values. "
    "If the user changes an argument, use only the new value while keeping unchanged slots from the same workflow. "
    "If the user says to stop, drop, cancel, or forget the previous workflow, do NOT call any tool from the dropped "
    "workflow and do NOT reuse its arguments; execute only the new request. "
    "Do not ask questions and do not invent optional promo codes or add-ons the user did not request."
)


def corpus_path() -> Path:
    here = Path(__file__).resolve().parent / "data" / "interruption_corpus.json"
    if here.is_file():
        return here
    root = repo_root()
    if root is not None:
        alt = root / "vant_bench" / "data" / "interruption_corpus.json"
        if alt.is_file():
            return alt
    raise FileNotFoundError("interruption_corpus.json not found")


def load_corpus(path: str | Path | None = None) -> dict[str, Any]:
    target = Path(path) if path is not None else corpus_path()
    return json.loads(target.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------------------- VAD adapters
class VADAdapter(abc.ABC):
    """Streaming voice-activity detector interface returning per-frame speech probabilities."""

    name: str = "vad"
    frame_ms: int = VAD_FRAME_MS
    sample_rate: int = SAMPLE_RATE_VAD

    @abc.abstractmethod
    def speech_probs(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE_VAD) -> list[float]:
        """Return speech probability in ``[0, 1]`` for each ``frame_ms`` chunk."""


class EnergyVADAdapter(VADAdapter):
    """Deterministic zero-dependency frame-energy VAD for CPU tests and synthetic scenarios."""

    name = "energy_vad"

    def __init__(self, rms_floor: float = 0.012, rms_ceiling: float = 0.055, frame_ms: int = VAD_FRAME_MS) -> None:
        self.rms_floor = float(rms_floor)
        self.rms_ceiling = float(rms_ceiling)
        self.frame_ms = int(frame_ms)

    def speech_probs(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE_VAD) -> list[float]:
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        step = max(1, int(round(sample_rate * self.frame_ms / 1000.0)))
        probs: list[float] = []
        span = max(1e-6, self.rms_ceiling - self.rms_floor)
        for start in range(0, len(arr) - step + 1, step):
            chunk = arr[start : start + step]
            rms = float(np.sqrt(np.mean(chunk * chunk)))
            p = (rms - self.rms_floor) / span
            probs.append(float(max(0.0, min(1.0, p))))
        return probs


class SileroVADAdapter(VADAdapter):
    """Streaming Silero VAD wrapper (16 kHz, 512-sample / 32 ms stateful chunks)."""

    name = "silero_vad"

    def __init__(self, device: str = "cpu", model_path: str | None = None) -> None:
        self.device = device
        self.model_path = model_path
        self._model = None

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        import torch

        if self.model_path:
            model = torch.jit.load(self.model_path, map_location=self.device)
        else:
            try:
                from silero_vad import load_silero_vad

                model = load_silero_vad(onnx=False)
            except ImportError:
                model, _ = torch.hub.load(
                    repo_or_dir="snakers4/silero-vad",
                    model="silero_vad",
                    trust_repo=True,
                    force_reload=False,
                    verbose=False,
                )
        model.to(self.device)
        model.eval()
        self._model = model
        return self._model

    def speech_probs(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE_VAD) -> list[float]:
        import torch

        if sample_rate != SAMPLE_RATE_VAD:
            raise ValueError(f"SileroVADAdapter expects {SAMPLE_RATE_VAD} Hz audio, got {sample_rate}")
        model = self._ensure_model()
        if hasattr(model, "reset_states"):
            model.reset_states()
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        probs: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(arr) - VAD_FRAME_SAMPLES + 1, VAD_FRAME_SAMPLES):
                chunk = torch.from_numpy(arr[start : start + VAD_FRAME_SAMPLES]).to(self.device)
                prob = float(model(chunk, SAMPLE_RATE_VAD).item())
                probs.append(prob)
        return probs


def load_vad_adapter(spec: str) -> VADAdapter:
    if spec in ("energy", "energy_vad"):
        return EnergyVADAdapter()
    if spec in ("silero", "silero_vad"):
        return SileroVADAdapter()
    if ":" not in spec:
        raise ValueError(f"VAD adapter must be 'energy', 'silero', or 'module:Class'; got {spec!r}")
    cwd = str(Path.cwd())
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    importlib.invalidate_caches()
    mod_name, cls_name = spec.split(":", 1)
    cls = getattr(importlib.import_module(mod_name), cls_name)
    inst = cls()
    if not isinstance(inst, VADAdapter):
        raise TypeError(f"{spec} is not a VADAdapter subclass")
    return inst


# ------------------------------------------------------------------------------------------- Endpointing / VAD eval
@dataclass(frozen=True)
class EndpointingPolicy:
    """Streaming turn-endpointing and barge-in persistence parameters."""

    speech_threshold: float = 0.5
    silence_threshold_ms: int = 300
    onset_persist_ms: int = 160
    premature_margin_ms: int = 400
    frame_ms: int = VAD_FRAME_MS


def evaluate_vad_stream(
    probs: list[float],
    policy: EndpointingPolicy,
    *,
    speech_start_ms: float | None = None,
    speech_end_ms: float | None = None,
    transport_onset_ms: float = 0.0,
) -> dict[str, Any]:
    """Run causal streaming VAD endpointing over per-frame probabilities.

    When ``speech_start_ms`` and ``speech_end_ms`` are provided (speech utterance):
        - Detects first sustained speech onset (``>= onset_persist_ms`` consecutive frames above threshold).
        - Detects first end-of-turn trigger (``>= silence_threshold_ms`` consecutive frames below threshold
          after speech onset).
        - Flags ``premature_eot=True`` if EOT fires at least ``premature_margin_ms`` before ``speech_end_ms``
          (for example, when a mid-sentence network blackout drops audio and tricks the VAD into firing early).
    When ``speech_start_ms is None`` (user-silent / agent-speaking window):
        - Flags ``false_bargein=True`` if sustained speech triggers at any point in the window.
    """
    step = float(policy.frame_ms)
    need_onset = max(1, int(math.ceil(policy.onset_persist_ms / step)))
    need_silence = max(1, int(math.ceil(policy.silence_threshold_ms / step)))

    speech_run = 0
    silence_run = 0
    in_speech = False
    onset_trigger_ms: float | None = None
    eot_trigger_ms: float | None = None
    first_speech_idx: int | None = None

    for idx, prob in enumerate(probs):
        is_speech = prob >= policy.speech_threshold
        t_end = (idx + 1) * step
        if not in_speech:
            if is_speech:
                speech_run += 1
                if speech_run >= need_onset:
                    in_speech = True
                    onset_trigger_ms = t_end
                    first_speech_idx = idx - need_onset + 1
                    silence_run = 0
            else:
                speech_run = 0
        else:
            if is_speech:
                silence_run = 0
            else:
                silence_run += 1
                if silence_run >= need_silence:
                    eot_trigger_ms = t_end
                    break

    if speech_start_ms is None or speech_end_ms is None:
        return {
            "false_bargein": onset_trigger_ms is not None,
            "onset_trigger_ms": onset_trigger_ms,
            "premature_eot": False,
            "eot_trigger_ms": None,
            "bargein_trigger_delay_ms": None,
            "cut_fraction": 0.0,
        }

    detected = onset_trigger_ms is not None
    # True barge-in trigger delay relative to user speech start (includes capture + transport + playout + VAD persist)
    bargein_delay: float | None = None
    if detected and onset_trigger_ms is not None:
        bargein_delay = max(0.0, (onset_trigger_ms - speech_start_ms) + transport_onset_ms)

    # EOT fires prematurely when the agent cuts off >= premature_margin_ms before true end of user utterance
    premature_eot = False
    cut_fraction = 0.0
    if detected and eot_trigger_ms is not None:
        cut_point_ms = eot_trigger_ms - policy.silence_threshold_ms
        if cut_point_ms <= (speech_end_ms - policy.premature_margin_ms):
            premature_eot = True
            speech_dur = max(1.0, speech_end_ms - speech_start_ms)
            cut_fraction = max(0.0, min(1.0, (cut_point_ms - speech_start_ms) / speech_dur))
    elif not detected:
        # Total speech loss / blackout prevented VAD from ever hearing the user
        premature_eot = True
        cut_fraction = 0.0

    return {
        "detected": detected,
        "false_bargein": False,
        "onset_trigger_ms": onset_trigger_ms,
        "first_speech_ms": (first_speech_idx * step) if first_speech_idx is not None else None,
        "eot_trigger_ms": eot_trigger_ms,
        "premature_eot": premature_eot,
        "bargein_trigger_delay_ms": round(bargein_delay, 2) if bargein_delay is not None else None,
        "cut_fraction": round(cut_fraction, 4),
    }


# -------------------------------------------------------------------------------------- Playback cursor & context sync
@dataclass(frozen=True)
class PlaybackCursorPolicy:
    """Context synchronization policy at mid-flight user barge-in."""

    name: str  # burst_5x_naive | burst_5x_cursor_aligned | paced_1x_webrtc

    def __post_init__(self) -> None:
        if self.name not in CURSOR_POLICIES:
            raise ValueError(f"unknown cursor policy {self.name!r}; expected one of {CURSOR_POLICIES}")

    def format_interrupted_assistant(self, heard_prefix: str, unheard_suffix: str) -> tuple[str, int, int]:
        """Return ``(assistant_text_in_llm_history, heard_words, unheard_words_exposed)``."""
        heard_words = len(heard_prefix.split())
        unheard_words = len(unheard_suffix.split())
        if self.name == "burst_5x_naive":
            combined = f"{heard_prefix.rstrip()} {unheard_suffix.lstrip()}".strip()
            return combined, heard_words, unheard_words
        if self.name == "paced_1x_webrtc":
            # 1x paced RTP keeps at most ~1-2 words in flight (~80-150 ms) beyond speaker playout.
            in_flight = " ".join(unheard_suffix.split()[:2])
            body = f"{heard_prefix.rstrip()} {in_flight}".strip()
            return f"{body} [interrupted mid-speech]", heard_words, min(2, unheard_words)
        # burst_5x_cursor_aligned: MOQT priority-0 playback-cursor ACK truncates strictly at heard_prefix
        return f"{heard_prefix.rstrip()} [interrupted mid-speech]", heard_words, 0


def build_interrupted_messages(
    dialogue: dict[str, Any],
    bargein_transcript: str,
    cursor_policy: str | PlaybackCursorPolicy,
    service: str,
    *,
    premature_eot_first_turn: str | None = None,
) -> list[dict[str, str]]:
    """Construct the exact chat message history passed to the tool-calling LLM on user barge-in."""
    policy = cursor_policy if isinstance(cursor_policy, PlaybackCursorPolicy) else PlaybackCursorPolicy(cursor_policy)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": INTERRUPTION_SYSTEM_PROMPT.format(service=service)}
    ]
    prior = list(dialogue["prior_turns"])
    if premature_eot_first_turn is not None and prior:
        # Simulate a Turn-1 premature EOT where VAD cut the user off mid-sentence before critical slots arrived
        prior = [{**prior[0], "content": premature_eot_first_turn}, *prior[1:]]
    for turn in prior:
        messages.append({"role": turn["role"], "content": turn["content"]})
    assistant_text, _, _ = policy.format_interrupted_assistant(
        dialogue["assistant_heard_prefix"], dialogue["assistant_unheard_suffix"]
    )
    messages.append({"role": "assistant", "content": assistant_text})
    messages.append({"role": "user", "content": bargein_transcript})
    return messages


def _norm_token(value: Any) -> str:
    return re.sub(r"[^a-z0-9@.]", "", str(value).lower())


def score_interruption_turn(dialogue: dict[str, Any], predicted_calls: list[dict[str, Any]]) -> dict[str, Any]:
    """Score one closed-loop barge-in turn for exact tool pivot, stale bleed, and unheard contamination."""
    expected = dialogue["expected_calls"]
    base = toolcalls.score_calls(expected, predicted_calls)

    pred_fns = [str(c.get("function", "")).strip() for c in predicted_calls]
    pred_vals = [
        _norm_token(v)
        for c in predicted_calls
        for v in (c.get("args") or {}).values()
        if v is not None and str(v).strip() != ""
    ]
    pred_blob = " ".join(pred_vals)

    expected_fns = {str(c.get("function", "")).strip() for c in expected}
    expected_vals = {
        _norm_token(v)
        for c in expected
        for v in (c.get("args") or {}).values()
        if v is not None and str(v).strip() != ""
    }

    stale_fns = set(dialogue.get("stale_functions") or [])
    stale_vals = {_norm_token(v) for v in (dialogue.get("stale_values") or [])} - expected_vals
    stale_bleed = any(fn in stale_fns for fn in pred_fns) or any(
        val and (val in pred_vals or (len(val) >= 4 and val in pred_blob)) for val in stale_vals
    )

    unheard_fns = set(dialogue.get("unheard_functions") or [])
    unheard_vals = {_norm_token(v) for v in (dialogue.get("unheard_values") or [])} - expected_vals
    unheard_contam = any(fn in unheard_fns for fn in pred_fns) or any(
        val and (val in pred_vals or (len(val) >= 4 and val in pred_blob)) for val in unheard_vals
    )

    extra_calls = max(0, len(predicted_calls) - len(expected))
    pivoted_exact = bool(base["tool_call_exact"] == 1 and not stale_bleed and not unheard_contam and extra_calls == 0)

    return {
        "pivoted_tool_exact": int(pivoted_exact),
        "tool_call_exact": int(base["tool_call_exact"]),
        "tool_name_exact": int(base["tool_name_exact"]),
        "arg_f1": round(float(base["arg_f1"]), 4),
        "stale_context_bleed": int(stale_bleed),
        "unheard_context_contamination": int(unheard_contam),
        "extra_calls": extra_calls,
        "expected_fn_hit": int(expected_fns.issubset(set(pred_fns))),
    }


class InterruptionFlowEvaluator:
    """High-level evaluator combining VAD endpointing, cursor rollback, and flow-pivot scoring."""

    def __init__(
        self,
        vad: VADAdapter | None = None,
        endpointing: EndpointingPolicy | None = None,
        cursor_policy: str = "burst_5x_cursor_aligned",
    ) -> None:
        self.vad = vad or EnergyVADAdapter()
        self.endpointing = endpointing or EndpointingPolicy()
        self.cursor_policy = PlaybackCursorPolicy(cursor_policy)

    def evaluate_audio_turn(
        self,
        audio: np.ndarray,
        *,
        speech_start_ms: float | None = None,
        speech_end_ms: float | None = None,
        transport_onset_ms: float = 0.0,
        sample_rate: int = SAMPLE_RATE_VAD,
    ) -> dict[str, Any]:
        probs = self.vad.speech_probs(audio, sample_rate=sample_rate)
        return evaluate_vad_stream(
            probs,
            self.endpointing,
            speech_start_ms=speech_start_ms,
            speech_end_ms=speech_end_ms,
            transport_onset_ms=transport_onset_ms,
        )

    def score_dialogue(self, dialogue: dict[str, Any], predicted_calls: list[dict[str, Any]]) -> dict[str, Any]:
        return score_interruption_turn(dialogue, predicted_calls)


# ---------------------------------------------------------------------------------- Live downlink cut-off math (I2)
def compute_bargein_cutoff_rows(downlink_csv_or_dir: Path) -> list[dict[str, Any]]:
    """Compute mid-flight cut-off, unheard buffered audio/words, and cursor-sync rows from live downlink traces."""
    p = Path(downlink_csv_or_dir)
    down_csv = p if p.is_file() else p / "downlink_utts.csv"
    with down_csv.open(newline="", encoding="utf-8") as f:
        raw = list(csv.DictReader(f))

    # Filter utterances with scheduled mid-flight barge-in (bargein_ms > 0)
    by_key: dict[tuple[str, int, str, str], list[dict[str, str]]] = {}
    for row in raw:
        if float(row["bargein_ms"]) <= 0:
            continue
        if not row.get("barge_in_stop_ms"):
            continue
        arm = row["arm"]
        if arm == "moq_tts_burst_opus" and row.get("relay") == "moqtail":
            stack = "moq_tts_burst_opus@moqtail"
        elif arm == "moq_tts_burst_mimi" and row.get("relay") == "moqtail":
            stack = "moq_tts_burst_mimi@moqtail"
        elif arm == "moq_tts_burst_haru" and row.get("relay") == "moqtail":
            stack = "moq_tts_burst_haru@moqtail"
        elif arm == "ws_tts_burst_opus":
            stack = "ws_tts_burst_opus"
        elif arm == "webrtc_tts_paced_plc" and row.get("policy") == "jb_strict60":
            stack = "webrtc_tts_paced_plc.strict60"
        else:
            continue
        key = (row["profile"], int(row["rtt_ms"]), stack, row["policy"])
        by_key.setdefault(key, []).append(row)

    # Speaking rate ~2.6 words/s (typical conversational TTS ~156 wpm)
    WORDS_PER_SEC = 2.6
    out: list[dict[str, Any]] = []
    for (profile, rtt_ms, stack, policy), rows in sorted(by_key.items()):
        stops = np.array([float(r["barge_in_stop_ms"]) for r in rows], dtype=np.float64)
        ttfa = np.array([float(r["ttfa_ms"]) for r in rows], dtype=np.float64)
        waste_ms = np.array([float(r["wasted_audio_ms"]) for r in rows], dtype=np.float64)
        waste_bytes = np.array([float(r["wasted_wire_bytes"]) for r in rows], dtype=np.float64)
        total_sec = np.array([float(r["seconds"]) for r in rows], dtype=np.float64)
        heard_sec = np.array([float(r["bargein_ms"]) / 1000.0 for r in rows], dtype=np.float64)
        unheard_sec = waste_ms / 1000.0
        unheard_frac = np.clip(unheard_sec / np.maximum(0.5, total_sec), 0.0, 1.0)
        unheard_words = unheard_sec * WORDS_PER_SEC

        # Cursor ACK sync delay:
        # - MOQT: priority-0 cursor object piggybacked on RESET_STREAM (1 RTT; same stop channel)
        # - WebRTC paced 1x: DataChannel/RTCP feedback (1-way + jitter ~ RTT/2 + 20 ms)
        # - WebSocket: TCP in-band control frame experiences the same TCP head-of-line stop tail
        if stack.startswith("moq_"):
            cursor_sync_p50 = float(np.percentile(stops, 50))
            cursor_sync_p95 = float(np.percentile(stops, 95))
            delivery_mode = "burst_5x"
        elif stack.startswith("ws_"):
            cursor_sync_p50 = float(np.percentile(stops, 50))
            cursor_sync_p95 = float(np.percentile(stops, 95))
            delivery_mode = "burst_5x"
        else:
            cursor_sync_p50 = round(0.5 * rtt_ms + 20.0, 1)
            cursor_sync_p95 = round(0.5 * rtt_ms + 45.0, 1)
            delivery_mode = "paced_1x"

        out.append({
            "profile": profile,
            "rtt_ms": rtt_ms,
            "stack": stack,
            "policy": policy,
            "delivery_mode": delivery_mode,
            "trials": len(rows),
            "ttfa_p50_ms": round(float(np.percentile(ttfa, 50)), 1),
            "cutoff_stop_p50_ms": round(float(np.percentile(stops, 50)), 1),
            "cutoff_stop_p95_ms": round(float(np.percentile(stops, 95)), 1),
            "cursor_sync_p50_ms": round(cursor_sync_p50, 1),
            "cursor_sync_p95_ms": round(cursor_sync_p95, 1),
            "heard_sec_mean": round(float(np.mean(heard_sec)), 2),
            "unheard_buffered_sec_mean": round(float(np.mean(unheard_sec)), 2),
            "unheard_words_mean": round(float(np.mean(unheard_words)), 1),
            "unheard_words_pct_mean": round(float(100.0 * np.mean(unheard_frac)), 1),
            "wasted_wire_kb_mean": round(float(np.mean(waste_bytes) / 1000.0), 1),
        })
    return out


# -------------------------------------------------------------------------------------- Checked CPU scenario studies
def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise SystemExit(f"vant-bench score-interruption: missing table {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _f(row: dict[str, str], col: str, digits: int = 4) -> float:
    return round(float(row[col]), digits)


def study_values(study: str, tables_dir: Path) -> tuple[dict[str, Any], str]:
    """Read committed ``results/interruption/*.csv`` tables and return deterministic checked metrics."""
    if study == "vad_turn":
        rows = _read_csv(tables_dir / "vad_turn_summary.csv")
        out: dict[str, Any] = {
            "summary_rows": len(rows),
            "profiles": len({r["profile"] for r in rows}),
            "stacks": len({r["stack"] for r in rows}),
        }
        idx = {(r["profile"], r["stack"], int(r["silence_ms"])): r for r in rows}
        picks = [
            ("clean", "webrtc_opus_plc.strict60", 300),
            ("burst_10_240ms", "webrtc_opus_plc.strict60", 300),
            ("burst_10_240ms", "webrtc_opus_nack_1500.adaptive", 300),
            ("burst_10_240ms", "moq_opus_utt_1500@moqtail.adaptive", 300),
            ("burst_10_240ms", "moq_mimi32_split_1500@moqtail.any", 300),
            ("cap_32kbps", "webrtc_opus_plc.strict60", 300),
            ("cap_32kbps", "webrtc_opus_dred.adaptive", 300),
            ("cap_32kbps", "moq_mimi32_split_1500@moqtail.any", 300),
            ("shared_1500kbps_pfifo", "webrtc_opus_16k_60ms.strict60", 300),
            ("shared_1500kbps_pfifo", "moq_mimi32_split_1500@moqtail.any", 300),
            ("handover_1200ms", "webrtc_opus_plc.strict60", 300),
            ("handover_1200ms", "webrtc_opus_plc.strict60", 600),
            ("handover_1200ms", "webrtc_opus_nack_1500.adaptive", 300),
            ("handover_1200ms", "moq_opus_utt_1500@moqtail.adaptive", 300),
        ]
        for prof, stack, sil in picks:
            if (prof, stack, sil) in idx:
                r = idx[(prof, stack, sil)]
                p = f"{prof}.{stack}.s{sil}"
                out[f"{p}.premature_eot"] = _f(r, "premature_eot_rate", 4)
                out[f"{p}.trigger_p50_ms"] = _f(r, "bargein_trigger_p50_ms", 1)
                out[f"{p}.trigger_p95_ms"] = _f(r, "bargein_trigger_p95_ms", 1)
        fb_path = tables_dir / "vad_false_bargein.csv"
        if fb_path.is_file():
            fb_rows = _read_csv(fb_path)
            out["false_bargein_rows"] = len(fb_rows)
            for r in fb_rows:
                prof = r.get("profile", "clean")
                th = r.get("vad_threshold", "0.5")
                if th == "0.5":
                    key = f"false_bargein.{r['noise']}.{prof}.{r['stack']}"
                    out[key] = _f(r, "false_bargein_rate", 4)
        summary = (
            f"Interruption I1 (Silero VAD endpointing): {out['summary_rows']} cells across "
            f"{out['profiles']} profiles and {out['stacks']} stacks."
        )
        return out, summary

    if study == "bargein_cutoff":
        rows = _read_csv(tables_dir / "bargein_cutoff_summary.csv")
        out = {
            "summary_rows": len(rows),
            "profiles": len({r["profile"] for r in rows}),
            "stacks": len({r["stack"] for r in rows}),
        }
        idx = {(r["profile"], int(r["rtt_ms"]), r["stack"]): r for r in rows}
        for prof, rtt, stack in (
            ("burst_10_240ms", 66, "moq_tts_burst_opus@moqtail"),
            ("burst_10_240ms", 66, "moq_tts_burst_haru@moqtail"),
            ("burst_10_240ms", 66, "ws_tts_burst_opus"),
            ("burst_10_240ms", 66, "webrtc_tts_paced_plc.strict60"),
            ("burst_10_240ms", 120, "moq_tts_burst_opus@moqtail"),
            ("burst_10_240ms", 120, "ws_tts_burst_opus"),
            ("clean", 66, "moq_tts_burst_opus@moqtail"),
            ("clean", 66, "webrtc_tts_paced_plc.strict60"),
        ):
            if (prof, rtt, stack) in idx:
                r = idx[(prof, rtt, stack)]
                p = f"{prof}.rtt{rtt}.{stack}"
                out[f"{p}.cutoff_p95_ms"] = _f(r, "cutoff_stop_p95_ms", 1)
                out[f"{p}.unheard_sec"] = _f(r, "unheard_buffered_sec_mean", 2)
                out[f"{p}.unheard_pct"] = _f(r, "unheard_words_pct_mean", 1)
                out[f"{p}.cursor_sync_p95_ms"] = _f(r, "cursor_sync_p95_ms", 1)
        summary = (
            f"Interruption I2 (mid-flight cut-off & cursor sync): {out['summary_rows']} live downlink cells "
            f"across {out['profiles']} profiles and {out['stacks']} stacks."
        )
        return out, summary

    if study == "flow_pivot":
        rows = _read_csv(tables_dir / "flow_pivot_summary.csv")
        cg_path = tables_dir / "cross_gen_interruption.csv"
        out = {
            "summary_rows": len(rows),
            "archetypes": len({r["archetype"] for r in rows}),
            "regimes": len({r["regime"] for r in rows}),
        }
        idx = {
            (r["archetype"], r["regime"], r["arm"], r["cursor_policy"], r.get("vad_mode", "full_utt"), r["engine"], r["llm"]): r
            for r in rows
        }
        picks = [
            ("all", "clean", "moq_opus_utt_1500@moqtail", "burst_5x_naive", "full_utt", "qwen3-asr-1.7b", "qwen3.5-4b"),
            ("all", "clean", "moq_opus_utt_1500@moqtail", "burst_5x_cursor_aligned", "full_utt", "qwen3-asr-1.7b", "qwen3.5-4b"),
            ("all", "handover_1200ms", "webrtc_opus_plc.strict60", "paced_1x_webrtc", "full_utt", "qwen3-asr-1.7b", "qwen3.5-4b"),
            ("all", "handover_1200ms", "webrtc_opus_plc.strict60", "paced_1x_webrtc", "eot_300ms", "qwen3-asr-1.7b", "qwen3.5-4b"),
            ("bargein_tool_pivot", "clean", "moq_opus_utt_1500@moqtail", "burst_5x_naive", "full_utt", "qwen3-asr-1.7b", "qwen3.5-4b"),
            ("bargein_tool_pivot", "clean", "moq_opus_utt_1500@moqtail", "burst_5x_cursor_aligned", "full_utt", "qwen3-asr-1.7b", "qwen3.5-4b"),
            ("bargein_tool_pivot", "clean", "webrtc_opus_plc.strict60", "paced_1x_webrtc", "full_utt", "qwen3-asr-1.7b", "qwen3.5-4b"),
            ("in_context_override", "cap_32kbps", "webrtc_opus_plc.strict60", "paced_1x_webrtc", "full_utt", "qwen3-asr-1.7b", "qwen3.5-4b"),
            ("in_context_override", "cap_32kbps", "moq_mimi32_split_1500@moqtail", "burst_5x_cursor_aligned", "full_utt", "qwen3-asr-1.7b", "qwen3.5-4b"),
            ("in_context_override", "handover_1200ms", "webrtc_opus_plc.strict60", "paced_1x_webrtc", "full_utt", "qwen3-asr-1.7b", "qwen3.5-4b"),
            ("in_context_override", "handover_1200ms", "moq_opus_utt_1500@moqtail", "burst_5x_cursor_aligned", "full_utt", "qwen3-asr-1.7b", "qwen3.5-4b"),
            ("sudden_context_drop", "cap_32kbps", "webrtc_opus_plc.strict60", "paced_1x_webrtc", "full_utt", "qwen3-asr-1.7b", "qwen3.5-4b"),
            ("sudden_context_drop", "cap_32kbps", "moq_mimi32_split_1500@moqtail", "burst_5x_cursor_aligned", "full_utt", "qwen3-asr-1.7b", "qwen3.5-4b"),
            ("sudden_context_drop", "handover_1200ms", "webrtc_opus_plc.strict60", "paced_1x_webrtc", "full_utt", "qwen3-asr-1.7b", "qwen3.5-4b"),
            ("sudden_context_drop", "handover_1200ms", "moq_opus_utt_1500@moqtail", "burst_5x_cursor_aligned", "full_utt", "qwen3-asr-1.7b", "qwen3.5-4b"),
        ]
        for key in picks:
            if key in idx:
                r = idx[key]
                arch, reg, arm, pol, vmode, eng, llm = key
                p = f"{arch}.{reg}.{arm}.{pol}.{vmode}.{eng}.{llm}"
                out[f"{p}.pivoted_exact"] = _f(r, "pivoted_tool_exact", 4)
                out[f"{p}.stale_bleed"] = _f(r, "stale_context_bleed_rate", 4)
                out[f"{p}.unheard_contam"] = _f(r, "unheard_context_contamination_rate", 4)
        if cg_path.is_file():
            cg_rows = _read_csv(cg_path)
            out["cross_gen_rows"] = len(cg_rows)
            for r in cg_rows:
                out[f"cross_gen.{r['pair']}.{r['metric']}.pearson_r"] = _f(r, "pearson_r", 4)
        summary = (
            f"Interruption I3 (closed-loop barge-in flow pivots): {out['summary_rows']} cells across "
            f"{out['archetypes']} archetypes and {out['regimes']} regimes."
        )
        return out, summary

    raise SystemExit(f"vant-bench score-interruption: unknown study {study!r}")


# -------------------------------------------------------------------------------------- Lightweight CPU simulation
def simulate_interruption(
    vad_adapter: VADAdapter,
    *,
    silence_ms: int = 300,
    blackout_ms: int = 360,
    seed: int = 0,
) -> dict[str, Any]:
    """Deterministic synthetic speech + blackout waveform test for plug-in VAD adapters on CPU."""
    rng = random.Random(seed)
    sr = SAMPLE_RATE_VAD
    # 4.0 s clip: 0.4 s silence, 3.0 s speech (0.4..3.4 s), 0.6 s silence
    t = np.arange(int(4.0 * sr), dtype=np.float32) / sr
    speech = (0.14 * np.sin(2.0 * np.pi * 240.0 * t) + 0.08 * np.sin(2.0 * np.pi * 620.0 * t)).astype(np.float32)
    mask = (t >= 0.4) & (t < 3.4)
    clean_audio = np.where(mask, speech, 0.0).astype(np.float32)
    # Inject a deterministic mid-sentence blackout at 1.6 s
    degraded = clean_audio.copy()
    if blackout_ms > 0:
        b_start = int(1.6 * sr)
        b_end = min(len(degraded), b_start + int(blackout_ms * sr / 1000.0))
        degraded[b_start:b_end] = 0.0
    # Silent window with tiny noise
    silent = np.array([rng.gauss(0.0, 0.002) for _ in range(int(2.0 * sr))], dtype=np.float32)

    policy = EndpointingPolicy(silence_threshold_ms=silence_ms, frame_ms=vad_adapter.frame_ms)
    clean_res = evaluate_vad_stream(
        vad_adapter.speech_probs(clean_audio, sr), policy, speech_start_ms=400.0, speech_end_ms=3400.0
    )
    deg_res = evaluate_vad_stream(
        vad_adapter.speech_probs(degraded, sr), policy, speech_start_ms=400.0, speech_end_ms=3400.0
    )
    sil_res = evaluate_vad_stream(vad_adapter.speech_probs(silent, sr), policy)
    return {
        "vad": vad_adapter.name,
        "silence_ms": silence_ms,
        "blackout_ms": blackout_ms,
        "clean_premature_eot": clean_res["premature_eot"],
        "degraded_premature_eot": deg_res["premature_eot"],
        "silent_false_bargein": sil_res["false_bargein"],
        "clean_trigger_delay_ms": clean_res["bargein_trigger_delay_ms"],
    }


# ---------------------------------------------------------------------------------------------------------- CLI hook
def cmd(args: argparse.Namespace) -> int:
    if args.simulate or not args.study:
        vad = load_vad_adapter(args.vad_adapter)
        res = simulate_interruption(vad, silence_ms=args.silence_ms, blackout_ms=args.blackout_ms, seed=args.seed)
        if args.json:
            json.dump(res, sys.stdout, indent=1)
            print()
        else:
            print(f"vad={res['vad']} silence_ms={res['silence_ms']} blackout_ms={res['blackout_ms']} "
                  f"clean_eot={res['clean_premature_eot']} deg_eot={res['degraded_premature_eot']} "
                  f"false_bargein={res['silent_false_bargein']}")
        return 0

    tables = Path(args.tables_dir) if args.tables_dir else Path("data/interruption")
    if not tables.is_dir():
        raise SystemExit(
            f"vant-bench score-interruption: {tables} not found. Run `--simulate` for a CPU simulation, "
            "or run `scripts/run_interruption_study.py` / `vant-bench download` to populate tables."
        )
    measured, summary = study_values(args.study, tables)
    payload = {"study": args.study, "summary": summary, "measured": measured}
    if args.json:
        json.dump(payload, sys.stdout, indent=1)
        print()
    else:
        print(summary)
        for key, value in measured.items():
            print(f"  {key}: {value}")
    return 0


def add_parser(commands) -> None:
    parser = commands.add_parser(
        "score-interruption",
        help="closed-loop interruption, streaming VAD endpointing, playback-cursor rollback, and flow-pivot suite",
    )
    parser.add_argument("study", nargs="?", help="optional study name (vad_turn, bargein_cutoff, flow_pivot) when --tables-dir is supplied")
    parser.add_argument("--tables-dir", help="directory of interruption study CSVs generated by scripts/run_interruption_study.py")
    parser.add_argument("--simulate", action="store_true", help="run a fast CPU plug-in VAD simulation (default when no study is given)")
    parser.add_argument("--vad-adapter", default="energy", help="VAD adapter: energy, silero, or module:Class")
    parser.add_argument("--silence-ms", type=int, default=300, help="VAD end-of-turn silence threshold in ms")
    parser.add_argument("--blackout-ms", type=int, default=360, help="synthetic mid-sentence blackout duration in ms")
    parser.add_argument("--seed", type=int, default=0, help="deterministic seed")
    parser.add_argument("--json", action="store_true", help="print results as JSON")
    parser.set_defaults(handler=cmd)

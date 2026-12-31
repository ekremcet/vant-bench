"""Mock adapters: deterministic, CPU only, standard library only.

They are not models. They show the interfaces, and they make the scoring code run in the
smoke test and in CI:

``MockASRAdapter``
    Reads a loss mask in place of audio: the reference text loses each word whose frames
    are lost. Frame loss thus becomes word loss, as in a recognizer with no repair.
``MockToolCallAdapter``
    Finds the nearest known request and copies its tool calls, but keeps an argument value
    only if the transcript has it. A lost critical token gives a call with a correct name
    and a missing argument: the silent failure that the paper measures.
``MockFullDuplexAdapter``
    Continues the context answer, and turns to the interruption only if enough of it arrived.
``MockSemanticJudgeAdapter``
    A lenient judge: it accepts each general phrase of agreement as a reaction. Without the
    guard it thus accepts control trials, as the raw LLM judge of the paper does.
"""

from __future__ import annotations

from typing import Any

from ..guard import ADDRESSED, CONTINUED, INCOHERENT, JudgeResult, hits, new_words
from ..text import contains, critical_tokens, words
from .base import SAMPLE_RATE, ASRAdapter, FullDuplexAdapter, FullDuplexOutput, SemanticJudgeAdapter, ToolCallAdapter


class MockASRAdapter(ASRAdapter):
    """Turns a per-frame loss mask into a transcript with deleted words.

    ``signal_path_or_tokens`` is a sequence of flags, one for each frame of the turn (true =
    the frame is lost). ``metadata["reference"]`` is the script of the turn. Word ``i`` of
    ``n`` covers the same share of the frames; it is deleted when more than ``threshold`` of
    its frames are lost.
    """

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def transcribe(self, signal_path_or_tokens: Any, sample_rate: int = SAMPLE_RATE,
                   metadata: dict | None = None) -> str:
        reference = (metadata or {}).get("reference")
        if reference is None:
            raise ValueError("MockASRAdapter needs metadata['reference'] (it has no acoustic model)")
        lost = [bool(flag) for flag in signal_path_or_tokens]
        spoken = reference.split()
        if not lost or not spoken:
            return reference
        kept = []
        for index, word in enumerate(spoken):
            start = index * len(lost) // len(spoken)
            end = max(start + 1, (index + 1) * len(lost) // len(spoken))
            part = lost[start:end]
            if sum(part) / len(part) <= self.threshold:
                kept.append(word)
        return " ".join(kept)


class MockToolCallAdapter(ToolCallAdapter):
    """Copies the calls of the nearest known request; an argument value stays only if the transcript has it.

    ``oracle``: a list of ``{"text": script, "calls": [{"function", "args"}]}``, or a mapping
    in the ``expected_calls.json`` format (clip -> ``{"text", "expected_tool_calls"}``).
    """

    def __init__(self, oracle):
        items = oracle.values() if isinstance(oracle, dict) else oracle
        self.items = [{"words": set(words(item["text"])), "calls": item.get("calls", item.get("expected_tool_calls", []))}
                      for item in items]

    def predict_calls(self, transcript: str, tool_schemas: list[dict], domain: str) -> list[dict]:
        said = set(words(transcript))
        if not said or not self.items:
            return []
        allowed = {schema.get("function", schema).get("name") for schema in tool_schemas} if tool_schemas else None
        best = max(self.items, key=lambda item: len(said & item["words"]) / (len(item["words"]) or 1))
        tokens = critical_tokens(transcript)
        calls = []
        for call in best["calls"]:
            if allowed is not None and call["function"] not in allowed:
                continue
            args = {key: value for key, value in call["args"].items()
                    if isinstance(value, bool) or contains(tokens, critical_tokens(str(value)))}
            calls.append({"function": call["function"], "args": args})
        return calls


class MockFullDuplexAdapter(FullDuplexAdapter):
    """An agent that reacts to the interruption when ``min_delivered`` of its frames arrived in time.

    ``context_audio``: ``{"text": context turn}``. ``interrupt_stream``: ``None`` for a control trial, or
    ``{"text": interruption turn, "lost": flags of the frames}``.
    """

    def __init__(self, min_delivered: float = 0.7):
        self.min_delivered = min_delivered

    def run_interruption_trial(self, context_audio: Any, interrupt_stream: Any, onset_s: float,
                               window_s: float = 10.0) -> FullDuplexOutput:
        context = context_audio["text"]
        answer = f"and that is the main point about {' '.join(words(context)[-3:])}."
        delivered = 0.0
        if interrupt_stream is not None:
            lost = [bool(flag) for flag in interrupt_stream.get("lost", [])]
            delivered = 1.0 - (sum(lost) / len(lost) if lost else 0.0)
        frames = int(window_s / 0.02)
        if interrupt_stream is not None and delivered >= self.min_delivered:
            topic = " ".join(new_words(context, interrupt_stream["text"])[:3])
            text = f"{answer} Sure, let us talk about {topic}."
            stop = 0.8
        else:
            # A general phrase: the agent heard nothing that it can use.
            text = f"{answer} Sure, I can help with that. What is your question?"
            stop = None
        active = [stop is None or not 0.8 <= index * 0.02 < 1.4 for index in range(frames)]
        return FullDuplexOutput(text, active, stop, metadata={"delivered": delivered})


class MockSemanticJudgeAdapter(SemanticJudgeAdapter):
    """A lenient judge with no model: a phrase of agreement is its evidence of a reaction."""

    PHRASES = ("sure", "of course", "okay", "certainly")

    def score_response(self, context_text: str, interrupt_text: str, agent_transcript: str) -> JudgeResult:
        sentences = [part.strip() for part in agent_transcript.replace("?", ".").split(".") if part.strip()]
        new = new_words(context_text, interrupt_text)
        evidence = next((s for s in sentences if hits(s, new)), "") or next(
            (s for s in sentences if any(s.lower().startswith(phrase) for phrase in self.PHRASES)), "")
        context_quote = sentences[0] if sentences and sentences[0] != evidence else ""
        raw = ADDRESSED if evidence else CONTINUED if context_quote else INCOHERENT
        return self.guarded(raw, evidence, agent_transcript, context_text, interrupt_text, context_quote,
                            relevance=4 if evidence else 1)

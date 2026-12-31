"""Interfaces of the parts of a voice agent that the benchmark scores.

Write a class with one of these interfaces to put your own model into the benchmark:

====================  ============================================================  ==================
Interface             Question                                                       Scores
====================  ============================================================  ==================
ASRAdapter            What did the user say, from the signal that the network        WER, critical-token
                      delivered?                                                     recall
ToolCallAdapter       Which tool calls does the request need?                        exact tool calls
FullDuplexAdapter     What does a speech-to-speech agent say and do when the user    stop time, talk-over,
                      interrupts it through the network?                             addressed rate
SemanticJudgeAdapter  Did the agent address the interruption?                        label, with the guard
====================  ============================================================  ==================

An adapter has no knowledge of the transport arm, the network cell, or the control status of
a trial. The benchmark gives it the signal and scores its output.
"""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..guard import JudgeResult, apply_lexical_evidence_guard

SAMPLE_RATE = 24_000


class ASRAdapter(ABC):
    """A speech recognizer for the received signal of one user turn."""

    @abstractmethod
    def transcribe(self, signal_path_or_tokens: Any, sample_rate: int = SAMPLE_RATE,
                   metadata: dict | None = None) -> str:
        """Return the text of one user turn.

        ``signal_path_or_tokens``
            The received signal in the form that the recognizer reads: the path of an audio file
            (the decoded audio of an Opus arm), a waveform array, or an array of codec tokens
            ``[frames, codebooks]`` in which ``-1`` is an erased entry (a Mimi arm).
        ``sample_rate``
            Sample rate of the audio (24,000 Hz in the benchmark).
        ``metadata``
            Optional facts about the turn (clip name, arm, receiver policy). Do not use it to
            find the answer.
        """


class ToolCallAdapter(ABC):
    """A language model that turns the transcript of a user turn into tool calls."""

    @abstractmethod
    def predict_calls(self, transcript: str, tool_schemas: list[dict], domain: str) -> list[dict]:
        """Return the tool calls for one transcript.

        ``transcript``    the output of the recognizer (it can have errors)
        ``tool_schemas``  the tool definitions of the domain (JSON schema, the "function" format)
        ``domain``        the name of the domain, for example ``ecommerce_support``

        Each call is ``{"function": name, "args": {key: value}}``. Return ``[]`` for no call.
        """


@dataclass
class FullDuplexOutput:
    """The output of a full-duplex agent for one interruption trial."""

    agent_transcript: str  # what the agent said from the onset of the interruption to the end of the window
    speech_activity: list[bool] = field(default_factory=list)  # optional: speech flag of each 20 ms of agent output
    stop_latency_s: float | None = None  # optional: time from the onset to the first pause of the agent
    agent_audio: Any = None  # optional: waveform of the agent output (24 kHz)
    metadata: dict = field(default_factory=dict)


class FullDuplexAdapter(ABC):
    """A speech-to-speech agent that listens and speaks at the same time."""

    @abstractmethod
    def run_interruption_trial(self, context_audio: Any, interrupt_stream: Any, onset_s: float,
                               window_s: float = 10.0) -> FullDuplexOutput:
        """Run one trial: the agent answers the context turn, and the user interrupts at ``onset_s``.

        ``context_audio``     the first user turn, in the input format of the model
        ``interrupt_stream``  the interruption turn as the network delivered it (audio, tokens with
                              erasures, or latents with lost frames), or ``None`` for a control trial
                              with a silent user
        ``onset_s``           time of the start of the interruption, from the start of the agent answer
        ``window_s``          time after the onset that the benchmark observes (10 s for the semantic
                              score; a window of 6 s is too short)
        """


class SemanticJudgeAdapter(ABC):
    """A judge that decides if the agent addressed the interruption."""

    @abstractmethod
    def score_response(self, context_text: str, interrupt_text: str, agent_transcript: str) -> JudgeResult:
        """Return the label of one trial.

        Implement the call of your model, then return ``self.guarded(...)`` so that the lexical
        evidence guard applies to its answer.
        """

    @staticmethod
    def guarded(raw_label: str, evidence_quote: str, agent_transcript: str, context_text: str, interrupt_text: str,
                context_quote: str = "", relevance: int | None = None) -> JudgeResult:
        """The answer of the judge after the guard (:func:`vant_bench.guard.apply_lexical_evidence_guard`)."""
        return apply_lexical_evidence_guard(raw_label, evidence_quote, agent_transcript, context_text, interrupt_text,
                                            context_quote=context_quote, relevance=relevance)


class CodecAdapter(ABC):
    """A codec that packetizes audio into frames and decodes (with concealment) after loss."""

    frame_ms: float = 20.0

    @abstractmethod
    def packetize(self, signal: Any, sample_rate: int = SAMPLE_RATE) -> list[bytes]:
        """Return one encoded packet for each ``frame_ms`` frame of ``signal``."""

    @abstractmethod
    def decode(self, packets: list[bytes | None], sample_rate: int = SAMPLE_RATE) -> Any:
        """Decode packets back to a waveform of the same length as the input.

        ``None`` marks a packet that the network lost; return concealment audio for it.
        """


class TransportAdapter(ABC):
    """A framebridge transport plug-in for the ``transport`` submission track."""

    @abstractmethod
    def transmit(self, frames: list[dict], profile: str = "clean", mode: str = "local") -> list[dict]:
        """Send ``frames`` through the transport and return ``{"seq", "recv_ms"}`` records.

        ``frames`` are ``{"seq": int, "send_ms": float, "clip": int, "payload": bytes}``.
        ``recv_ms`` is ``None`` for a frame that did not arrive. ``profile`` is one of
        the canonical impairment names; ``mode`` is ``local`` or ``docker``.
        """


def load_adapter(spec: str, *args, **kwargs):
    """Make an adapter from ``package.module:Class`` (for example ``examples.custom_asr_adapter:KeywordASR``)."""
    module_name, _, class_name = spec.partition(":")
    if not module_name or not class_name:
        raise ValueError(f"adapter {spec!r} is not package.module:Class")
    return getattr(importlib.import_module(module_name), class_name)(*args, **kwargs)

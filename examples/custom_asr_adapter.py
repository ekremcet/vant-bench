#!/usr/bin/env python3
"""Bring your own recognizer: implement ``ASRAdapter``, then score its transcripts.

    python examples/custom_asr_adapter.py

The toy recognizer below reads a table in place of audio. Put the call of your model into
``transcribe``; the scoring code stays the same.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the checkout, if the package is not installed

from vant_bench import text  # noqa: E402
from vant_bench.adapters import ASRAdapter  # noqa: E402


class TableASR(ASRAdapter):
    """A recognizer with a fixed answer for each received signal."""

    def __init__(self, answers: dict[str, str]):
        self.answers = answers

    def transcribe(self, signal_path_or_tokens, sample_rate=24_000, metadata=None) -> str:
        # Your model reads the audio file (or the token array) here.
        return self.answers[str(signal_path_or_tokens)]


SCRIPT = "Could you track my order? The order ID is A B C 1 2 3."
CRITICAL = ["ABC123"]  # the argument value of the expected tool call
RECEIVED = {  # received signal of each transport arm -> what the recognizer hears
    "moq_stream/clip.flac": "Could you track my order? The order ID is A B C 1 2 3.",
    "webrtc_60ms/clip.flac": "Could you track my order? The order ID is A B 1 2 3.",  # a burst took one letter
}

if __name__ == "__main__":
    asr = TableASR(RECEIVED)
    for signal in RECEIVED:
        hypothesis = asr.transcribe(signal, metadata={"clip": "clip"})
        errors = text.wer([(SCRIPT, hypothesis)])
        recall = text.critical_token_recall([(SCRIPT, hypothesis, CRITICAL)])
        print(f"{signal:<24} WER {100 * errors:5.1f} %   critical tokens {100 * recall:5.1f} %   {hypothesis}")

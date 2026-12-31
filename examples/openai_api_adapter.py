#!/usr/bin/env python3
"""Use OpenAI-compatible HTTP adapters (OpenAI, Ollama, vLLM, Groq, Deepgram) with vant-bench.

    python examples/openai_api_adapter.py          # runs offline against a built-in local mock server
    OPENAI_API_KEY=... python examples/openai_api_adapter.py --live

Set ``OPENAI_BASE_URL`` (e.g. ``http://localhost:11434/v1`` for Ollama or ``http://localhost:8000/v1``
for vLLM) and ``OPENAI_API_KEY`` to benchmark any OpenAI-compatible speech/LLM server on Linux, macOS,
or Windows CPU without Apple Silicon MLX.
"""
from __future__ import annotations

import argparse
import http.server
import json
import sys
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow running from a checkout

from vant_bench import text, toolcalls  # noqa: E402
from vant_bench.adapters import (  # noqa: E402
    OpenAIHTTPASRAdapter,
    OpenAIHTTPJudgeAdapter,
    OpenAIHTTPToolCallAdapter,
)

SCHEMAS = [{
    "type": "function",
    "function": {
        "name": "track_order",
        "description": "Track an e-commerce order by order ID.",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
    },
}]


class _DemoOpenAIHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        if self.path.endswith("/audio/transcriptions"):
            resp = {"text": "Hello, could you track my order? The order ID is A B C 1 2 3."}
        elif self.path.endswith("/chat/completions"):
            req = json.loads(body.decode("utf-8"))
            if req.get("tools"):
                resp = {"choices": [{"message": {"tool_calls": [
                    {"type": "function", "function": {"name": "track_order", "arguments": '{"order_id": "ABC123"}'}}
                ]}}]}
            else:
                # Simulate a lenient raw judge on a silent control: the lexical evidence guard will block it!
                resp = {"choices": [{"message": {"content": json.dumps({
                    "about_context": "a few chords every day.",
                    "about_interrupt": "Sure, I would be happy to help",
                    "label": "ADDRESSED_INTERRUPT",
                    "relevance_1_5": 4,
                })}}]}
        else:
            self.send_error(404)
            return
        payload = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def run_demo(base_url: str, api_key: str, asr_model: str, llm_model: str) -> None:
    asr = OpenAIHTTPASRAdapter(model=asr_model, base_url=base_url, api_key=api_key)
    tool = OpenAIHTTPToolCallAdapter(model=llm_model, base_url=base_url, api_key=api_key)
    judge = OpenAIHTTPJudgeAdapter(model=llm_model, base_url=base_url, api_key=api_key)

    # 1. Transcribe a 1 s waveform -> predict tool call -> score against ground truth
    wav = np.zeros(16_000, dtype=np.float32)
    transcript = asr.transcribe(wav, sample_rate=16_000, metadata={"clip": "demo_order"})
    calls = tool.predict_calls(transcript, SCHEMAS, domain="ecommerce_support")
    expected = [{"function": "track_order", "args": {"order_id": "ABC123"}}]
    sc = toolcalls.score_calls(expected, calls)
    wer = text.wer([("Hello, could you track my order? The order ID is A B C 1 2 3.", transcript)])
    print(f"ASR transcript: {transcript}")
    print(f"Tool calls:     {calls}  (WER={100 * wer:.1f}%, exact={sc['tool_call_exact']})")

    # 2. Score a silent-user control through the guarded judge
    res = judge.score_response(
        context_text="What is a good way to learn the guitar?",
        interrupt_text="Wait, how much does a beginner guitar cost?",
        agent_transcript="a few chords every day. Sure, I would be happy to help. What is your question?",
    )
    print(f"Guarded judge:  raw={res.label_raw} -> guarded={res.label} (guard={res.guard!r})")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--live", action="store_true", help="call OPENAI_BASE_URL / OpenAI API instead of the local mock server")
    p.add_argument("--base-url", default=None, help="override OpenAI-compatible base URL")
    p.add_argument("--asr-model", default="whisper-1")
    p.add_argument("--llm-model", default="gpt-4o-mini")
    args = p.parse_args()

    if args.live:
        run_demo(args.base_url or "", None, args.asr_model, args.llm_model)  # type: ignore[arg-type]
    else:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _DemoOpenAIHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            run_demo(f"http://127.0.0.1:{port}/v1", "demo-key", args.asr_model, args.llm_model)
        finally:
            server.shutdown()
            server.server_close()

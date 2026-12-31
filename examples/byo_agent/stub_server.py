#!/usr/bin/env python3
"""A local stand-in for an OpenAI-compatible server. It has no model and needs no API key.

    python examples/byo_agent/stub_server.py --port 8089

It answers ``POST /v1/chat/completions`` in the OpenAI format. The answer comes from the rules of
``my_agent.RuleToolCaller``. Use it to test the HTTP path, then point ``OPENAI_BASE_URL`` at your
own server (Ollama, vLLM, llama.cpp, or a hosted API).
"""
from __future__ import annotations

import argparse
import http.server
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the checkout, if the package is not installed

from examples.byo_agent.my_agent import RuleToolCaller  # noqa: E402


class Handler(http.server.BaseHTTPRequestHandler):
    agent = RuleToolCaller()

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - quiet server
        return

    def do_POST(self) -> None:  # noqa: N802 - name of the base class
        request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
        if not self.path.endswith("/chat/completions"):
            self.send_error(404, "the stub has /v1/chat/completions only")
            return
        transcript = next((m["content"] for m in reversed(request.get("messages", [])) if m.get("role") == "user"), "")
        calls = self.agent.predict_calls(transcript, request.get("tools", []), domain="")
        message = {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{index}", "type": "function",
             "function": {"name": call["function"], "arguments": json.dumps(call["args"])}}
            for index, call in enumerate(calls)]}
        body = json.dumps({"object": "chat.completion", "model": request.get("model", "stub"),
                           "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def start(port: int = 0) -> tuple[http.server.ThreadingHTTPServer, str]:
    """Start the stub on 127.0.0.1 in a thread. Returns the server and its base URL."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/v1"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8089)
    args = parser.parse_args()
    server, url = start(args.port)
    print(f"stub server at {url} (Ctrl-C stops it). Use: OPENAI_BASE_URL={url} OPENAI_API_KEY=none", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        server.shutdown()

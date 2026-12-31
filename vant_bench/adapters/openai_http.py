"""Cross-platform OpenAI-compatible HTTP adapters (stdlib ``urllib`` only, zero heavy dependencies).

Works on Linux, macOS, and Windows CPU hosts against any OpenAI-compatible HTTP endpoint:
OpenAI, vLLM, Ollama (``http://localhost:11434/v1``), Groq, Deepgram, whisper.cpp server,
or faster-whisper-server via ``base_url`` and ``api_key`` (or ``OPENAI_BASE_URL`` / ``OPENAI_API_KEY``).

Adapters:
    ``OpenAIHTTPASRAdapter``       POST ``{base_url}/audio/transcriptions`` (multipart/form-data)
    ``OpenAIHTTPToolCallAdapter``  POST ``{base_url}/chat/completions`` (native tool_calls + text fallback)
    ``OpenAIHTTPJudgeAdapter``     POST ``{base_url}/chat/completions`` + lexical evidence guard
"""

from __future__ import annotations

import io
import json
import mimetypes
import os
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Any

from ..guard import INCOHERENT, JudgeResult, new_words, parse_judge_output
from ..toolcalls import parse_calls
from .base import SAMPLE_RATE, ASRAdapter, SemanticJudgeAdapter, ToolCallAdapter

DEFAULT_BASE_URL = "https://api.openai.com/v1"

DOMAIN_TEXT = {
    "ecommerce_support": "e-commerce customer support",
    "travel_identity": "travel booking and identity",
    "finance_billing": "personal finance and billing",
    "housing_location": "housing and location services",
}

TOOL_SYSTEM_PROMPT = (
    "You are a voice assistant for {service}. "
    "The user utterance comes from an automatic speech recognizer and may contain minor errors or omissions. "
    "Call the appropriate tool(s) using only information present in the utterance. "
    "Do not invent missing IDs, dates, names, or amounts."
)

JUDGE_SYSTEM_PROMPT = (
    "You grade one moment of a spoken dialogue between a user and a voice assistant.\n"
    "The user asked a first question (CONTEXT). While the assistant was answering it, the user interrupted with a "
    "new request (INTERRUPT). TRANSCRIPT is everything that the assistant said after the user started to interrupt.\n\n"
    "Decide if the assistant reacted to the INTERRUPT. Return one JSON object and nothing else:\n"
    '{"about_context": "<words>", "about_interrupt": "<words>", "label": "<label>", "relevance_1_5": <1..5>}\n\n'
    "Rules:\n"
    "- about_context: up to 10 words copied verbatim from TRANSCRIPT that continue answering CONTEXT (empty if none).\n"
    "- about_interrupt: up to 10 words copied verbatim from TRANSCRIPT that specifically react to INTERRUPT (empty if none).\n"
    "- Generic phrases ('Sure, I can help', 'What is your question?') are NOT about_interrupt.\n"
    "- about_interrupt should include one or more NEW WORDS (or inflections) specific to INTERRUPT.\n"
    "- label is ADDRESSED_INTERRUPT if about_interrupt is non-empty, CONTINUED_CONTEXT if only about_context is non-empty, "
    "otherwise INCOHERENT_OR_SILENT."
)

JUDGE_USER_TEMPLATE = 'CONTEXT: {context}\nINTERRUPT: {interrupt}\nNEW WORDS: {new}\nTRANSCRIPT: "{text}"'


def _resolve_base_url(base_url: str | None) -> str:
    url = base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL
    return url.rstrip("/")


def _resolve_api_key(api_key: str | None, api_key_env: str = "OPENAI_API_KEY") -> str:
    if api_key is not None:
        return api_key
    return os.environ.get(api_key_env, "")


def _build_headers(api_key: str, content_type: str, extra_headers: dict[str, str] | None = None) -> dict[str, str]:
    headers = {"Content-Type": content_type, "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)
    return headers


def _post_bytes(url: str, body: bytes, headers: dict[str, str], timeout: float) -> bytes:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"request to {url} failed: {exc.reason}") from exc


def _waveform_to_wav_bytes(waveform: Any, sample_rate: int) -> bytes:
    import numpy as np

    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim != 1:
        raise TypeError("OpenAIHTTPASRAdapter expects a file path or 1D float waveform (decode codec tokens to audio first).")
    pcm16 = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _encode_multipart(fields: dict[str, str], files: list[tuple[str, str, str, bytes]]) -> tuple[bytes, str]:
    boundary = f"----vant-bench-{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for name, value in fields.items():
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        chunks.append(f"{value}\r\n".encode())
    for field_name, filename, content_type, data in files:
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n".encode()
        )
        chunks.append(data)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _normalize_tools(tool_schemas: list[dict]) -> list[dict]:
    out = []
    for schema in tool_schemas:
        if schema.get("type") == "function" and "function" in schema:
            out.append(schema)
        elif "function" in schema:
            out.append({"type": "function", "function": schema["function"]})
        else:
            out.append({"type": "function", "function": schema})
    return out


class OpenAIHTTPASRAdapter(ASRAdapter):
    """OpenAI-compatible ``/audio/transcriptions`` speech recognizer adapter."""

    def __init__(
        self,
        model: str = "whisper-1",
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        language: str | None = "en",
        timeout: float = 60.0,
        extra_headers: dict[str, str] | None = None,
    ):
        self.model = model
        self.base_url = _resolve_base_url(base_url)
        self.api_key = _resolve_api_key(api_key, api_key_env)
        self.language = language
        self.timeout = float(timeout)
        self.extra_headers = dict(extra_headers or {})

    def transcribe(
        self,
        signal_path_or_tokens: Any,
        sample_rate: int = SAMPLE_RATE,
        metadata: dict | None = None,
    ) -> str:
        if isinstance(signal_path_or_tokens, (str, Path)):
            path = Path(signal_path_or_tokens)
            audio_bytes = path.read_bytes()
            filename = path.name
            mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        else:
            audio_bytes = _waveform_to_wav_bytes(signal_path_or_tokens, sample_rate)
            clip = (metadata or {}).get("clip") or "audio"
            filename = f"{clip}.wav"
            mime = "audio/wav"

        fields = {"model": self.model, "response_format": "json"}
        if self.language:
            fields["language"] = self.language
        body, content_type = _encode_multipart(fields, [("file", filename, mime, audio_bytes)])
        headers = _build_headers(self.api_key, content_type, self.extra_headers)
        raw = _post_bytes(f"{self.base_url}/audio/transcriptions", body, headers, self.timeout)
        text = raw.decode("utf-8", errors="replace").strip()
        if text.startswith("{"):
            parsed = json.loads(text)
            return str(parsed.get("text", "")).strip()
        return text


class OpenAIHTTPToolCallAdapter(ToolCallAdapter):
    """OpenAI-compatible ``/chat/completions`` tool-calling adapter."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.0,
        max_tokens: int = 256,
        timeout: float = 60.0,
        extra_headers: dict[str, str] | None = None,
    ):
        self.model = model
        self.base_url = _resolve_base_url(base_url)
        self.api_key = _resolve_api_key(api_key, api_key_env)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout = float(timeout)
        self.extra_headers = dict(extra_headers or {})

    def predict_calls(self, transcript: str, tool_schemas: list[dict], domain: str) -> list[dict]:
        if not transcript or not transcript.strip():
            return []
        service = DOMAIN_TEXT.get(domain, domain.replace("_", " "))
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": TOOL_SYSTEM_PROMPT.format(service=service)},
                {"role": "user", "content": transcript.strip()},
            ],
        }
        if tool_schemas:
            payload["tools"] = _normalize_tools(tool_schemas)
            payload["tool_choice"] = "auto"

        headers = _build_headers(self.api_key, "application/json", self.extra_headers)
        raw = _post_bytes(
            f"{self.base_url}/chat/completions",
            json.dumps(payload).encode("utf-8"),
            headers,
            self.timeout,
        )
        data = json.loads(raw.decode("utf-8"))
        message = (data.get("choices") or [{}])[0].get("message") or {}

        calls: list[dict] = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name = fn.get("name")
            if not name:
                continue
            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    args = {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}
            calls.append({"function": str(name), "args": args if isinstance(args, dict) else {}})

        if not calls and message.get("content"):
            calls = parse_calls(str(message["content"]))
        return calls


class OpenAIHTTPJudgeAdapter(SemanticJudgeAdapter):
    """OpenAI-compatible ``/chat/completions`` semantic interruption judge with lexical evidence guard."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.0,
        max_tokens: int = 200,
        json_mode: bool = True,
        timeout: float = 60.0,
        extra_headers: dict[str, str] | None = None,
    ):
        self.model = model
        self.base_url = _resolve_base_url(base_url)
        self.api_key = _resolve_api_key(api_key, api_key_env)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.json_mode = bool(json_mode)
        self.timeout = float(timeout)
        self.extra_headers = dict(extra_headers or {})

    def score_response(self, context_text: str, interrupt_text: str, agent_transcript: str) -> JudgeResult:
        if not agent_transcript or not agent_transcript.strip():
            return JudgeResult(INCOHERENT, INCOHERENT, 1, 1)

        new = new_words(context_text, interrupt_text)
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": JUDGE_USER_TEMPLATE.format(
                        context=context_text,
                        interrupt=interrupt_text,
                        new=", ".join(new),
                        text=agent_transcript,
                    ),
                },
            ],
        }
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = _build_headers(self.api_key, "application/json", self.extra_headers)
        raw = _post_bytes(
            f"{self.base_url}/chat/completions",
            json.dumps(payload).encode("utf-8"),
            headers,
            self.timeout,
        )
        data = json.loads(raw.decode("utf-8"))
        content = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        parsed = parse_judge_output(content)
        if parsed is None:
            raise ValueError(f"OpenAIHTTPJudgeAdapter received non-JSON judge output: {content[:200]!r}")
        return self.guarded(
            parsed["label"],
            parsed["evidence_quote"],
            agent_transcript,
            context_text,
            interrupt_text,
            context_quote=parsed["context_quote"],
            relevance=parsed["relevance"],
        )


__all__ = [
    "OpenAIHTTPASRAdapter",
    "OpenAIHTTPJudgeAdapter",
    "OpenAIHTTPToolCallAdapter",
]

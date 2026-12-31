"""Plug-in interfaces (``base``), CPU mock adapters (``mock``), OpenAI-compatible HTTP adapters
(``openai_http``), and cross-platform PyTorch/CTranslate2 adapters (``torch_adapters``).

Heavy-framework modules (``torch_adapters``) are not imported here: import them
by name so core CPU installs stay tiny.
"""

from .base import (ASRAdapter, CodecAdapter, FullDuplexAdapter, FullDuplexOutput, SemanticJudgeAdapter,
                   ToolCallAdapter, TransportAdapter, load_adapter)
from .mock import MockASRAdapter, MockFullDuplexAdapter, MockSemanticJudgeAdapter, MockToolCallAdapter
from .openai_http import OpenAIHTTPASRAdapter, OpenAIHTTPJudgeAdapter, OpenAIHTTPToolCallAdapter

__all__ = [
    "ASRAdapter",
    "CodecAdapter",
    "ToolCallAdapter",
    "TransportAdapter",
    "FullDuplexAdapter",
    "FullDuplexOutput",
    "SemanticJudgeAdapter",
    "load_adapter",
    "MockASRAdapter",
    "MockToolCallAdapter",
    "MockFullDuplexAdapter",
    "MockSemanticJudgeAdapter",
    "OpenAIHTTPASRAdapter",
    "OpenAIHTTPToolCallAdapter",
    "OpenAIHTTPJudgeAdapter",
]

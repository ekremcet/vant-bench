"""Cross-platform PyTorch / CTranslate2 adapters (Linux/x86/CUDA/CPU).

Heavy frameworks (``faster_whisper``, ``torch``, ``transformers``) are imported lazily inside
``__init__`` so that core CPU installs never pay their import cost or fail when uninstalled.
Install with ``pip install -e ".[torch]"``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..perceptual import load_waveform, resample_audio
from .base import SAMPLE_RATE, ASRAdapter


def _need_torch(error: ImportError, pkg: str) -> ImportError:
    return ImportError(
        f"{error}. This cross-platform adapter requires `{pkg}`; install with `pip install -e \".[torch]\"`."
    )


class FasterWhisperAdapter(ASRAdapter):
    """Cross-platform Whisper recognizer backed by ``faster-whisper`` (CTranslate2, CPU or CUDA)."""

    def __init__(
        self,
        model_size: str = "small.en",
        device: str = "auto",
        compute_type: str = "default",
        language: str | None = "en",
        beam_size: int = 1,
        download_root: str | None = None,
    ):
        try:
            from faster_whisper import WhisperModel
        except ImportError as error:
            raise _need_torch(error, "faster-whisper") from error

        kwargs: dict[str, Any] = {"device": device, "compute_type": compute_type}
        if download_root is not None:
            kwargs["download_root"] = download_root
        self.model = WhisperModel(model_size, **kwargs)
        self.model_size = model_size
        self.language = language
        self.beam_size = int(beam_size)

    def transcribe(
        self,
        signal_path_or_tokens: Any,
        sample_rate: int = SAMPLE_RATE,
        metadata: dict | None = None,
    ) -> str:
        import numpy as np

        if isinstance(signal_path_or_tokens, (str, Path)):
            audio_input: Any = str(signal_path_or_tokens)
        else:
            arr = np.asarray(signal_path_or_tokens)
            if arr.ndim != 1 or arr.dtype.kind != "f":
                raise TypeError(
                    "FasterWhisperAdapter expects an audio file path or 1D float waveform "
                    "(decode neural codec tokens to audio first)."
                )
            audio_input = resample_audio(arr.astype(np.float32), sample_rate, 16_000)

        segments, _ = self.model.transcribe(
            audio_input,
            language=self.language,
            beam_size=self.beam_size,
            temperature=0.0,
            condition_on_previous_text=False,
        )
        return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()


class TransformersASRAdapter(ASRAdapter):
    """Cross-platform Hugging Face ``transformers`` ASR pipeline adapter (CPU, CUDA, or MPS)."""

    def __init__(
        self,
        model_id: str = "openai/whisper-small.en",
        device: str | int | None = None,
        torch_dtype: str | None = None,
    ):
        try:
            import torch
            from transformers import pipeline
        except ImportError as error:
            raise _need_torch(error, "torch and transformers") from error

        kwargs: dict[str, Any] = {"task": "automatic-speech-recognition", "model": model_id}
        if device is not None:
            kwargs["device"] = device
        elif torch.cuda.is_available():
            kwargs["device"] = 0
        if torch_dtype is not None:
            kwargs["torch_dtype"] = getattr(torch, torch_dtype) if isinstance(torch_dtype, str) else torch_dtype
        self.pipe = pipeline(**kwargs)
        self.model_id = model_id

    def transcribe(
        self,
        signal_path_or_tokens: Any,
        sample_rate: int = SAMPLE_RATE,
        metadata: dict | None = None,
    ) -> str:
        import numpy as np

        if isinstance(signal_path_or_tokens, (str, Path)):
            audio, sr = load_waveform(signal_path_or_tokens, target_sr=16_000)
            payload = {"array": audio, "sampling_rate": sr}
        else:
            arr = np.asarray(signal_path_or_tokens)
            if arr.ndim != 1 or arr.dtype.kind != "f":
                raise TypeError("TransformersASRAdapter expects an audio file path or 1D float waveform.")
            audio = resample_audio(arr.astype(np.float32), sample_rate, 16_000)
            payload = {"array": audio, "sampling_rate": 16_000}

        result = self.pipe(payload)
        return str(result.get("text", "")).strip()


__all__ = ["FasterWhisperAdapter", "TransformersASRAdapter"]

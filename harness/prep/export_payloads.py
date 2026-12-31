#!/usr/bin/env python3
"""Export pre-encoded PCM and neural codec payloads for the live transport harness.

Run locally after fetching audio clips:

    VANT_BENCH_DATA=data uv run python -m harness.prep.export_payloads

Input: audio dataset under ``VANT_BENCH_DATA`` (``scripts/download_data.py`` fetches it).
Output: ``data/harness_payloads/`` in this work tree (git-ignored):

    manifest.json                   clips, frame counts, formats, checksums
    gate_a/<clip>.wav               24 kHz mono PCM-16: the clip and 1.5 s of silence
    gate_a/<clip>.mimi.npy          Mimi codes, int16 [frames, 32], 12.5 Hz
    gate_a/<clip>.haru.npy          Haru latents on the wire, uint8 [frames, 66], 7.5 Hz
    gate_b/<clip>.<part>.*          the same three files for the context turn and for the interruption turn
    tts/<utt>.*                     the same three files for the 20 utterances of the downlink workload

Wire formats
    Mimi   11 bits for each codebook. The transport packs them (``harness/run/packs.py``):
           32 codebooks = 44 bytes, codebooks 0 to 3 = 6 bytes, codebooks 4 to 31 = 39 bytes.
    Haru   ``int8``: 64 signed bytes and one float16 scale (little endian) = 66 bytes.
           value = byte * scale / 127 (the quantizer of ``vant_bench/channel.py``).

The interruption turn is padded with silence to 6.0 s. The downlink utterances are
recorded speech of 4 s to 10 s from Full-Duplex-Bench v1.5 (file ``input.wav`` of a
clip), cut to the speech span.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from vant_bench.paths import repo_root

ROOT = repo_root()
DATA = Path(os.environ.get("VANT_BENCH_DATA", os.environ.get("STAGE0_DATA", ROOT / "data")))
SAMPLE_RATE = 24_000
STT_REPO = "kyutai/stt-1b-en_fr-mlx"
OUT = Path(os.environ.get("VANT_BENCH_PAYLOADS", os.environ.get("STAGE1_PAYLOADS", ROOT / "data" / "harness_payloads")))


def _resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate:
        return audio.astype(np.float32, copy=False)
    import math
    g = math.gcd(src_rate, dst_rate)
    return resample_poly(audio.astype(np.float32), dst_rate // g, src_rate // g).astype(np.float32)


def _load_audio(path: Path, target_rate: int = SAMPLE_RATE) -> np.ndarray:
    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    return _resample(audio.mean(axis=1), rate, target_rate)
TAIL_SECONDS = 1.5  # Gate A source signal: clip + 1.5 s of silence
FD_WINDOW_SECONDS = 6.0
TTS_UTTERANCES = 20
TTS_MIN_S, TTS_MAX_S = 4.0, 10.0
HARU_LEVELS = 127


def haru_wire(means: np.ndarray) -> np.ndarray:
    """Latent means [T, 64] float32 -> wire bytes [T, 66] (int8 values, float16 scale)."""
    x = np.asarray(means, dtype=np.float32)
    scale = np.abs(x).max(axis=-1, keepdims=True).astype(np.float16)
    safe = np.maximum(scale.astype(np.float32), 1e-8)
    q = np.clip(np.rint(x / safe * HARU_LEVELS), -HARU_LEVELS, HARU_LEVELS).astype(np.int8)
    out = np.zeros((len(x), 66), dtype=np.uint8)
    out[:, :64] = q.view(np.uint8)
    out[:, 64:] = scale.view(np.uint8).reshape(len(x), 2)
    return out


def haru_unwire(wire: np.ndarray) -> np.ndarray:
    """Inverse of :func:`haru_wire` (the receiver side)."""
    wire = np.asarray(wire, dtype=np.uint8)
    q = wire[:, :64].view(np.int8).astype(np.float32)
    scale = np.maximum(wire[:, 64:].copy().view(np.float16).astype(np.float32), 1e-8)
    return q * scale / HARU_LEVELS


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def speech_span(audio: np.ndarray, drop_db: float = 25.0, min_run_s: float = 0.2) -> tuple[float, float]:
    """Start and end of the speech (the rule of ``scripts/download_data.py``)."""
    window = SAMPLE_RATE // 50
    count = len(audio) // window
    level = 20 * np.log10(np.sqrt(np.mean(audio[: count * window].reshape(count, window) ** 2, axis=1) + 1e-12))
    active = level > np.percentile(level, 95) - drop_db
    edges = np.diff(np.concatenate([[0], active.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    keep = (ends - starts) >= int(min_run_s * 50)
    if not keep.any():
        return 0.0, len(audio) / SAMPLE_RATE
    return float(starts[keep][0] / 50), float(ends[keep][-1] / 50)


def tts_sources() -> list[dict]:
    """The first 20 clips (ascending number) of FDB v1.5 whose ``input.wav`` has a speech span of 4 s to 10 s."""
    archive = DATA / "_raw" / "v1.5_user_interruption.zip"
    selected = []
    with zipfile.ZipFile(archive) as z:
        ids = sorted({int(n.split("/")[1]) for n in z.namelist() if n.endswith("/input.wav")})
        for clip in ids:
            data = z.read(f"user_interruption/{clip}/input.wav")
            audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
            audio = _resample(audio.mean(axis=1), rate, SAMPLE_RATE)
            start, end = speech_span(audio)
            if not TTS_MIN_S <= end - start <= TTS_MAX_S:
                continue
            lo = max(0, int((start - 0.1) * SAMPLE_RATE))
            hi = min(len(audio), int((end + 0.3) * SAMPLE_RATE))
            selected.append({"id": f"tts_{len(selected):02d}", "source": f"fdb_v1.5_user_interruption/{clip}/input",
                             "audio": audio[lo:hi]})
            if len(selected) == TTS_UTTERANCES:
                break
    if len(selected) < TTS_UTTERANCES:
        raise RuntimeError(f"only {len(selected)} utterances of {TTS_MIN_S} s to {TTS_MAX_S} s")
    return selected


def main() -> None:
    items: list[dict] = []  # (set, id, part, audio)
    for clip in json.loads((DATA / "cascaded" / "manifest.json").read_text()):
        audio = _load_audio(DATA / clip["file"])
        audio = np.concatenate([audio, np.zeros(int(TAIL_SECONDS * SAMPLE_RATE), np.float32)])
        items.append({"set": "gate_a", "id": clip["id"], "name": clip["id"], "audio": audio,
                      "speech_seconds": clip["seconds"], "domain": clip.get("domain", "")})
    for clip in json.loads((DATA / "fullduplex" / "manifest.json").read_text())["clips"]:
        context = _load_audio(DATA / clip["context_file"])
        interrupt = _load_audio(DATA / clip["interrupt_file"])
        window = np.zeros(int(FD_WINDOW_SECONDS * SAMPLE_RATE), np.float32)
        turn = interrupt[: len(window)]
        window[: len(turn)] = turn
        items.append({"set": "gate_b", "id": clip["id"], "name": f"{clip['id']}.context", "audio": context,
                      "speech_seconds": clip["context_seconds"], "part": "context"})
        items.append({"set": "gate_b", "id": clip["id"], "name": f"{clip['id']}.interrupt", "audio": window,
                      "speech_seconds": clip["interrupt_seconds"], "part": "interrupt"})
    for utt in tts_sources():
        items.append({"set": "tts", "id": utt["id"], "name": utt["id"], "audio": utt["audio"],
                      "speech_seconds": round(len(utt["audio"]) / SAMPLE_RATE, 3), "source": utt["source"]})

    for item in items:
        path = OUT / item["set"] / f"{item['name']}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        pcm = np.clip(item["audio"], -1.0, 1.0)
        sf.write(str(path), pcm, SAMPLE_RATE, subtype="PCM_16")
        # All codecs encode the PCM-16 signal that the Opus encoder on the harness reads.
        item["audio"] = sf.read(str(path), dtype="float32")[0]

    try:
        from huggingface_hub import hf_hub_download  # noqa: F401
        import moshi_mlx  # type: ignore  # noqa: F401
        import haru_mlx  # type: ignore  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            f"export_payloads: PCM WAVs written to {OUT}, but Mimi/Haru neural token export requires "
            f"optional codec packages (moshi_mlx, haru_mlx): {exc}"
        ) from exc

    raise SystemExit(
        f"export_payloads: PCM WAVs written to {OUT}. Supply a Mimi/Haru encoder adapter to also write .mimi.npy/.haru.npy."
    )


if __name__ == "__main__":
    main()

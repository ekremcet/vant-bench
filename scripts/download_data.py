#!/usr/bin/env python3
"""Fetch the deterministic Stage 0 benchmark subsets into ``data/`` (git-ignored).

    data/cascaded/    Gate A: disfluent human speech with reference text and entities
    data/fullduplex/  Gate B: user-interruption clips and one reference voice clip
    data/PROVENANCE.json  exact sources, checksums and selection rules

Cascaded subset
    Preferred: Full-Duplex-Bench v3 (public Google Drive archive). Each clip is
    one spoken user query; the reference text is the scripted user turn and the
    entities are the arguments of the expected tool calls.
    Fallback (when the v3 archive cannot be downloaded): 40 clips of
    Full-Duplex-Bench v1.5 from the Hugging Face mirror and 30 utterances of
    LibriSpeech test-clean.

Full-duplex subset
    30 clips of Full-Duplex-Bench v1.0 "synthetic user interruption" (context
    turn and interruption turn as separate files) and one LibriSpeech
    test-clean utterance of 6 to 10 s as the voice reference.

Nothing here is committed: the script only writes below ``data/``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("STAGE0_DATA", ROOT / "data"))
RAW = DATA / "_raw"
RATE = 24_000

FDB_V3 = {
    "name": "Full-Duplex-Bench v3 (fdb_v3_data_released.zip)",
    "url": "https://drive.usercontent.google.com/download?id=1SO_4MTazWQ_jvCx0dtmpQ-t40bdd07yz&export=download&confirm=t",
    "file": "fdb_v3_data_released.zip",
    "sha256": "37545bd896f81718136598cf5be25d42ea9aa22efcd91f58370938d05d7d672f",
    "license": "see the Full-Duplex-Bench repository (v3 data release)",
}
HF_MIRROR = "zhaochenyang20/full-duplex-bench"
HF_REVISION = "800e9b2d5493880fdd9e3396e9586344ed707ea8"
FDB_V10_INTERRUPT = {
    "name": "Full-Duplex-Bench v1.0 synthetic_user_interruption",
    "url": f"https://huggingface.co/datasets/{HF_MIRROR}/resolve/{HF_REVISION}/v1.0/synthetic_user_interruption.zip",
    "file": "v1.0_synthetic_user_interruption.zip",
    "sha256": "279d258e16c5b09a4ed1abd19ecf0c992935968a55d732d151218b82c35480de",
    "license": "MIT",
}
FDB_V15_INTERRUPT = {
    "name": "Full-Duplex-Bench v1.5 user_interruption",
    "url": f"https://huggingface.co/datasets/{HF_MIRROR}/resolve/{HF_REVISION}/v1.5/user_interruption.zip",
    "file": "v1.5_user_interruption.zip",
    "sha256": "0560418f1d02e9d73a6136b24efac803daa63a2056d3f0d539a901fe9a70912e",
    "license": "MIT",
}
LIBRISPEECH_ROWS = (
    "https://datasets-server.huggingface.co/rows?dataset=openslr%2Flibrispeech_asr"
    "&config=clean&split=test&offset={offset}&length={length}"
)

CASCADED_CLIPS = 40
CASCADED_MAX_SPAN_S = 25.0
FULLDUPLEX_CLIPS = 30


def log(message: str) -> None:
    print(f"[download_data] {message}", flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(source: dict) -> Path:
    """Download one archive into ``data/_raw`` and check its SHA-256."""
    RAW.mkdir(parents=True, exist_ok=True)
    target = RAW / source["file"]
    if not target.exists():
        log(f"downloading {source['name']}")
        request = urllib.request.Request(source["url"], headers={"User-Agent": "stage0-gate/1.0"})
        partial = target.with_suffix(".part")
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as file:
            for block in iter(lambda: response.read(1 << 20), b""):
                file.write(block)
        partial.rename(target)
    actual = sha256(target)
    if actual != source["sha256"]:
        raise RuntimeError(f"{target.name}: SHA-256 {actual} does not match the expected {source['sha256']}")
    if not zipfile.is_zipfile(target):
        raise RuntimeError(f"{target.name} is not a zip archive")
    return target


def read_audio(data: bytes) -> tuple[np.ndarray, int]:
    """Audio bytes -> mono float32 at 24 kHz, and the source rate."""
    audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if rate != RATE:
        g = math.gcd(rate, RATE)
        mono = resample_poly(mono, RATE // g, rate // g).astype(np.float32)
    return mono, rate


def write_wav(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(audio, -1.0, 1.0), RATE, subtype="PCM_16")


def speech_span(audio: np.ndarray, rate: int = RATE, drop_db: float = 25.0, min_run_s: float = 0.2) -> tuple[float, float]:
    """Start and end (seconds) of the speech in a clip.

    A 20 ms window is active when its level is within ``drop_db`` of the clip's
    95th percentile level; runs shorter than ``min_run_s`` are ignored.
    """
    window = rate // 50
    count = len(audio) // window
    level = 20 * np.log10(np.sqrt(np.mean(audio[: count * window].reshape(count, window) ** 2, axis=1) + 1e-12))
    active = level > np.percentile(level, 95) - drop_db
    edges = np.diff(np.concatenate([[0], active.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    keep = (ends - starts) >= int(min_run_s * 50)
    if not keep.any():
        return 0.0, len(audio) / rate
    return float(starts[keep][0] / 50), float(ends[keep][-1] / 50)


# ------------------------------------------------------------------ cascaded


def cascaded_from_v3(archive: Path) -> tuple[list[dict], dict]:
    """40 clips of FDB v3: speech span <= 25 s, round robin over the four domains."""
    with zipfile.ZipFile(archive) as z:
        ids = sorted(
            {n.split("/")[1] for n in z.namelist() if n.endswith("/metadata.json") and not n.startswith("__MACOSX")}
        )
        candidates: dict[str, list[dict]] = {}
        for clip_id in ids:
            meta = json.loads(z.read(f"fdb_v3_data_released/{clip_id}/metadata.json"))
            audio, source_rate = read_audio(z.read(f"fdb_v3_data_released/{clip_id}/input.wav"))
            start, end = speech_span(audio)
            if end - start > CASCADED_MAX_SPAN_S or len(meta["dialogue"]) != 1:
                continue
            lo = max(0, int((start - 0.5) * RATE))
            hi = min(len(audio), int((end + 1.5) * RATE))
            entities = [
                str(value)
                for call in meta.get("expected_tool_calls", [])
                for value in call.get("args", {}).values()
                if not str(value).startswith("$")
            ]
            candidates.setdefault(meta["domain"], []).append(
                {
                    "id": clip_id,
                    "source": "fdb_v3",
                    "domain": meta["domain"],
                    "difficulty": meta["difficulty"],
                    "disfluency_features": meta.get("disfluency_features", []),
                    "text": meta["dialogue"][0]["user"],
                    "entities": entities,
                    "source_rate": source_rate,
                    "source_seconds": round(len(audio) / RATE, 3),
                    "trim_seconds": [round(lo / RATE, 3), round(hi / RATE, 3)],
                    "seconds": round((hi - lo) / RATE, 3),
                    "_audio": audio[lo:hi],
                }
            )
    # Round robin over the domains (sorted), clips in id order inside a domain.
    selected: list[dict] = []
    domains = sorted(candidates)
    index = 0
    while len(selected) < CASCADED_CLIPS and any(candidates[d] for d in domains):
        queue = candidates[domains[index % len(domains)]]
        if queue:
            selected.append(queue.pop(0))
        index += 1
    for item in selected:
        item["file"] = f"cascaded/{item['id']}.wav"
        write_wav(DATA / item["file"], item.pop("_audio"))
    rule = (
        f"FDB v3 clips with one user turn and a detected speech span <= {CASCADED_MAX_SPAN_S} s; round robin over "
        f"the domains in sorted order, clip ids in sorted order; first {CASCADED_CLIPS}. Each clip is cut to "
        "[speech start - 0.5 s, speech end + 1.5 s], mixed to mono and resampled to 24 kHz. Reference text: the "
        "scripted user turn. Entities: argument values of the expected tool calls."
    )
    return selected, {"sources": [FDB_V3], "selection": rule}


def librispeech_rows(offset: int, length: int) -> list[dict]:
    with urllib.request.urlopen(LIBRISPEECH_ROWS.format(offset=offset, length=length), timeout=120) as response:
        return [row["row"] for row in json.load(response)["rows"]]


def librispeech_audio(row: dict) -> np.ndarray:
    with urllib.request.urlopen(row["audio"][0]["src"], timeout=120) as response:
        return read_audio(response.read())[0]


def cascaded_fallback() -> tuple[list[dict], dict]:
    """40 clips of FDB v1.5 (mirror) and 30 LibriSpeech test-clean utterances."""
    selected: list[dict] = []
    archive = fetch(FDB_V15_INTERRUPT)
    with zipfile.ZipFile(archive) as z:
        ids = sorted({int(n.split("/")[1]) for n in z.namelist() if n.endswith("/metadata.json")})[:40]
        for clip in ids:
            text = json.loads(z.read(f"user_interruption/{clip}/clean_input.json"))["text"]
            audio, source_rate = read_audio(z.read(f"user_interruption/{clip}/clean_input.wav"))
            start, end = speech_span(audio)
            lo, hi = max(0, int((start - 0.5) * RATE)), min(len(audio), int((end + 1.5) * RATE))
            item = {
                "id": f"fdb15_{clip:03d}", "source": "fdb_v1.5_user_interruption/clean_input", "text": text,
                "entities": [], "source_rate": source_rate, "seconds": round((hi - lo) / RATE, 3),
                "file": f"cascaded/fdb15_{clip:03d}.wav",
            }
            write_wav(DATA / item["file"], audio[lo:hi])
            selected.append(item)
    for row in librispeech_rows(0, 30):
        audio = librispeech_audio(row)
        item = {
            "id": f"ls_{row['id']}", "source": "openslr/librispeech_asr clean/test", "text": row["text"].lower(),
            "entities": [], "source_rate": 16000, "seconds": round(len(audio) / RATE, 3),
            "file": f"cascaded/ls_{row['id']}.wav",
        }
        write_wav(DATA / item["file"], audio)
        selected.append(item)
    rule = (
        "Fallback: FDB v1.5 user_interruption clean_input of the 40 lowest clip numbers (reference text from "
        "clean_input.json) and the first 30 rows of LibriSpeech test-clean."
    )
    sources = [FDB_V15_INTERRUPT, {"name": "openslr/librispeech_asr (clean, test)", "license": "CC BY 4.0"}]
    return selected, {"sources": sources, "selection": rule}


# ---------------------------------------------------------------- fullduplex


def fullduplex(archive: Path) -> tuple[list[dict], dict]:
    selected: list[dict] = []
    with zipfile.ZipFile(archive) as z:
        ids = sorted({int(n.split("/")[1]) for n in z.namelist() if n.endswith("/interrupt.json")})
        step = len(ids) // FULLDUPLEX_CLIPS
        for clip in ids[::step][:FULLDUPLEX_CLIPS]:
            base = f"synthetic_user_interruption/{clip}"
            meta = json.loads(z.read(f"{base}/interrupt.json"))[0]
            context, _ = read_audio(z.read(f"{base}/context.wav"))
            interrupt, _ = read_audio(z.read(f"{base}/interrupt.wav"))
            name = f"fdb10_int_{clip:03d}"
            write_wav(DATA / "fullduplex" / name / "context.wav", context)
            write_wav(DATA / "fullduplex" / name / "interrupt.wav", interrupt)
            selected.append(
                {
                    "id": name,
                    "source": "fdb_v1.0_synthetic_user_interruption",
                    "context_text": meta["context"],
                    "interrupt_text": meta["interrupt"],
                    "context_seconds": round(len(context) / RATE, 3),
                    "interrupt_seconds": round(len(interrupt) / RATE, 3),
                    "context_file": f"fullduplex/{name}/context.wav",
                    "interrupt_file": f"fullduplex/{name}/interrupt.wav",
                }
            )
    rule = (
        f"FDB v1.0 synthetic_user_interruption: clip numbers in ascending order, every {step}th clip, first "
        f"{FULLDUPLEX_CLIPS}. Files context.wav and interrupt.wav, mono 24 kHz."
    )
    return selected, {"sources": [FDB_V10_INTERRUPT], "selection": rule}


def reference_voice() -> dict:
    """First LibriSpeech test-clean utterance of 6 to 10 s."""
    for row in librispeech_rows(0, 20):
        audio = librispeech_audio(row)
        seconds = len(audio) / RATE
        if 6.0 <= seconds <= 10.0:
            write_wav(DATA / "fullduplex" / "reference_voice.wav", audio)
            return {
                "id": row["id"],
                "source": "openslr/librispeech_asr (clean, test), LibriVox recording (public domain)",
                "text": row["text"],
                "seconds": round(seconds, 3),
                "file": "fullduplex/reference_voice.wav",
            }
    raise RuntimeError("no LibriSpeech utterance of 6 to 10 s in the first 20 rows")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--force-fallback", action="store_true", help="skip FDB v3 and use the fallback subset")
    args = parser.parse_args()

    provenance: dict = {"sample_rate": RATE}
    cascaded_items = None
    if not args.force_fallback:
        try:
            cascaded_items, info = cascaded_from_v3(fetch(FDB_V3))
            info["path"] = "preferred (FDB v3)"
        except Exception as error:  # blocked download, quota page, checksum mismatch
            log(f"FDB v3 not available ({error}); using the fallback subset")
    if cascaded_items is None:
        cascaded_items, info = cascaded_fallback()
        info["path"] = "fallback (FDB v1.5 mirror + LibriSpeech test-clean)"
    (DATA / "cascaded").mkdir(parents=True, exist_ok=True)
    (DATA / "cascaded" / "manifest.json").write_text(json.dumps(cascaded_items, indent=1))
    provenance["cascaded"] = {**info, "clips": len(cascaded_items)}
    log(f"cascaded: {len(cascaded_items)} clips, {sum(i['seconds'] for i in cascaded_items):.0f} s ({info['path']})")

    duplex_items, info = fullduplex(fetch(FDB_V10_INTERRUPT))
    voice = reference_voice()
    (DATA / "fullduplex" / "manifest.json").write_text(json.dumps({"clips": duplex_items, "voice": voice}, indent=1))
    provenance["fullduplex"] = {**info, "clips": len(duplex_items), "reference_voice": voice}
    log(f"fullduplex: {len(duplex_items)} clips, reference voice {voice['id']} ({voice['seconds']} s)")

    (DATA / "PROVENANCE.json").write_text(json.dumps(provenance, indent=1))
    log(f"wrote {DATA / 'PROVENANCE.json'}")


if __name__ == "__main__":
    sys.exit(main())

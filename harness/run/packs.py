#!/usr/bin/env python3
"""Builds the payload packs of the transport harness from the exported payloads.

Run on the harness machine (it encodes Opus with libopus 1.6.1 for Linux):

    VANT_BENCH_OPUS_LIB=/opt/vant-bench/third_party/opus/build/libopus.so \
        python -m harness.run.packs --payloads /opt/vant-bench/payloads/harness_payloads \
        --out /opt/vant-bench/packs

A pack is the send schedule of one arm for one session: a JSON header (tracks, MOQT
delivery of each track, utterances) and one record for each frame (track, clip or
utterance, frame number, send time, payload). ``voicebench`` reads it
(``harness/voicebench/src/util.rs``). A session file (``<session>.session.json``) gives
the clips of the session and the frame numbers of each clip.

Sessions
    casc        40 cascaded clips (each with its 1.5 s of silence), one after the other
    fd          30 full-duplex interruption turns, each in a window of 6 s
    casc_short  8 cascaded clips (2 for each domain), for the congestion cells
    fd_short    10 full-duplex interruption turns, for the congestion cells
    tts         20 utterances of the downlink workload, with barge-in events

Additional packetization and MOQT-grouping packs:
    <session>__opus_<adapted mode>__plain    Opus at a lower rate and a packet time of 20, 40, or 60 ms
    casc__opus_plc__stream1500g<K>           MOQT: K Opus frames of 20 ms on one stream (K = 2, 4)

The Opus encoder has no input from the network, thus the packets of a pack are the
packets that an encoder in the sender process makes.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path

import numpy as np
import soundfile as sf

FRAME_US = {"opus": 20_000, "mimi": 80_000, "haru": 400_000 / 3}  # 133.33 ms; Opus: the default packet time
MIMI_BITS = 11
CLIP_GAP_US = 200_000
TTS_GAP_US = 2_500_000
TTS_RTF = 0.2  # generation at 5 times real time
BARGE_IN_MS = (-1, 1500, 3000, 5000)  # by utterance number modulo 4
OPUS_MODES = ("opus_plc", "opus_lbrr", "opus_red1", "opus_dred", "opus_dred_nofec")
# Stage 5: the adapted Opus modes of ``src.opus_codec.ADAPTED`` (the same order).
ADAPTED_OPUS_MODES = ("opus_12k_20ms", "opus_12k_40ms", "opus_16k_60ms", "opus_12k_lbrr_40ms", "opus_16k_lbrr_40ms",
                      "opus_dred_low_60ms")
GROUP_FRAMES = (2, 4)  # Stage 5: Opus frames on one MOQT stream
GROUP_DEADLINE_MS = 1500
RED_PT = 111  # payload type of the Opus blocks in an RFC 2198 payload


# ------------------------------------------------------------------ payload formats

def pack_bits(codes: np.ndarray) -> bytes:
    """One Mimi frame: 11 bits for each codebook, most significant bit first, padded to bytes."""
    value = 0
    for code in codes:
        value = (value << MIMI_BITS) | int(code)
    bits = MIMI_BITS * len(codes)
    pad = -bits % 8
    return (value << pad).to_bytes((bits + pad) // 8, "big")


def unpack_bits(data: bytes, count: int) -> np.ndarray:
    bits = MIMI_BITS * count
    value = int.from_bytes(data, "big") >> (len(data) * 8 - bits)
    return np.array([(value >> (MIMI_BITS * (count - 1 - i))) & 0x7FF for i in range(count)], dtype=np.int16)


def red_payload(primary: bytes, redundant: bytes | None, ticks: int = 960) -> bytes:
    """RFC 2198 payload with one redundant block (the packet before, 20 ms = 960 ticks)."""
    if redundant is None or len(redundant) > 1023:
        return bytes([RED_PT]) + primary
    header = (1 << 31) | (RED_PT << 24) | (ticks << 10) | len(redundant)
    return struct.pack(">I", header) + bytes([RED_PT]) + redundant + primary


def red_split(payload: bytes) -> tuple[bytes, bytes | None]:
    """Inverse of :func:`red_payload`: (primary block, redundant block or None)."""
    if payload[0] & 0x80:
        length = struct.unpack(">I", payload[:4])[0] & 0x3FF
        return payload[5 + length:], payload[5:5 + length]
    return payload[1:], None


# ------------------------------------------------------------------ pack files

def write_pack(path: Path, header: dict, records: list[tuple[int, int, int, int, bytes]]) -> None:
    """``records``: (track, utt, seq, t_us, payload), in the order of the send times."""
    head = json.dumps(header).encode()
    with path.open("wb") as file:
        file.write(b"VBP1" + struct.pack("<I", len(head)) + head)
        for track, utt, seq, t_us, payload in records:
            file.write(struct.pack("<BBHIQI", track, 0, utt, seq, t_us, len(payload)) + payload)


def read_pack(path: Path) -> tuple[dict, list[tuple[int, int, int, int, bytes]]]:
    data = path.read_bytes()
    assert data[:4] == b"VBP1", path
    size = struct.unpack_from("<I", data, 4)[0]
    header = json.loads(data[8:8 + size])
    at = 8 + size
    records = []
    while at < len(data):
        track, _, utt, seq, t_us, length = struct.unpack_from("<BBHIQI", data, at)
        at += 20
        records.append((track, utt, seq, t_us, data[at:at + length]))
        at += length
    return header, records


def track(name: str, priority: int = 128, delivery: str = "stream", deadline_ms: int = 0, group: str = "frame",
          group_frames: int = 1) -> dict:
    """``group_frames`` > 1: that number of frames is one MOQT group on one stream (the key is absent for 1)."""
    out = {"name": name, "priority": priority, "delivery": delivery, "deadline_ms": deadline_ms, "group": group}
    if group_frames > 1:
        out["group_frames"] = group_frames
    return out


# Track layouts. ``D`` in a name is the deadline in ms of the bounded-retransmit stream.
def layouts(deadline: int) -> dict[str, list[dict]]:
    return {
        "plain": [track("audio")],  # WebSocket and WebRTC carry one stream
        f"stream{deadline}": [track("audio", 128, "stream", deadline)],
        "dgram": [track("audio", 128, "datagram")],
        f"split{deadline}": [track("a", 1, "stream", deadline), track("b", 128, "datagram")],
    }


LAYOUT_NAME = re.compile(r"(plain|dgram|stream|split)(\d*)(?:g(\d+))?")


def parse_layout(layout: str) -> tuple[str, int, int]:
    """(kind, deadline in ms, frames in one group) of a layout name: ``stream1500``, ``stream1500g4``, ``dgram``."""
    match = LAYOUT_NAME.fullmatch(layout)
    if not match:
        raise ValueError(f"unknown layout {layout!r}")
    return match.group(1), int(match.group(2) or 0), int(match.group(3) or 1)


def layout_tracks(layout: str) -> list[dict]:
    """Tracks of a layout. ``stream<D>g<K>``: one stream track with K frames in each group."""
    kind, deadline, frames = parse_layout(layout)
    if frames == 1:
        return layouts(deadline)[layout]
    if kind != "stream":
        raise ValueError(f"{layout!r}: only a stream track has groups of more than one frame")
    return [track("audio", 128, "stream", deadline, group_frames=frames)]


def group_object(seq: int, group_frames: int) -> tuple[int, int]:
    """MOQT (group ID, object ID) of frame ``seq`` of a track with ``group_frames`` frames in each group."""
    return seq // group_frames, seq % group_frames


def frame_us_of(variant: str, family: str) -> float:
    """Frame time of a payload variant in microseconds (the packet time of an Opus mode)."""
    if family == "opus":
        from vant_bench import opus_codec

        return opus_codec.OpusConfig.for_mode(variant).frame_ms * 1000
    return FRAME_US[family]


# ------------------------------------------------------------------ sessions

class Payloads:
    def __init__(self, root: Path):
        self.root = root
        self.manifest = json.loads((root / "manifest.json").read_text())
        self.items = {item["name"]: item for item in self.manifest["items"]}

    def pcm(self, item: dict) -> np.ndarray:
        return sf.read(str(self.root / item["set"] / f"{item['name']}.wav"), dtype="float32")[0]

    def mimi(self, item: dict) -> np.ndarray:
        return np.load(self.root / item["set"] / f"{item['name']}.mimi.npy")

    def haru(self, item: dict) -> np.ndarray:
        return np.load(self.root / item["set"] / f"{item['name']}.haru.npy")


def session_items(payloads: Payloads, session: str) -> list[dict]:
    items = payloads.manifest["items"]
    gate_a = [i for i in items if i["set"] == "gate_a"]
    gate_b = [i for i in items if i["set"] == "gate_b" and i.get("part") == "interrupt"]
    if session == "casc":
        return gate_a
    if session == "casc_short":
        chosen, count = [], {}
        for item in gate_a:
            if count.get(item["domain"], 0) < 2:
                chosen.append(item)
                count[item["domain"]] = count.get(item["domain"], 0) + 1
        return chosen
    if session == "casc_120s":
        # 9 balanced Gate A clips (~117.4 s on the 400 ms grid): every clip finishes cleanly inside 120 s.
        by_dom: dict[str, list[dict]] = {}
        for item in gate_a:
            by_dom.setdefault(item["domain"], []).append(item)
        for d in by_dom:
            by_dom[d].sort(key=lambda x: x["seconds"])
        cand = []
        for k in range(3):
            for d in ("ecommerce_support", "finance_billing", "housing_location", "travel_identity"):
                if k < len(by_dom.get(d, [])):
                    cand.append(by_dom[d][k])
        chosen, cursor = [], 0
        for item in cand:
            end = cursor + int(round(item["seconds"] * 1e6))
            if end <= 119_500_000:
                chosen.append(item)
                cursor = end + CLIP_GAP_US
                cursor = -(-cursor // 400_000) * 400_000
        return chosen
    if session == "fd":
        return gate_b
    if session == "fd_short":
        return gate_b[:10]
    if session == "tts":
        return [i for i in items if i["set"] == "tts"]
    raise ValueError(session)


def clip_starts(items: list[dict], gap_us: int) -> list[int]:
    """Start time of each clip in the session, on a grid of 400 ms (a common multiple of all frame times)."""
    starts, cursor = [], 0
    for item in items:
        starts.append(cursor)
        cursor += int(round(item["seconds"] * 1e6)) + gap_us
        cursor = -(-cursor // 400_000) * 400_000
    return starts


def codec_frames(payloads: Payloads, item: dict, variant: str) -> tuple[str, list[list[bytes]]]:
    """Frames of one clip for one payload variant: (codec family, one list of frames for each track)."""
    if variant.startswith("opus_"):
        from vant_bench import opus_codec

        encoded = opus_codec.encode(payloads.pcm(item), variant)
        packets = encoded.packets
        if variant == "opus_red1":
            packets = [red_payload(p, packets[i - 1] if i else None) for i, p in enumerate(packets)]
        return "opus", [packets]
    if variant.startswith("mimi"):
        codes = payloads.mimi(item)
        count = 8 if variant.startswith("mimi8") else 32
        if variant.endswith("_split"):
            return "mimi", [[pack_bits(f[:4]) for f in codes], [pack_bits(f[4:count]) for f in codes]]
        return "mimi", [[pack_bits(f[:count]) for f in codes]]
    if variant.startswith("haru"):
        wire = payloads.haru(item)
        frames = [bytes(f) for f in wire]
        if variant == "haru_dup1":
            frames = [f + (frames[i - 1] if i else b"") for i, f in enumerate(frames)]
        return "haru", [frames]
    raise ValueError(variant)


def build_session(payloads: Payloads, session: str, out: Path, plans: list[tuple[str, str, str]]) -> None:
    """``plans``: (payload variant, layout name, pacing) for each pack of the session."""
    items = session_items(payloads, session)
    tts = session == "tts"
    starts = clip_starts(items, TTS_GAP_US if tts else CLIP_GAP_US)
    info = {"session": session, "seconds": (starts[-1] + items[-1]["seconds"] * 1e6) / 1e6, "clips": []}
    for index, (item, start) in enumerate(zip(items, starts)):
        clip = {"index": index, "id": item["id"], "name": item["name"], "start_us": start,
                "seconds": item["seconds"], "speech_seconds": item["speech_seconds"]}
        if tts:
            barge = BARGE_IN_MS[index % len(BARGE_IN_MS)]
            clip["bargein_ms"] = barge if barge < (item["seconds"] - 0.5) * 1000 else -1
        info["clips"].append(clip)
    cache: dict[str, list[tuple[str, list[list[bytes]]]]] = {}
    for variant, layout, pacing in plans:
        if variant not in cache:
            cache[variant] = [codec_frames(payloads, item, variant) for item in items]
        family = cache[variant][0][0]
        frame_us = frame_us_of(variant, family)
        tracks = layout_tracks(layout)
        if tts:
            tracks = [dict(t, group="utt") for t in tracks]
        records = []
        seq = [0] * len(tracks)
        for index, start in enumerate(starts):
            per_track = cache[variant][index][1]
            assert len(per_track) == len(tracks), (variant, layout)
            for number in range(len(per_track[0])):
                step = frame_us * (TTS_RTF if pacing == "burst" else 1.0)
                t_us = start + int(round(number * step))
                for t, frames in enumerate(per_track):
                    records.append((t, index, seq[t] + number, t_us, frames[number]))
            for t, frames in enumerate(per_track):
                seq[t] += len(frames)
        records.sort(key=lambda r: (r[3], r[0]))
        header = {
            "session": session, "variant": variant, "layout": layout, "pacing": pacing, "family": family,
            "frame_us": frame_us, "tracks": tracks,
            "rtp_mime": "audio/red" if variant == "opus_red1" else "audio/opus",
            "utts": [{"bargein_ms": clip.get("bargein_ms", -1)} for clip in info["clips"]] if tts else [],
        }
        name = f"{session}__{variant}__{layout}" + ("" if pacing == "real" else f"__{pacing}")
        write_pack(out / f"{name}.vbp", header, records)
        info.setdefault("frames", {})[variant] = [len(per[0]) for _, per in cache[variant]]
        payload_bytes = sum(len(r[4]) for r in records)
        print(f"[packs] {name}: {len(records)} records, {payload_bytes * 8 / info['seconds'] / 1000:.2f} kbit/s of payload")
    (out / f"{session}.session.json").write_text(json.dumps(info, indent=1))


def uplink_plans(deadlines: tuple[int, ...], families: str) -> list[tuple[str, str, str]]:
    """The packs of an uplink session. ``families``: ``casc`` or ``fd``."""
    plans = [(mode, "plain", "real") for mode in OPUS_MODES]
    plans += [("opus_plc", f"stream{d}", "real") for d in deadlines]
    mimi = ("mimi32",) if families == "casc" else ("mimi8", "mimi32")
    main = deadlines[1] if families == "casc" else deadlines[-1]
    for name in mimi:
        plans += [(f"{name}_split", f"split{main}", "real"), (f"{name}_uniform", "dgram", "real")]
    plans += [("mimi32_uniform", f"stream{main}", "real")] if families == "casc" else []
    plans += [("haru_int8", f"stream{main}", "real"), ("haru_int8", "dgram", "real"), ("haru_dup1", "dgram", "real")]
    return plans


def stage5_plans(families: str) -> list[tuple[str, str, str]]:
    """The added packs of Stage 5 for an uplink session: adapted Opus, and grouped MOQT streams (cascaded)."""
    plans = [(mode, "plain", "real") for mode in ADAPTED_OPUS_MODES]
    if families == "casc":
        plans += [("opus_plc", f"stream{GROUP_DEADLINE_MS}g{frames}", "real") for frames in GROUP_FRAMES]
    return plans


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--payloads", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sessions", nargs="*", default=["casc", "fd", "casc_short", "fd_short", "tts"])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    payloads = Payloads(args.payloads)
    for session in args.sessions:
        if session.startswith("casc"):
            plans = uplink_plans((500, 1500, 5000), "casc") + stage5_plans("casc")
        elif session.startswith("fd"):
            plans = uplink_plans((160, 240), "fd") + stage5_plans("fd")
        else:
            plans = [("opus_plc", "plain", "real"), ("opus_dred", "plain", "real")]
            plans += [(v, "stream0", "burst") for v in ("opus_plc", "mimi32_uniform", "haru_int8")]
        build_session(payloads, session, args.out, plans)


if __name__ == "__main__":
    main()

"""Readers for the records of a run: event logs of ``voicebench``, packs, probe records."""

from __future__ import annotations

import json
import struct
from functools import lru_cache
from pathlib import Path

import numpy as np

EVENT = np.dtype([("kind", "u1"), ("track", "u1"), ("utt", "<u2"), ("seq", "<u4"), ("t1", "<u8"), ("t2", "<u8"),
                  ("a", "<u4"), ("b", "<u4")])
SEND, RECV, STREAM_DONE, FLUSH_RECV, RESET_RECV, MIC_SEND, MIC_RECV, CANCEL, SKIP, READY, SEND_FAIL, MODE_SWITCH, TELEMETRY, NACK_SEND, NACK_RECV, RTX_SEND, RTX_EXPIRED = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18)
NO_UTT = 0xFFFF
PROBE = np.dtype([("seq", "<u4"), ("pad", "<u4"), ("send", "<u8"), ("recv", "<u8")])


def events(path: Path) -> np.ndarray:
    if not path.exists():
        return np.zeros(0, dtype=EVENT)
    data = path.read_bytes()
    return np.frombuffer(data[: len(data) // EVENT.itemsize * EVENT.itemsize], dtype=EVENT)


def probe(path: Path) -> np.ndarray:
    if not path.exists():
        return np.zeros(0, dtype=PROBE)
    data = path.read_bytes()
    return np.frombuffer(data[: len(data) // PROBE.itemsize * PROBE.itemsize], dtype=PROBE)


class Pack:
    """Index of a pack: one row for each frame, in the order of the file."""

    def __init__(self, path: Path, payloads: bool = False):
        data = path.read_bytes()
        assert data[:4] == b"VBP1", path
        size = struct.unpack_from("<I", data, 4)[0]
        self.header = json.loads(data[8 : 8 + size])
        at = 8 + size
        rows, self.payloads = [], []
        while at < len(data):
            track, _, utt, seq, t_us, length = struct.unpack_from("<BBHIQI", data, at)
            at += 20
            rows.append((track, utt, seq, t_us, length))
            if payloads:
                self.payloads.append(data[at : at + length])
            at += length
        self.rows = np.array(rows, dtype=[("track", "u1"), ("utt", "<u2"), ("seq", "<u4"), ("t_us", "<u8"), ("size", "<u4")])
        self.tracks = self.header["tracks"]
        self.frame_us = float(self.header["frame_us"])

    def track(self, index: int) -> np.ndarray:
        """Rows of one track, in the order of the frame numbers."""
        rows = self.rows[self.rows["track"] == index]
        return rows[np.argsort(rows["seq"], kind="stable")]

    def track_payloads(self, index: int) -> list[bytes]:
        order = [i for i in range(len(self.rows)) if self.rows["track"][i] == index]
        order.sort(key=lambda i: self.rows["seq"][i])
        return [self.payloads[i] for i in order]


@lru_cache(maxsize=64)
def load_pack(path: str, payloads: bool = False) -> Pack:
    return Pack(Path(path), payloads)


def arrivals(pack: Pack, received: np.ndarray, track: int) -> np.ndarray:
    """First receive time (ns) of each frame of a track; 0 = not received.

    The MOQT carrier of an utterance stream gives (utterance, frame in the utterance);
    all other carriers give the frame number of the session.
    """
    rows = pack.track(track)
    out = np.zeros(len(rows), dtype=np.uint64)
    got = received[(received["kind"] == RECV) & (received["track"] == track)]
    if not len(got):
        return out
    seq = got["seq"].astype(np.int64)
    by_utt = got["utt"] != NO_UTT
    if by_utt.any():
        # First frame number of each utterance.
        first = {}
        for row in rows:
            first.setdefault(int(row["utt"]), int(row["seq"]))
        base = np.array([first.get(int(u), -(10**9)) for u in got["utt"]], dtype=np.int64)
        seq = np.where(by_utt, base + seq, seq)
    ok = (seq >= 0) & (seq < len(rows))
    order = np.argsort(got["t1"][ok], kind="stable")[::-1]  # the earliest record is written last
    out[seq[ok][order]] = got["t1"][ok][order]
    return out

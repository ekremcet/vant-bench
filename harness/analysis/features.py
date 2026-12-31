"""Redundancy of each packet of an Opus pack: LBRR flag, RED block, reach of the DRED data.

The values come from libopus 1.6.1 (``opus_packet_has_lbrr`` and ``opus_dred_parse``) and
are stored next to the pack (``<pack>.feat.npz``). The reach of the DRED data is in packets
(the packet time is ``frame_us`` of the pack: 20 ms, and 40 or 60 ms for the adapted modes of Stage 5).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import evt
from .jitter import SAMPLES_PER_FRAME, Features


def packet_samples(frame_us: float) -> int:
    """Samples (24 kHz) of one packet of ``frame_us`` microseconds."""
    return int(round(frame_us * SAMPLES_PER_FRAME / 20_000))


def build(pack_path: Path) -> Features:
    from vant_bench import opus_codec
    from harness.run.packs import red_split

    pack = evt.Pack(pack_path, payloads=True)
    rows = pack.track(0)
    payloads = pack.track_payloads(0)
    is_red = pack.header["variant"] == "opus_red1"
    decoder = opus_codec.Decoder(dred=True)
    samples = packet_samples(pack.frame_us)
    lbrr = np.zeros(len(rows), dtype=bool)
    red = np.zeros(len(rows), dtype=bool)
    reach = np.zeros(len(rows), dtype=np.int16)
    for index, payload in enumerate(payloads):
        if is_red:
            payload, redundant = red_split(payload)
            red[index] = redundant is not None
        lbrr[index] = opus_codec.has_lbrr(payload)
        if "dred" in pack.header["variant"]:
            reach[index] = decoder.dred_parse(payload) // samples
    return Features(rows["utt"].astype(np.int32), lbrr, red, reach)


def load(pack_path: Path) -> Features:
    cache = pack_path.with_suffix(".feat.npz")
    if cache.exists():
        data = np.load(cache)
        return Features(data["clip"], data["lbrr"], data["red"], data["dred_frames"])
    features = build(pack_path)
    np.savez_compressed(cache, clip=features.clip, lbrr=features.lbrr, red=features.red, dred_frames=features.dred_frames)
    return features


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        f = load(Path(name))
        ms = evt.Pack(Path(name)).frame_us / 1000
        print(f"{Path(name).name}: {len(f.clip)} packets of {ms:g} ms, LBRR in {f.lbrr.mean():.1%}, RED in {f.red.mean():.1%}, "
              f"DRED data in {(f.dred_frames > 0).mean():.1%}, "
              f"DRED reach mean {f.dred_frames.mean() * ms:.0f} ms, median {np.median(f.dred_frames) * ms:.0f} ms, "
              f"largest {f.dred_frames.max() * ms:.0f} ms")

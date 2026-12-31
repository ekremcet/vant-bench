#!/usr/bin/env python3
"""Short table of one run: frames, latency, and wire rate of each arm. For checks during the work."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from . import evt

PACKS = Path("/opt/vant-bench/packs")


def main() -> None:
    out = Path(sys.argv[1])
    meta = json.loads((out / "meta.json").read_text())
    start = meta["start_ns"]
    tts = meta["mode"] == "tts"
    print(f"{meta['profile']} rtt={meta['rtt_ms']} seed={meta['seed']} failed={meta['failed_arms']}")
    print(f"{'arm':44s} {'trk':>3s} {'sent':>6s} {'recv':>6s} {'p50':>7s} {'p95':>7s} {'p99':>7s} {'max':>8s} {'up_kbps':>8s} {'dn_kbps':>8s} {'up_pkt':>7s} done(ack/rst)")
    for arm in meta["arms"]:
        pack = evt.load_pack(str(PACKS / f"{arm['pack']}.vbp"))
        sender, receiver = ("server", "client") if tts else ("client", "server")
        sent = evt.events(out / f"{arm['name']}.{sender}.evt")
        received = evt.events(out / f"{arm['name']}.{receiver}.evt")
        for proto in ("udp", "tcp"):
            up = meta["counters"]["up"].get(f"{proto}:{arm['port']}")
            down = meta["counters"]["down"].get(f"{proto}:{arm['port']}")
            if up or down:
                break
        seconds = meta["seconds"]
        done = sent[sent["kind"] == evt.STREAM_DONE]
        for index in range(len(pack.tracks)):
            rows = pack.track(index)
            rows = rows[rows["t_us"] < (seconds - 1) * 1e6]
            arrive = evt.arrivals(pack, received, index)[: len(rows)]
            ok = arrive > 0
            latency = (arrive[ok].astype(np.int64) - (start + rows["t_us"][ok] * 1000).astype(np.int64)) / 1e6
            n_sent = int(((sent["kind"] == evt.SEND) & (sent["track"] == index)).sum())
            q = [np.percentile(latency, p) if len(latency) else float("nan") for p in (50, 95, 99, 100)]
            line = f"{arm['name']:44s} {index:3d} {n_sent:6d} {int(ok.sum()):6d} {q[0]:7.1f} {q[1]:7.1f} {q[2]:7.1f} {q[3]:8.1f}"
            if index == 0:
                line += f" {(up or {}).get('bytes', 0) * 8 / seconds / 1000:8.1f} {(down or {}).get('bytes', 0) * 8 / seconds / 1000:8.1f} {(up or {}).get('packets', 0):7d}"
                line += f" {int((done['a'] == 0).sum())}/{int((done['a'] == 1).sum())}"
            print(line)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Burst loss in time: a seeded two-state (Gilbert-Elliott) outage schedule on the shaper.

``tc netem loss gemodel`` moves its state for each packet, thus the length of a burst in
time depends on the packet rate of the flow (5 packets are 100 ms of Opus, 400 ms of Mimi
frames, 667 ms of Haru frames). This driver keeps the state in time, as the Stage 0
simulator does: the path is Good or Bad, the mean Bad time is the burst length, and the
share of Bad time is the mean loss. In the Bad state, the two netem elements of the shaper
(one for each direction) drop each packet that arrives. Packets that are in the delay
line at that time are not dropped. All arms of a run see the same outages.

Run it in the shaper namespace (it needs only the Python standard library and ``tc``):

    ip netns exec vb0-sh python3 outage.py --profile burst_10_240ms --seed 0 \
        --start-ns T --seconds 660 --base "delay 33ms"

It prints one line for each change: the time in ns and the new state (1 = Bad).
"""

from __future__ import annotations

import argparse
import hashlib
import math
import random
import subprocess
import sys
import time

PROFILES = {"burst_5_100ms": (0.05, 100.0), "burst_10_240ms": (0.10, 240.0)}
DEVICES = ("ifb-fwd", "ifb-rev")
NETEM_LIMIT = 20000


def schedule(profile: str, seed: int, seconds: float) -> list[tuple[int, int]]:
    """Outages as (start, end) in ms after the start of the session. Steps of 1 ms."""
    loss, burst_ms = PROFILES[profile]
    digest = hashlib.sha256(f"gilbert|{seed}|{profile}|stage1".encode()).digest()
    rng = random.Random(int.from_bytes(digest[:16], "little"))
    leave_bad = 1.0 / burst_ms
    leave_good = loss * leave_bad / (1.0 - loss)

    def sojourn(p: float) -> int:
        return int(math.log(1.0 - rng.random()) / math.log(1.0 - p)) + 1

    total = int(seconds * 1000)
    outages = []
    bad = rng.random() < loss
    t = 0
    while t < total:
        length = sojourn(leave_bad if bad else leave_good)
        if bad:
            outages.append((t, min(total, t + length)))
        t += length
        bad = not bad
    return outages


def stats(outages: list[tuple[int, int]], seconds: float) -> dict:
    lengths = [end - start for start, end in outages]
    return {
        "outages": len(lengths),
        "loss": sum(lengths) / (seconds * 1000),
        "mean_outage_ms": sum(lengths) / len(lengths) if lengths else 0.0,
        "max_outage_ms": max(lengths, default=0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--profile", choices=sorted(PROFILES), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start-ns", type=int, required=True)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--base", required=True, help="netem options of the Good state, for example 'delay 33ms'")
    parser.add_argument("--print-only", action="store_true")
    args = parser.parse_args()

    outages = schedule(args.profile, args.seed, args.seconds)
    if args.print_only:
        print(stats(outages, args.seconds))
        return
    changes = sorted([(start, 1) for start, _ in outages] + [(end, 0) for _, end in outages])
    tc = subprocess.Popen(["tc", "-force", "-batch", "-"], stdin=subprocess.PIPE, text=True, bufsize=1)
    try:
        for at_ms, bad in changes:
            delay = (args.start_ns + at_ms * 1_000_000 - time.time_ns()) / 1e9
            if delay > 0:
                time.sleep(delay)
            loss = " loss 100%" if bad else ""
            for device in DEVICES:
                tc.stdin.write(f"qdisc change dev {device} root netem {args.base}{loss} limit {NETEM_LIMIT}\n")
            tc.stdin.flush()
            print(time.time_ns(), bad, flush=True)
    finally:
        for device in DEVICES:
            tc.stdin.write(f"qdisc change dev {device} root netem {args.base} limit {NETEM_LIMIT}\n")
        tc.stdin.close()
        tc.wait(timeout=5)
    sys.stdout.flush()


if __name__ == "__main__":
    main()

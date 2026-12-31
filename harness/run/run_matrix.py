#!/usr/bin/env python3
"""Runs a set of cells of the transport harness in parallel lanes.

    python3 -m harness.run.run_matrix --set uplink_loss --out /opt/vant-bench/runs/m1a --lanes 8
    python3 -m harness.run.run_matrix --set uplink_cong --out /opt/vant-bench/runs/m1a --lanes 24
    python3 -m harness.run.run_matrix --set downlink --out /opt/vant-bench/runs/m1a --lanes 8
    python3 -m harness.run.run_matrix --set uplink_loss --list

Sets
    uplink_loss   sessions casc and fd, all arms in one run. 3 delays x (clean, 3 random
                  loss rates, 2 burst profiles) and the jitter profile at 20 ms.
                  3 repetitions of each cell with loss or jitter.
    uplink_cong   sessions casc_short and fd_short, one arm in each run (the arms compete for
                  the capacity). 2 delays x 5 congestion profiles x 2 repetitions.
    cong_cubic    the rate limit cells again for the MOQT Opus arms, with CUBIC in the client.
    cong_mtu      the rate limit cells again with a queue that a full-size packet can pass (1 repetition).
    downlink      session tts, all arms in one run. 3 delays x (clean, 5 % random loss,
                  2 burst profiles) and the jitter profile at 20 ms.
    fd_alone      session fd alone (RTT 66 ms, clean and one burst cell), for the wire rates of its arms.
    m1b           the four-machine check (``--topology hosts``): 4 uplink cells, 3 downlink
                  cells, and the 32 kbit/s rate limit for 7 arms.
    stage5        the follow-up experiments (RTT 66 ms, relay moqtail, one arm in each run, all clips of
                  ``casc`` and ``fd``): adapted Opus, grouped MOQT streams, and the congestion cells.
    stage5_check  one clean run of 60 s for each arm of ``stage5`` (the check before the set).

A lane is one copy of the four namespaces. A run that has a ``meta.json`` is not run again.
"""

from __future__ import annotations

import argparse
import json
import queue
import threading
import time
import traceback
from pathlib import Path

from . import arms as arm_table
from .net import REPO, Net
from .run_cell import run_cell

RTTS = (20, 66, 120)
LOSSY = ("rand_3", "rand_5", "rand_10", "burst_5_100ms", "burst_10_240ms")
CONGESTION = ("cap_64kbps", "cap_32kbps", "shared_1500kbps_fifo", "shared_1500kbps_pfifo", "shared_1500kbps_fqcodel")
SEEDS = (0, 1, 2)

# ---- Stage 5 (all at RTT 66 ms; the MOQT arms use the moqtail relay)
S5_RELAY = "moqtail"
S5_ADAPTED = ("webrtc_opus_12k_20ms", "webrtc_opus_12k_40ms", "webrtc_opus_16k_60ms", "webrtc_opus_12k_lbrr_40ms",
              "webrtc_opus_dred_low_60ms")
# Added to the plan: libopus makes no LBRR data at 12 kbit/s, thus the LBRR question needs an arm at 16 kbit/s.
S5_ADDED = ("webrtc_opus_16k_lbrr_40ms",)
S5_MOQ_OPUS = ("moq_opus_utt_1500", "moq_opus_g2_1500", "moq_opus_g4_1500")
S5_NEURAL = ("moq_mimi32_split_1500", "moq_mimi32_uniform_rel_1500", "moq_haru_reliable_1500")
S5_CASC_ALL = ("webrtc_opus_plc", "webrtc_opus_dred") + S5_ADAPTED + S5_MOQ_OPUS + S5_NEURAL + S5_ADDED
S5_CASC_SHARED = ("webrtc_opus_plc", "webrtc_opus_dred", "webrtc_opus_12k_40ms", "webrtc_opus_16k_60ms") + S5_MOQ_OPUS + S5_NEURAL
S5_CASC_LOSS = S5_MOQ_OPUS + ("webrtc_opus_12k_40ms", "webrtc_opus_12k_lbrr_40ms", "webrtc_opus_dred_low_60ms") + S5_ADDED
S5_FD = ("webrtc_opus_plc", "webrtc_opus_dred", "webrtc_opus_12k_40ms", "webrtc_opus_16k_60ms", "moq_opus_rt_240",
         "moq_mimi8_split_240", "moq_mimi32_split_240", "moq_haru_reliable_240")
# (session, profile, seeds, arms)
S5_CELLS = (
    ("casc", "clean", (0, 1), S5_CASC_ALL),
    ("casc", "cap_32kbps", (0, 1), S5_CASC_ALL),
    ("casc", "cap_32kbps_mtu", (0, 1), S5_CASC_ALL),
    ("casc", "shared_1500kbps_pfifo", (0, 1), S5_CASC_SHARED),
    ("casc", "rand_10", (0, 1, 2), S5_CASC_LOSS),
    ("casc", "burst_10_240ms", (0, 1, 2), S5_CASC_LOSS),
    ("fd", "clean", (0, 1), S5_FD),
    ("fd", "cap_32kbps", (0, 1), S5_FD),
    ("fd", "shared_1500kbps_pfifo", (0, 1), S5_FD),
)


def stage5_arm(session: str, arm: str) -> str:
    """Full arm name of a Stage 5 run: the MOQT arms go through the moqtail relay."""
    name = f"{session}.{arm}" + (f"@{S5_RELAY}" if arm.startswith("moq_") else "")
    assert name in arm_table.BY_NAME, name
    return name


def stage5_cases(added: bool = True) -> list[dict]:
    """The runs of Stage 5, the longest sessions first in each seed. ``added=False``: only the runs of the plan."""
    out = []
    for seed in (0, 1, 2):  # one repetition of all cells, then the next one
        for session, profile, seeds, arms in S5_CELLS:
            if seed not in seeds:
                continue
            for arm in arms:
                if arm in S5_ADDED and not added:
                    continue
                out.append({"mode": "uplink", "sessions": [session], "rtt": 66, "profile": profile, "seed": seed,
                            "arm": stage5_arm(session, arm)})
    return out


def cases(name: str) -> list[dict]:
    out: list[dict] = []
    if name in ("uplink_loss", "downlink"):
        mode, sessions = ("uplink", ["casc", "fd"]) if name == "uplink_loss" else ("tts", ["tts"])
        lossy = LOSSY if name == "uplink_loss" else ("rand_5", "burst_5_100ms", "burst_10_240ms")
        for seed in SEEDS:  # one repetition of all cells, then the next one
            for rtt in RTTS:
                if seed == 0:
                    out.append({"mode": mode, "sessions": sessions, "rtt": rtt, "profile": "clean", "seed": 0})
                for profile in lossy:
                    out.append({"mode": mode, "sessions": sessions, "rtt": rtt, "profile": profile, "seed": seed})
            out.append({"mode": mode, "sessions": sessions, "rtt": 20, "profile": "jitter_40ms", "seed": seed})
    elif name in ("uplink_cong", "cong_cubic", "cong_mtu"):
        profiles = {"uplink_cong": CONGESTION, "cong_cubic": CONGESTION[:2], "cong_mtu": ("cap_64kbps_mtu", "cap_32kbps_mtu")}
        for seed in (0, 1) if name == "uplink_cong" else (0,):
            for rtt in (20, 66):
                for profile in profiles[name]:
                    for session in ("casc_short", "fd_short"):
                        for arm in arm_table.uplink(session):
                            if name == "cong_cubic" and "moq_opus" not in arm["name"]:
                                continue
                            out.append({"mode": "uplink", "sessions": [session], "rtt": rtt, "profile": profile,
                                        "seed": seed, "arm": arm["name"], "cc": "cubic" if name == "cong_cubic" else "bbr"})
    elif name == "fd_alone":
        # The full-duplex session with no other session after it: its wire rates have no idle time.
        for profile in ("clean", "burst_10_240ms"):
            out.append({"mode": "uplink", "sessions": ["fd"], "rtt": 66, "profile": profile, "seed": 0})
    elif name == "m1b":
        # The four-machine check: the real path gives the delay (about 66 ms between the client and the relay).
        for profile in ("clean", "burst_10_240ms", "burst_5_100ms", "rand_5"):
            out.append({"mode": "uplink", "sessions": ["casc", "fd"], "rtt": 66, "profile": profile, "seed": 0})
        for profile in ("clean", "burst_10_240ms", "rand_5"):
            out.append({"mode": "tts", "sessions": ["tts"], "rtt": 66, "profile": profile, "seed": 0})
        for arm in ("webrtc_opus_plc", "webrtc_opus_dred", "moq_opus_utt_1500@moqx", "moq_opus_utt_1500@moqtail",
                    "moq_mimi32_split_1500@moqx", "moq_mimi32_split_1500@moqtail", "moq_haru_reliable_1500@moqx"):
            out.append({"mode": "uplink", "sessions": ["casc_short"], "rtt": 66, "profile": "cap_32kbps", "seed": 0,
                        "arm": f"casc_short.{arm}"})
        for arm in ("moq_opus_utt_1500@moqx", "moq_opus_utt_1500@moqtail"):
            out.append({"mode": "uplink", "sessions": ["casc_short"], "rtt": 66, "profile": "cap_32kbps_mtu", "seed": 0,
                        "arm": f"casc_short.{arm}"})
    elif name == "stage5":
        out = stage5_cases()
    elif name == "stage5_check":
        seen = set()
        for case in stage5_cases():
            if case["arm"] not in seen:
                seen.add(case["arm"])
                out.append(dict(case, profile="clean", seed=0, seconds=60.0))
    else:
        raise ValueError(name)
    return out


def run_name(case: dict) -> str:
    name = f"{case['mode']}-rtt{case['rtt']}-{case['profile']}-s{case['seed']}"
    return name + (f"-{case['arm']}" if case.get("arm") else "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--set", required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--lanes", type=int, default=8)
    parser.add_argument("--lane-base", type=int, default=0)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--topology", default="netns", choices=("netns", "hosts"))
    parser.add_argument("--hosts", default=str(REPO / "harness/topo/hosts.json"))
    parser.add_argument("--keep-lanes", action="store_true", help="do not remove the lanes at the end")
    parser.add_argument("--seeds", type=int, nargs="*", help="only the runs of these seeds (to split a set over two calls)")
    args = parser.parse_args()
    todo = [case for case in cases(args.set) if args.seeds is None or case["seed"] in args.seeds]
    if args.list:
        for case in todo:
            print(run_name(case))
        print(f"{len(todo)} runs")
        return
    root = args.out / args.set
    root.mkdir(parents=True, exist_ok=True)
    pending: queue.Queue = queue.Queue()
    for case in todo:
        if not (root / run_name(case) / "meta.json").exists():
            pending.put(case)
    total = pending.qsize()
    print(f"[matrix] {args.set}: {total} runs to do, {len(todo) - total} done before", flush=True)
    lock = threading.Lock()
    done = [0]

    def worker(lane: int) -> None:
        net = Net(lane, args.topology, args.hosts)
        net.up()
        while True:
            try:
                case = pending.get_nowait()
            except queue.Empty:
                break
            name = run_name(case)
            started = time.time()
            try:
                meta = run_cell(net, root / name, case["mode"], case["sessions"], case["rtt"], case["profile"],
                                case["seed"], cc=case.get("cc", "bbr"), exact=[case["arm"]] if case.get("arm") else None,
                                seconds=case.get("seconds"))
                note = f"failed arms {meta['failed_arms']}" if meta["failed_arms"] else "ok"
            except Exception as error:  # the lane goes on with the next run
                note = f"ERROR {error!r}"
                (root / name).mkdir(parents=True, exist_ok=True)
                (root / name / "error.txt").write_text(traceback.format_exc())
                try:
                    net.up()
                except Exception:
                    pass
            with lock:
                done[0] += 1
                print(f"[matrix] {done[0]}/{total} lane {lane} {name}: {note} ({time.time() - started:.0f} s)", flush=True)
        if not args.keep_lanes:
            net.down()

    threads = [threading.Thread(target=worker, args=(args.lane_base + i,)) for i in range(min(args.lanes, max(total, 1)))]
    for thread in threads:
        thread.start()
        time.sleep(0.7)  # the lanes do not all start a run at the same instant
    for thread in threads:
        thread.join()
    print(f"[matrix] {args.set}: finished", flush=True)


if __name__ == "__main__":
    main()

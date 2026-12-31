#!/usr/bin/env python3
"""Calibration of the network profiles on one lane. Run it before the matrix.

    /opt/vant-bench/venv/bin/python -m harness.run.calibrate --out /opt/vant-bench/runs/calibration

It measures, with the lane idle:
    rtt          ping round-trip time for the three delays
    rand         measured loss of ``loss random`` at 3, 5, and 10 % (probe of 1000 packets/s)
    gemodel      ``tc netem loss gemodel`` with the parameters for 5 packets and for 12
                 packets: burst length in time for a probe of 50 packets/s and for one of
                 10 packets/s. It shows why the matrix does not use this model.
    outage       the time-domain schedule of ``outage.py``: burst length and loss
                 (probe of 1000 packets/s), and the schedule itself
    jitter       one-way delay distribution of the jitter profile
    rate         delivered IP rate through the rate limiter (UDP flow of small packets)

``--stage5`` measures only the profiles of Stage 5: RTT 66 ms, 10 % random loss, the 240 ms bursts, and the
rate limits of 32 kbit/s (byte FIFO of 600 bytes and of 2200 bytes) and of 1500 kbit/s (packet FIFO).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from ..analysis import probe as probe_analysis
from . import outage
from .net import ADDR, REPO, VOICEBENCH, Net
from .run_cell import netem_spec


def run_probe(net: Net, out: Path, name: str, pps: int, seconds: float, lead: float = 1.0, port: int = 9000) -> tuple[dict, int]:
    start = time.time_ns() + int(lead * 1e9)
    end = start + int((seconds + 1.0) * 1e9)
    path = out / f"probe-{name}.bin"
    receiver = net.popen("sub", [str(VOICEBENCH), "probe-recv", f"{ADDR['sub']}:{port}", str(path), str(end)],
                         stdout=subprocess.DEVNULL)
    sender = net.popen("pub", [str(VOICEBENCH), "probe-send", f"{ADDR['pub']}:{port}", f"{ADDR['sub']}:{port}", str(pps),
                               str(start), str(seconds)], stdout=subprocess.DEVNULL)
    return {"receiver": receiver, "sender": sender, "path": path, "pps": pps, "sent": int(seconds * pps)}, start


def finish_probe(handle: dict) -> dict:
    handle["sender"].wait()
    handle["receiver"].wait()
    return probe_analysis.analyse(handle["path"], handle["sent"], handle["pps"])


def gemodel_spec(loss: float, burst_packets: float, one_way_ms: float) -> str:
    r = 1.0 / burst_packets
    p = loss * r / (1.0 - loss)
    return f"delay {one_way_ms:g}ms loss gemodel {p * 100:.4f}% {r * 100:.4f}% 100% 0%"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--stage5", action="store_true", help="only the profiles of Stage 5")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    net = Net(args.lane)
    result: dict = {"seconds": args.seconds}

    result["rtt"] = {}
    for rtt in (66,) if args.stage5 else (20, 66, 120):
        net.set_netem(f"delay {rtt / 2:g}ms", f"delay {rtt / 2:g}ms")
        text = net.run("pub", ["ping", "-c", "50", "-i", "0.02", "-q", ADDR["relay_up"]]).stdout
        values = re.search(r"= ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+) ms", text)
        result["rtt"][str(rtt)] = dict(zip(("min", "avg", "max", "mdev"), map(float, values.groups())))

    result["rand"] = {}
    for percent in (10,) if args.stage5 else (3, 5, 10):
        spec = netem_spec(f"rand_{percent}", 10)
        net.set_netem(spec, spec)
        handle, _ = run_probe(net, args.out, f"rand{percent}", 1000, args.seconds)
        result["rand"][str(percent)] = finish_probe(handle)

    # tc netem loss gemodel: one state step for each packet.
    result["gemodel"] = {}
    for label, loss, burst_ms in () if args.stage5 else (("burst_5_100ms", 0.05, 100), ("burst_10_240ms", 0.10, 240)):
        spec = gemodel_spec(loss, burst_ms / 20, 10)  # parameters for a flow of 50 packets/s
        rows = {"netem": spec}
        for pps in (50, 10):
            net.set_netem(spec, "delay 10ms")
            handle, _ = run_probe(net, args.out, f"gemodel-{label}-{pps}", pps, args.seconds * 2)
            rows[f"alone_{pps}pps"] = finish_probe(handle)
        net.set_netem(spec, "delay 10ms")
        first, _ = run_probe(net, args.out, f"gemodel-{label}-both50", 50, args.seconds * 2, port=9000)
        second, _ = run_probe(net, args.out, f"gemodel-{label}-both10", 10, args.seconds * 2, port=9001)
        rows["together_50pps"], rows["together_10pps"] = finish_probe(first), finish_probe(second)
        result["gemodel"][label] = rows

    # The time-domain schedule of the matrix.
    result["outage"] = {}
    for label in ("burst_10_240ms",) if args.stage5 else outage.PROFILES:
        rows = {}
        for seed in (0, 1, 2):
            seconds = args.seconds * 2
            net.set_netem("delay 10ms", "delay 10ms")
            handle, start = run_probe(net, args.out, f"outage-{label}-{seed}", 1000, seconds, lead=2.0)
            driver = net.popen("sh", ["python3", str(REPO / "harness/run/outage.py"), "--profile", label, "--seed", str(seed),
                                      "--start-ns", str(start), "--seconds", str(seconds), "--base", "delay 10ms"],
                               stdout=subprocess.PIPE, text=True)
            measured = finish_probe(handle)
            log = driver.communicate()[0].split()
            schedule = outage.schedule(label, seed, seconds)
            times = [int(v) for v in log[0::2]]
            late = [(t - start) / 1e6 - at for t, at in zip(times, sorted([s for s, _ in schedule] + [e for _, e in schedule]))]
            rows[str(seed)] = {"schedule": outage.stats(schedule, seconds), "measured": measured,
                               "toggle_late_ms_max": max(late, default=0.0),
                               "toggle_late_ms_mean": sum(late) / len(late) if late else 0.0}
        result["outage"][label] = rows

    if not args.stage5:
        spec = netem_spec("jitter_40ms", 10)
        net.set_netem(spec, spec)
        handle, _ = run_probe(net, args.out, "jitter", 1000, args.seconds)
        result["jitter"] = dict(finish_probe(handle), netem=spec)
    net.set_netem("delay 10ms", "delay 10ms")
    handle, _ = run_probe(net, args.out, "clean", 1000, 20)
    result["clean"] = finish_probe(handle)

    result["rate"] = {}
    rates = ((32, "fifo"), (32, "fifo_mtu"), (1500, "pfifo")) if args.stage5 else (
        (64, "fifo"), (32, "fifo"), (1500, "fifo"), (1500, "fq_codel"))
    for rate, queue in rates:
        description = net.set_rate(rate, queue)
        server = net.popen("relay", ["iperf3", "-s", "-1", "-p", "5201"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(0.5)
        size = 100 if rate < 1000 else 1200
        text = net.run("pub", ["iperf3", "-u", "-c", ADDR["relay_up"], "-p", "5201", "-b", f"{rate * 2}k", "-l", str(size),
                               "-t", "20", "-J"], check=False).stdout
        server.wait(timeout=10)
        report = json.loads(text)["end"]["sum"]
        received = report["bytes"] * (1 - report["lost_percent"] / 100)
        tbf = next((q for q in net.qdisc_stats() if q["kind"] == "tbf"), {})
        result["rate"][f"{rate}_{queue}"] = {
            "setting": description, "packet_ip_bytes": size + 28,
            "delivered_ip_kbit": received / size * (size + 28) * 8 / report["seconds"] / 1000,
            "tbf_sent_ip_kbit": (tbf.get("bytes", 0) - 14 * tbf.get("packets", 0)) * 8 / report["seconds"] / 1000,
            "tbf_drops": tbf.get("drops"),
        }
        net.set_rate(None)
    net.set_netem("delay 0ms", "delay 0ms")
    (args.out / "calibration.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""One run of the transport harness: one network cell, one seed, a set of arms in one lane.

    python3 -m harness.run.run_cell --out DIR --mode uplink --sessions casc fd \
        --rtt-ms 66 --profile burst_10_240ms --seed 0

Sequence
    1. New relays (moqx on mvfst, moqtail on quinn) in the relay role. Path with the delay only.
    2. The server process and the client process start. Each one runs all arms of the run
       (one thread and one socket for each arm). All arms connect on the clean path.
    3. 1 s before the start of the session, the impairment of the cell starts.
    4. The session starts at one time for all arms (``start_at_ns``).
    5. After the session: counters of each arm (IP bytes and packets), queue counters,
       probe record, and ``meta.json``.

Arms of one run share the path. In a cell with a rate limit, run one arm in each run
(``--only``), because the arms compete for the capacity.

Profiles
    clean
    rand_3, rand_5, rand_10          independent loss for each packet, each direction
    burst_5_100ms, burst_10_240ms    outages in time, both directions (outage.py)
    jitter_40ms                      delay variation, each direction (see NETEM_JITTER)
    cap_64kbps, cap_32kbps           rate limit of the uplink, byte FIFO of 150 ms (1200 and 600 bytes)
    cap_64kbps_mtu, cap_32kbps_mtu   the same with a FIFO of 150 ms and 1600 bytes: a full-size packet can pass
    shared_1500kbps_fifo, shared_1500kbps_pfifo, shared_1500kbps_fqcodel
                                     rate limit of 1500 kbit/s shared with a UDP flow of 1800 kbit/s; the queue
                                     is a byte FIFO of 150 ms, a packet FIFO of 23 packets, or fq_codel
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import arms as arm_table
from .net import ADDR, REPO, ROOT, VOICEBENCH, Net, relay_url

PACKS = ROOT / "packs"
LEAD_S = 12.0  # time from the start of the processes to the start of the session
IMPAIR_LEAD_S = 1.0
TAIL_S = {"uplink": 8.0, "tts": 6.0}
PROBE_PPS = 250
BACKGROUND_PPS = 188  # 188 packets/s of 1200 bytes of UDP payload = 1805 kbit/s
BACKGROUND_BYTES = 1200
# Delay variation: the netem table "paretonormal", sigma 10 ms, correlation 25 %, on a mean
# of 30 ms for a path with 10 ms of fixed delay. Section 1 of the report has the measured values.
NETEM_JITTER = "delay {mean}ms 10ms 25% distribution paretonormal"
JITTER_EXTRA_MS = 20
# Other names of a profile. The Stage 5 plan calls the shared uplink with the packet FIFO ``shared_1500_fifo_pkt``.
PROFILE_ALIASES = {"shared_1500_fifo_pkt": "shared_1500kbps_pfifo"}


def netem_spec(profile: str, one_way_ms: float) -> str:
    base = f"delay {one_way_ms:g}ms"
    if profile.startswith("rand_"):
        return f"{base} loss random {int(profile.split('_')[1])}%"
    if profile == "jitter_40ms":
        return NETEM_JITTER.format(mean=f"{one_way_ms + JITTER_EXTRA_MS:g}")
    return base


def rate_spec(profile: str) -> tuple[int | None, str]:
    if profile.startswith("cap_"):
        return int(profile.split("_")[1].removesuffix("kbps")), "fifo_mtu" if profile.endswith("_mtu") else "fifo"
    if profile.startswith("shared_"):
        queue = {"fqcodel": "fq_codel", "pfifo": "pfifo"}.get(profile.rsplit("_", 1)[1], "fifo")
        return int(profile.split("_")[1].removesuffix("kbps")), queue
    return None, "fifo"


def job_arms(arms: list[dict], role: str) -> list[dict]:
    """The endpoint description of each arm for one role."""
    out = []
    for arm in arms:
        port = arm_table.PORT[arm["name"]]
        spec = {"name": arm["name"], "carrier": arm["carrier"], "pack": str(PACKS / f"{arm['pack']}.vbp")}
        client = role == "client"
        if arm["carrier"] == "moq":
            spec["bind"] = f"{ADDR['pub']}:{port}" if client else f"{ADDR['sub']}:{port}"
            spec["relay"] = relay_url(ADDR["relay_up"] if client else ADDR["relay_down"], arm["relay"])
            spec["namespace"] = f"vb/{port}"
            spec["cc"] = arm.get("cc", "bbr")
        elif arm["carrier"] == "ws":
            spec["bind"] = f"{ADDR['pub']}:{port}" if client else f"{ADDR['sub']}:{port + 10000}"
            spec["peer"] = f"{ADDR['sub']}:{port + 10000}"
        else:  # webrtc: `bind` is the UDP address of the endpoint, `peer` is the signalling address of the server
            spec["bind"] = f"{ADDR['pub']}:{port}" if client else f"{ADDR['sub']}:{port + 20000}"
            spec["peer"] = f"{ADDR['sub']}:{port + 10000}"
        out.append(spec)
    return out


def session_seconds(sessions: list[str]) -> float:
    return max(json.loads((PACKS / f"{s}.session.json").read_text())["seconds"] for s in sessions)


def summaries(path: Path) -> list[dict]:
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith("{"):
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def run_cell(net: Net, out: Path, mode: str, sessions: list[str], rtt_ms: float, profile: str, seed: int,
             only: list[str] | None = None, seconds: float | None = None, cc: str = "bbr",
             exact: list[str] | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    profile = PROFILE_ALIASES.get(profile, profile)
    arms = [dict(arm, cc=cc) for arm in arm_table.select(sessions, only, exact)]
    if not arms:
        raise ValueError("no arm selected")
    duration = seconds or session_seconds(sessions)
    one_way = rtt_ms / 2 if net.mode == "netns" else 0.0  # hosts mode: the real path gives the delay
    base = f"delay {one_way:g}ms"
    rate, queue = rate_spec(profile)

    net.set_rate(None)
    net.set_netem(base, base)
    net.counters_reset()
    relays = net.start_relays(out, tuple(sorted({a["relay"] for a in arms if a.get("relay")})), cc=cc)
    processes: dict[str, subprocess.Popen] = {}
    files = []
    start_ns = time.time_ns() + int(LEAD_S * 1e9)
    end_ns = start_ns + int((duration + TAIL_S[mode]) * 1e9)
    relay_names = sorted({a["relay"] for a in arms if a.get("relay")})
    meta = {
        "mode": mode, "sessions": sessions, "rtt_ms": rtt_ms, "profile": profile, "seed": seed, "lane": net.lane,
        "topology": net.mode, "start_ns": start_ns, "end_ns": end_ns, "seconds": duration, "cc": cc,
        "arms": [{"name": a["name"], "port": arm_table.PORT[a["name"]], "pack": a["pack"]} for a in arms],
        "netem_forward": netem_spec(profile, one_way), "loadavg_start": os.getloadavg(),
        "media_config": {
            "opus": {"version": "libopus 1.6.1", "sample_rate_hz": 24000, "channels": 1, "application": "VOIP",
                     "vbr": True, "dtx": False, "complexity": 10, "loss_hint_pct_protected": 25,
                     "dred_max_duration_ms": 1000},
            "mimi": {"frame_ms": 80.0, "frame_rate_hz": 12.5, "bits_per_codebook": 11,
                     "split_track_a": "CB0-3 (6 B)", "split_track_b": "CB4-31 (39 B) or CB4-7 (6 B)"},
            "haru": {"frame_ms": 133.33, "frame_rate_hz": 7.5, "dim": 64, "quant": "int8+fp16_scale (66 B)"},
        },
        "publisher_config": {
            "moqt_version": "moqt-22",
            "publish_forward": True,
            "timeout_mechanism": "publisher_local_reset_stream_0x2",
            "priorities": {"ctl": 0, "mimi_cb0_3_and_mic": 1, "default_audio_and_cb4_31": 128},
            "pacing": "5x_tts_burst (TTS_RTF=0.2)" if mode == "tts" else "1x_realtime_capture",
        },
        "subscriber_config": {
            "subscriber_priority": 128,
            "group_order": "ascending",
            "location_filter": "next_object",
            "forward": True,
            "delivery_timeout_ms": None,
            "stop_sending_after_ms": None,
            "stop_sending_on_cancel": False,
        },
        "quic_config": {
            "library": "wtransport 0.7.2 / quinn",
            "cc": cc,
            "max_concurrent_uni_streams": 100000,
            "max_concurrent_bidi_streams": 1000,
            "keep_alive_ms": 2000,
            "max_idle_timeout_ms": 30000,
            "initial_rtt_ms": 333,
            "max_ack_delay_ms": 25,
        },
        "relay_config": {
            "relays": relay_names,
            "moqx": {"quic_stack": "mvfst", "moqt_version": 22, "cc_algo": cc, "cache_enabled": True,
                     "max_tracks": 400, "max_groups_per_track": 512, "max_subscription_buffer_kb": 51200}
            if "moqx" in relay_names else None,
            "moqtail": {"quic_stack": "quinn", "moqt_version": 22, "config": "relay_binary_defaults"}
            if "moqtail" in relay_names else None,
        },
        "webrtc_or_ws_config": {
            "webrtc": {"library": "webrtc-rs 0.13", "transport": "DTLS-SRTP/UDP4", "ice": "host_only_no_mdns",
                       "rtcp": "RFC 3550 SR/RR; optional RFC 4585 NACK/RTX & RFC 3611 RTCP XR"},
            "websocket": {"library": "tokio-tungstenite 0.26", "tls": False, "tcp_nodelay": True,
                          "framing": "8B binary header (kind, track, utt, seq) + payload"},
        },
    }
    try:
        for role in ("server", "client"):
            job = {"role": role, "mode": mode, "start_at_ns": start_ns, "end_at_ns": end_ns, "out_dir": str(out),
                   "arms": job_arms(arms, role)}
            (out / f"job-{role}.json").write_text(json.dumps(job))
            stdout, stderr = open(out / f"{role}.out", "w"), open(out / f"{role}.err", "w")
            files += [stdout, stderr]
            processes[role] = net.popen("sub" if role == "server" else "pub",
                                        [str(VOICEBENCH), "run", str(out / f"job-{role}.json")], stdout=stdout, stderr=stderr)
            time.sleep(0.5)

        probe = rate is None
        if probe:
            for name, role, command in (
                ("probe-recv", "sub", ["probe-recv", f"{ADDR['sub']}:9000", str(out / "probe.bin"), str(end_ns)]),
                ("probe-send", "pub", ["probe-send", f"{ADDR['pub']}:9000", f"{ADDR['sub']}:9000", str(PROBE_PPS),
                                       str(start_ns), str(duration)]),
            ):
                log = open(out / f"{name}.out", "w")
                files.append(log)
                processes[name] = net.popen(role, [str(VOICEBENCH), *command], stdout=log, stderr=subprocess.STDOUT)
        if profile.startswith("burst_"):
            log = open(out / "outage.log", "w")
            files.append(log)
            processes["outage"] = net.popen("sh", ["python3", str(REPO / "harness/run/outage.py"), "--profile", profile,
                                                   "--seed", str(seed), "--start-ns", str(start_ns),
                                                   "--seconds", str(duration), "--base", base],
                                            stdout=log, stderr=subprocess.STDOUT)

        # The impairment starts a short time before the session; all arms are connected then.
        time.sleep(max(0.0, (start_ns - time.time_ns()) / 1e9 - IMPAIR_LEAD_S - 2.0 * profile.startswith("shared_")))
        if profile.startswith("shared_"):
            # The competing flow: UDP packets of 1200 bytes at a constant rate from the client side to the
            # relay side, through the rate limiter. (The probe tool sends it; it needs almost no processor time.)
            meta["rate"] = net.set_rate(rate, queue)
            background_start = time.time_ns() + 200_000_000
            log = open(out / "background.out", "w")
            files.append(log)
            processes["bg-sink"] = net.popen("relay", [str(VOICEBENCH), "probe-recv", f"{ADDR['relay_up']}:5201",
                                                       str(out / "background.bin"), str(end_ns)],
                                             stdout=log, stderr=subprocess.STDOUT)
            processes["bg-source"] = net.popen(
                "pub", [str(VOICEBENCH), "probe-send", f"{ADDR['pub']}:5201", f"{ADDR['relay_up']}:5201",
                        str(BACKGROUND_PPS), str(background_start), str(duration + 4), str(BACKGROUND_BYTES)],
                stdout=log, stderr=subprocess.STDOUT)
            meta["background"] = {"pps": BACKGROUND_PPS, "udp_payload_bytes": BACKGROUND_BYTES,
                                  "kbit": BACKGROUND_PPS * BACKGROUND_BYTES * 8 / 1000}
        elif rate:
            meta["rate"] = net.set_rate(rate, queue)
        spec = netem_spec(profile, one_way)
        if spec != base:
            net.set_netem(spec, spec)
        meta["impair_ns"] = time.time_ns()

        deadline = (end_ns - time.time_ns()) / 1e9 + 25
        for role in ("client", "server"):
            try:
                processes[role].wait(timeout=max(1.0, deadline))
            except subprocess.TimeoutExpired:
                meta.setdefault("timeouts", []).append(role)
        meta["exit"] = {role: processes[role].poll() for role in ("client", "server")}
    finally:
        meta["qdisc"] = net.qdisc_stats()
        meta["counters"] = net.counters()
        for process in processes.values():
            Net.stop(process)
        for process in relays.values():
            Net.stop(process)
        net.set_rate(None)
        net.set_netem(base, base)
        for file in files:
            file.close()
    meta["loadavg_end"] = os.getloadavg()
    meta["summary"] = {role: summaries(out / f"{role}.out") for role in ("client", "server")}
    failed = [s for role in meta["summary"].values() for s in role if s.get("error")]
    meta["failed_arms"] = sorted({s.get("arm", "?") for s in failed})
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("uplink", "tts"), default="uplink")
    parser.add_argument("--sessions", nargs="+", default=["casc", "fd"])
    parser.add_argument("--rtt-ms", type=float, default=66)
    parser.add_argument("--profile", default="clean")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only", nargs="*", help="substrings of the arm names to run")
    parser.add_argument("--arms", nargs="*", help="full arm names to run")
    parser.add_argument("--seconds", type=float, help="shorter session (for a test)")
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--topology", default="netns", choices=("netns", "hosts"))
    parser.add_argument("--hosts", default=str(REPO / "harness/topo/hosts.json"))
    parser.add_argument("--cc", default="bbr", choices=("bbr", "cubic"), help="congestion controller of the MOQT endpoints")
    args = parser.parse_args()
    net = Net(args.lane, args.topology, args.hosts)
    meta = run_cell(net, args.out, args.mode, args.sessions, args.rtt_ms, args.profile, args.seed, args.only,
                    args.seconds, args.cc, args.arms)
    for role, rows in meta["summary"].items():
        for row in rows:
            print(role, json.dumps(row))
    print(f"failed arms: {meta['failed_arms']}", file=sys.stderr)


if __name__ == "__main__":
    main()

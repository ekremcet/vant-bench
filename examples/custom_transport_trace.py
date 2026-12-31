#!/usr/bin/env python3
"""Bring your own transport: write a trace archive in the benchmark format, then validate it.

    python examples/custom_transport_trace.py [OUT_DIR]

Your endpoints log two numbers for each audio frame on one clock: the scheduled capture
time at the sender and the receive time at the receiver (NaN for a frame that did not
arrive). The code below simulates these logs for two arms that share the same outages
(an SFU with paced RTP, and a WebTransport stream that retransmits), writes one run, and
checks the archive. Replace ``simulate`` with a reader of your logs.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the checkout, if the package is not installed

from vant_bench.schema import FrameTrace, validate_trace_dir, write_manifest, write_run  # noqa: E402

SECONDS, FRAME_MS, RTT_MS = 20.0, 20.0, 66.0
OUTAGES = [(4000.0, 4240.0), (11000.0, 11240.0)]  # ms: the same two bursts of 240 ms for all arms


def simulate(retransmit: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Send time, receive time (NaN = lost), and clip index of each frame."""
    send = np.arange(0.0, SECONDS * 1000, FRAME_MS)
    recv = send + RTT_MS / 2 + np.random.default_rng(1).gamma(2.0, 0.4, len(send))
    for start, end in OUTAGES:
        hit = (send >= start) & (send < end)
        recv[hit] = end + RTT_MS if retransmit else np.nan  # a stream delivers after the outage; RTP loses the packet
    return send, recv, (send // 5000).astype(int)  # one clip (user turn) each 5 s


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="my-transport-traces-"))
    traces = {}
    for arm, retransmit in (("casc.livekit_opus", False), ("casc.webtransport_opus@myrelay", True)):
        trace = FrameTrace.from_send_recv(*simulate(retransmit))
        late = np.nan_to_num(trace.latency[0], nan=np.inf) - trace.base_ms
        trace.status["strict60"] = np.where(late <= 60, 0, 4)  # your jitter buffer: 0 = decoded, 4 = concealed
        traces[arm] = trace
    write_run(out, "uplink_loss", "uplink-rtt66-burst_10_240ms-s0", rtt_ms=RTT_MS, profile="burst_10_240ms", seed=0,
              seconds=SECONDS, traces=traces, extra_meta={"sessions": ["casc"], "software": "my-sfu 1.2.3"})
    write_manifest(out)
    report = validate_trace_dir(out)
    print(report.format())
    for arm, trace in traces.items():
        print(f"{arm:<32} delivered {100 * trace.delivered():5.1f} %   concealed by the 60 ms buffer "
              f"{100 * (trace.status['strict60'] == 4).mean():4.1f} %")
    sys.exit(0 if report.ok else 1)

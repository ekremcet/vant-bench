#!/usr/bin/env python3
"""Runnable reference echo/UDP transport example for the frame-bridge sidecar.

    python testbed/examples/udp_echo_transport.py [--out DIR]

The script sends canonical audio-frame datagrams over real loopback UDP to an
echo server, records send/receive wall-clock timestamps, writes the canonical
``vant-bench`` ``.npz`` trace archive through ``testbed/frame_bridge.py``,
and validates it with ``validate-trace``. Replace the UDP echo server with your
transport (WebRTC, QUIC, MOQT, WebSocket, LiveKit, Pipecat) and keep the JSON
frame protocol unchanged.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vant_bench.schema import validate_trace_dir  # noqa: E402
from testbed import frame_bridge  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", help="trace archive output directory (default: a temporary directory)")
    parser.add_argument("--frames", type=int, default=25, help="number of 20 ms frames to send")
    parser.add_argument("--profile", default="clean", help="profile label stored in the trace metadata")
    args = parser.parse_args(argv)
    out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="vant-echo-"))
    payload = b"vant-bench-frame-" + b"\x00" * (80 - len(b"vant-bench-frame-"))
    frames = [{"seq": index, "send_ms": index * 20.0, "clip": index // 25, "payload": payload}
              for index in range(args.frames)]
    events = frame_bridge.udp_echo_roundtrip(frames)
    frame_bridge.record_events(events, out, arm="casc.echo_udp", trace_set="bridge",
                               run="bridge-echo-udp", profile=args.profile, rtt_ms=33.0,
                               frame_ms=20.0, payload_bytes_per_frame=80, write_manifest_now=False)
    from vant_bench.schema import write_manifest

    write_manifest(out)
    report = validate_trace_dir(out)
    print(report.format())
    carried = sum(1 for event in events if event.get("recv_ms") is not None)
    print(f"UDP echo frames: {carried}/{len(events)} arrived; traces under {out}")
    return 0 if report.ok and carried else 1


if __name__ == "__main__":
    sys.exit(main())

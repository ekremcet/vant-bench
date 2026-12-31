#!/usr/bin/env python3
"""Minimal JSON-lines / UDP frame bridge sidecar for external voice transports.

The bridge wraps any external transport (WebRTC, QUIC, MOQT, WebSocket, LiveKit,
Pipecat) with one tiny protocol: a JSON object per audio frame carrying the
sequence number, scheduled send time (ms), clip index, and base64 payload. A
receiver records the arrival time of each frame on the same wall clock and the
bridge writes the canonical ``vant-bench`` ``.npz`` trace archive
(``MANIFEST.json`` + ``runs/.../meta.json`` + ``traces/<arm>.npz``) which
``vant-bench validate-trace`` and ``vant-bench submit verify`` accept.

CLI modes::

    python testbed/frame_bridge.py replay --events events.jsonl --out traces \\
        --arm casc.echo_udp --profile burst_240ms
    python testbed/frame_bridge.py sender --host shaper --port 9000 --frames 100 --out sender.jsonl
    python testbed/frame_bridge.py receiver --port 9000 --frames 100 --out receiver.jsonl
    python testbed/frame_bridge.py relay --listen-port 9000 --forward-host receiver --forward-port 9000

The Python API (:class:`FrameBridge`, :func:`record_events`, :func:`udp_echo_roundtrip`)
is importable from tests and from ``vant-bench submit run``.
"""

from __future__ import annotations

import argparse
import base64
import json
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vant_bench.schema import FrameTrace, validate_trace_dir, write_manifest  # noqa: E402

DEFAULT_FRAME_MS = 20.0
DEFAULT_PAYLOAD_BYTES = 80
DEFAULT_PROFILE = "burst_240ms"


def _now_ms() -> float:
    return time.time() * 1000.0


def encode_frame(seq: int, send_ms: float, clip: int, payload: bytes) -> bytes:
    """One UDP datagram / JSON-lines object for an audio frame."""
    return json.dumps({"type": "frame", "seq": int(seq), "send_ms": float(send_ms), "clip": int(clip),
                       "payload": base64.b64encode(payload).decode("ascii")},
                      separators=(",", ":")).encode("utf-8")


def decode_frame(data: bytes | str) -> dict:
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    item = json.loads(data)
    if not isinstance(item, dict) or "seq" not in item:
        raise ValueError("frame event must be a JSON object with `seq`")
    if "payload" in item and isinstance(item["payload"], str):
        try:
            item["payload"] = base64.b64decode(item["payload"])
        except Exception:  # noqa: BLE001
            pass
    return item


def write_sender_events(frames: list[dict], path: str | Path) -> Path:
    """Write sender-side JSON-lines events for ``replay`` or a custom UDP shim."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for frame in frames:
            payload = frame.get("payload", b"")
            if isinstance(payload, str):
                payload = payload.encode("utf-8")
            handle.write(json.dumps({"type": "frame", "seq": int(frame["seq"]),
                                     "send_ms": float(frame["send_ms"]), "clip": int(frame.get("clip", 0)),
                                     "payload": base64.b64encode(payload).decode("ascii")},
                                    separators=(",", ":")) + "\n")
    return target


def read_events(path: str | Path) -> list[dict]:
    events = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                events.append(decode_frame(line))
    return events


def record_events(events: list[dict], out_dir: str | Path, arm: str = "bridge.echo",
                  trace_set: str = "bridge", run: str | None = None, profile: str = DEFAULT_PROFILE,
                  rtt_ms: float = 66.0, seed: int = 0, frame_ms: float = DEFAULT_FRAME_MS,
                  payload_bytes_per_frame: int = DEFAULT_PAYLOAD_BYTES, seconds: float | None = None,
                  write_manifest_now: bool = True, extra_meta: dict | None = None) -> Path:
    """Record frame arrival events into a canonical ``vant-bench`` trace archive.

    ``events`` are objects with ``seq``, ``send_ms``, optional ``recv_ms`` (``None``
    for a lost frame), optional ``clip``, and optional ``payload``/``payload_bytes``.
    Writes ``runs/<trace_set>/<run>/meta.json`` and ``traces/<arm>.npz``; when
    ``write_manifest_now`` is true it also rewrites ``MANIFEST.json`` and validates
    the archive with :func:`validate_trace_dir`.
    """
    root = Path(out_dir)
    run = run or f"{trace_set}-{profile}-s{seed}"
    ordered = sorted(events, key=lambda item: int(item.get("seq", 0)))
    if not ordered:
        raise ValueError("record_events needs at least one frame event")
    send_ms = [float(item["send_ms"]) for item in ordered]
    recv_ms = []
    clips = []
    payload_total = 0
    for index, item in enumerate(ordered):
        recv = item.get("recv_ms")
        if recv is None and "arrived" in item and item["arrived"] is False:
            recv = None
        recv_ms.append(float("nan") if recv is None else float(recv))
        clips.append(int(item.get("clip", 0)))
        if "payload_bytes" in item:
            payload_total += int(item["payload_bytes"])
        elif isinstance(item.get("payload"), (bytes, bytearray)):
            payload_total += len(item["payload"])
        elif isinstance(item.get("payload"), str):
            payload_total += len(item["payload"])
        else:
            payload_total += int(payload_bytes_per_frame)
    trace = FrameTrace.from_send_recv(send_ms, recv_ms, clips)
    if seconds is None:
        seconds = max(1e-3, (max(send_ms) - min(send_ms) + frame_ms) / 1000.0)
    directory = root / "runs" / trace_set / run
    directory.mkdir(parents=True, exist_ok=True)
    meta = {
        "mode": "uplink",
        "rtt_ms": float(rtt_ms),
        "profile": profile,
        "seed": int(seed),
        "topology": "hosts",
        "seconds": float(seconds),
        "arms": [{"name": arm}],
        "failed_arms": [],
        "frame_ms": float(frame_ms),
        "payload_bytes_per_frame": int(payload_bytes_per_frame),
        "clips": int(len(set(clips))),
        "sent_bytes": int(payload_total),
        "source_profile": profile,
        **(extra_meta or {}),
    }
    (directory / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    trace.save(directory / "traces" / f"{arm}.npz")
    if write_manifest_now:
        write_manifest(root)
        report = validate_trace_dir(root)
        if not report.ok:
            raise ValueError("generated trace archive failed validate-trace: " + "; ".join(str(d) for d in report.errors[:5]))
    return directory


class FrameBridge:
    """Tiny UDP frame bridge/recorder usable as a sidecar for any external transport.

    A :class:`FrameBridge` can act as a ``relay`` (listen for JSON frame datagrams
    and forward them to another host/port), a ``receiver`` (listen, timestamp each
    frame with ``time.time()*1000`` and collect events), or a ``sender`` helper
    (send frames encoded by :func:`encode_frame`).
    """

    def __init__(self, listen_host: str = "127.0.0.1", listen_port: int = 0,
                 forward_host: str | None = None, forward_port: int | None = None, timeout: float = 1.0):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((listen_host, listen_port))
        self.sock.settimeout(timeout)
        self.listen_host, self.listen_port = self.sock.getsockname()
        self.forward_host, self.forward_port = forward_host, forward_port
        self.events: list[dict] = []
        self._stop = threading.Event()

    def close(self) -> None:
        self._stop.set()
        try:
            self.sock.close()
        except OSError:
            pass

    def relay_once(self) -> bool:
        try:
            data, _addr = self.sock.recvfrom(65535)
        except socket.timeout:
            return False
        if self.forward_host and self.forward_port:
            out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                out.sendto(data, (self.forward_host, self.forward_port))
            finally:
                out.close()
        return True

    def receive_loop(self, max_frames: int | None = None, deadline_s: float | None = None) -> list[dict]:
        started = time.time()
        while not self._stop.is_set():
            if max_frames is not None and len(self.events) >= max_frames:
                break
            if deadline_s is not None and time.time() - started >= deadline_s:
                break
            try:
                data, _addr = self.sock.recvfrom(65535)
            except socket.timeout:
                continue
            recv_ms = _now_ms()
            try:
                item = decode_frame(data)
            except (ValueError, UnicodeDecodeError):
                continue
            if self.forward_host and self.forward_port:
                out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                try:
                    out.sendto(data, (self.forward_host, self.forward_port))
                finally:
                    out.close()
            item["recv_ms"] = recv_ms
            item.pop("type", None)
            self.events.append(item)
        return self.events


def udp_echo_roundtrip(frames: list[dict], host: str = "127.0.0.1", port: int = 0,
                       timeout: float = 2.0) -> list[dict]:
    """Send every frame as a UDP datagram to an echo server and record arrival times.

    This is a real loopback UDP transport: the echo server reflects each datagram
    unchanged and the sender records ``recv_ms`` on the shared wall clock. The
    return value is the event list accepted by :func:`record_events`.
    """
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind((host, port))
    server.settimeout(timeout)
    server_port = server.getsockname()[1]
    stop = threading.Event()

    def echo() -> None:
        server.settimeout(0.1)
        while not stop.is_set():
            try:
                data, addr = server.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            server.sendto(data, addr)

    thread = threading.Thread(target=echo, daemon=True)
    thread.start()
    client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    client.bind((host, 0))
    client.settimeout(timeout)
    events = []
    try:
        for frame in frames:
            payload = frame.get("payload", b"")
            if isinstance(payload, str):
                payload = payload.encode("utf-8")
            send_ms = float(frame.get("send_ms", len(events) * DEFAULT_FRAME_MS))
            packet = encode_frame(int(frame["seq"]), send_ms, int(frame.get("clip", 0)), payload)
            client.sendto(packet, (host, server_port))
            try:
                echoed, _addr = client.recvfrom(65535)
                recv_ms = _now_ms()
                decoded = decode_frame(echoed)
                events.append({"seq": int(decoded["seq"]), "send_ms": send_ms, "recv_ms": recv_ms,
                               "clip": int(decoded.get("clip", 0)), "payload_bytes": len(payload)})
            except socket.timeout:
                events.append({"seq": int(frame["seq"]), "send_ms": send_ms, "recv_ms": None,
                               "clip": int(frame.get("clip", 0)), "payload_bytes": len(payload)})
    finally:
        client.close()
        stop.set()
        server.close()
        thread.join(timeout=1.0)
    return events


def _send_frames(host: str, port: int, frames: int, out: Path, frame_ms: float, payload_bytes: int) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    lines = []
    payload = b"vant-bench-frame-" + b"\x00" * max(0, payload_bytes - len(b"vant-bench-frame-"))
    for seq in range(frames):
        send_ms = _now_ms()
        clip = seq // 25
        packet = encode_frame(seq, send_ms, clip, payload)
        sock.sendto(packet, (host, port))
        lines.append(json.dumps({"type": "frame", "seq": seq, "send_ms": send_ms, "clip": clip,
                                 "payload_bytes": payload_bytes}, separators=(",", ":")))
        time.sleep(frame_ms / 1000.0)
    sock.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="JSON-lines / UDP frame bridge for vant-bench")
    sub = parser.add_subparsers(dest="command", required=True)
    replay = sub.add_parser("replay", help="record sender/receiver JSON-lines events into a .npz trace archive")
    replay.add_argument("--events", required=True, help="JSON-lines event log (sender events with recv_ms, or sender+receiver merged)")
    replay.add_argument("--out", required=True, help="trace archive output directory")
    replay.add_argument("--arm", default="casc.echo_udp")
    replay.add_argument("--profile", default=DEFAULT_PROFILE)
    replay.add_argument("--trace-set", default="bridge")
    replay.add_argument("--run", default=None)
    replay.add_argument("--rtt-ms", type=float, default=66.0)
    replay.add_argument("--frame-ms", type=float, default=DEFAULT_FRAME_MS)
    replay.add_argument("--payload-bytes", type=int, default=DEFAULT_PAYLOAD_BYTES)
    replay.add_argument("--seed", type=int, default=0)
    replay.add_argument("--json", action="store_true")
    replay.set_defaults(handler=_cmd_replay)
    sender = sub.add_parser("sender", help="send JSON frame datagrams")
    sender.add_argument("--host", default="shaper")
    sender.add_argument("--port", type=int, default=9000)
    sender.add_argument("--frames", type=int, default=100)
    sender.add_argument("--frame-ms", type=float, default=DEFAULT_FRAME_MS)
    sender.add_argument("--payload-bytes", type=int, default=DEFAULT_PAYLOAD_BYTES)
    sender.add_argument("--out", required=True)
    sender.set_defaults(handler=_cmd_sender)
    receiver = sub.add_parser("receiver", help="receive JSON frame datagrams and record recv_ms")
    receiver.add_argument("--port", type=int, default=9000)
    receiver.add_argument("--frames", type=int, default=100)
    receiver.add_argument("--timeout", type=float, default=10.0)
    receiver.add_argument("--out", required=True)
    receiver.set_defaults(handler=_cmd_receiver)
    relay = sub.add_parser("relay", help="forward JSON frame datagrams from sender to receiver")
    relay.add_argument("--listen-port", type=int, default=9000)
    relay.add_argument("--forward-host", default="receiver")
    relay.add_argument("--forward-port", type=int, default=9000)
    relay.set_defaults(handler=_cmd_relay)
    args = parser.parse_args(argv)
    return args.handler(args)


def _cmd_replay(args: argparse.Namespace) -> int:
    events = read_events(args.events)
    directory = record_events(events, args.out, arm=args.arm, trace_set=args.trace_set, run=args.run,
                              profile=args.profile, rtt_ms=args.rtt_ms, seed=args.seed,
                              frame_ms=args.frame_ms, payload_bytes_per_frame=args.payload_bytes)
    report = validate_trace_dir(args.out)
    if args.json:
        print(json.dumps({"directory": str(directory), "report": report.to_dict()}, indent=1))
    else:
        print(report.format())
    return 0 if report.ok else 1


def _cmd_sender(args: argparse.Namespace) -> int:
    _send_frames(args.host, args.port, args.frames, Path(args.out), args.frame_ms, args.payload_bytes)
    return 0


def _cmd_receiver(args: argparse.Namespace) -> int:
    bridge = FrameBridge("0.0.0.0", args.port, timeout=args.timeout)
    try:
        events = bridge.receive_loop(max_frames=args.frames, deadline_s=args.timeout)
    finally:
        bridge.close()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for event in sorted(events, key=lambda item: int(item["seq"])):
            handle.write(json.dumps({"type": "frame", "seq": int(event["seq"]),
                                     "send_ms": float(event["send_ms"]),
                                     "recv_ms": float(event["recv_ms"]),
                                     "clip": int(event.get("clip", 0)),
                                     "payload_bytes": len(event.get("payload", b""))},
                                    separators=(",", ":")) + "\n")
    return 0 if events else 1


def _cmd_relay(args: argparse.Namespace) -> int:
    bridge = FrameBridge("0.0.0.0", args.listen_port, forward_host=args.forward_host,
                         forward_port=args.forward_port, timeout=5.0)
    try:
        while True:
            bridge.relay_once()
    except KeyboardInterrupt:
        pass
    finally:
        bridge.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

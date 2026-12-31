#!/usr/bin/env python3
"""Builds a local canonical trace archive from fetched live transport runs.

    VANT_BENCH_OPUS_LIB=third_party/opus/build/libopus.dylib \
        python -m harness.analysis.export_traces [--root data/harness_traces]

Input: ``<root>/runs/<set>/<run>/{meta.json,summary.json,traces/*.npz}``
and ``<root>/packs``. Output:

    <root>/rendered/<set>/<run>/     received payloads of the key cells (``render.py``):
        <arm>.<policy>/<clip>.flac       Opus arms: audio decoded with libopus 1.6.1
        <arm>.<any|d240>.npz             Mimi arms: token arrays with erasures (-1)
        <arm>.<any|d240>.npz             Haru arms: int8 wire arrays and lost flags
    <root>/MANIFEST.json             all runs, their cells, their arms, and what is rendered

Each run of the archive has the trace of each arm, thus ``render.py`` can make the
payloads of a cell that is not a key cell with no new run on the machines.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import render

ROOT = Path(__file__).resolve().parents[2]
KEY_PROFILES_66 = ("clean", "rand_5", "rand_10", "burst_5_100ms", "burst_10_240ms")
OPUS_ARMS = {
    "casc": {"webrtc_opus_plc": ("strict60",), "webrtc_opus_lbrr": ("strict60",), "webrtc_opus_red1": ("strict60",),
             "webrtc_opus_dred": ("strict60", "adaptive"), "webrtc_opus_dred_nofec": ("strict60", "adaptive"),
             "moq_opus_utt_500@moqx": ("adaptive",), "moq_opus_utt_1500@moqx": ("adaptive",),
             "moq_opus_utt_1500@moqtail": ("adaptive",)},
    "fd": {"webrtc_opus_plc": ("strict60",), "webrtc_opus_lbrr": ("strict60",), "webrtc_opus_dred": ("strict60", "adaptive"),
           "moq_opus_rt_160@moqx": ("age240",), "moq_opus_rt_240@moqx": ("age240",), "moq_opus_rt_240@moqtail": ("age240",)},
}
OPUS_ARMS["casc_short"] = OPUS_ARMS["casc"]
OPUS_ARMS["fd_short"] = OPUS_ARMS["fd"]


def is_key(meta: dict) -> bool:
    if meta["mode"] != "uplink" or meta["seed"] != 0:
        return False
    if meta["set"] == "uplink_loss":
        return (meta["rtt_ms"] == 66 and meta["profile"] in KEY_PROFILES_66) or meta["profile"] == "burst_10_240ms"
    if meta["set"] == "m1b":
        return True
    if meta["set"] == "uplink_cong":
        return meta["rtt_ms"] == 66 and meta["profile"] in ("cap_32kbps", "cap_64kbps", "shared_1500kbps_fifo")
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=ROOT / "data" / "harness_traces")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    packs = args.root / "packs"
    manifest = {"packs": "packs/", "policies": {
        "strict60": "Opus: fixed playout 60 ms after the base delay; late packets are dropped",
        "adaptive": "Opus: playout held up to 1 s for a late packet or a repair packet (jb_dred_adaptive)",
        "age240": "Opus: fixed playout 240 ms after the capture",
        "any": "tokens and latents: a frame counts if it arrives at any time (cascaded consumer)",
        "d240": "tokens and latents: a frame counts if its latency is 240 ms or less (full-duplex consumer)",
    }, "runs": []}
    for meta_path in sorted((args.root / "runs").rglob("meta.json")):
        run = meta_path.parent
        meta = json.loads(meta_path.read_text())
        meta["set"] = run.parent.name
        entry = {"set": meta["set"], "run": run.name, "mode": meta["mode"], "topology": meta["topology"],
                 "rtt_ms": meta["rtt_ms"], "profile": meta["profile"], "seed": meta["seed"],
                 "path": str(run.relative_to(args.root)), "arms": [arm["name"] for arm in meta["arms"]],
                 "traces": sorted(p.name for p in (run / "traces").glob("*.npz")) if (run / "traces").exists() else []}
        if is_key(meta) and entry["traces"]:
            out = args.root / "rendered" / meta["set"] / run.name
            done = out / "rendered.json"
            if done.exists() and not args.force:
                written = json.loads(done.read_text())
            else:
                written = []
                for arm in meta["arms"]:
                    session, short = arm["name"].split(".", 1)
                    if "opus" in short:
                        policies = OPUS_ARMS.get(session, {}).get(short)
                        if policies:
                            written += render.render_run(run, packs, out, [arm["name"]], list(policies), 240.0)
                    else:
                        written += render.render_run(run, packs, out, [arm["name"]], [], 240.0, opus=False)
                out.mkdir(parents=True, exist_ok=True)
                done.write_text(json.dumps(written, indent=1))
            entry["rendered"] = {"path": str(out.relative_to(args.root)), "outputs": written}
            print(f"[export] {meta['set']}/{run.name}: {len(written)} rendered outputs", flush=True)
        manifest["runs"].append(entry)
    (args.root / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    rendered = sum(1 for run in manifest["runs"] if "rendered" in run)
    print(f"[export] {len(manifest['runs'])} runs in the archive, {rendered} with rendered payloads")


if __name__ == "__main__":
    main()

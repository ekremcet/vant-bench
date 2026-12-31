"""Catalog of all network impairment profiles, dynamic trajectories, topologies, and transport/codec arms.

Every arm carries full structured metadata (`media_config`, `sender_config`, `receiver_config`,
`transport_config`, `playout_config`) exposed by `vant-bench list-arms --verbose` and `--json`.
"""

from __future__ import annotations

import re

PROFILES: list[dict] = [
    # Clean & random packet loss
    {"name": "clean", "category": "loss", "stages": "0-6B", "loss_pct": 0.0, "burst_ms": 0.0, "rate_kbps": None,
     "queue": "none", "description": "Propagation delay only (20, 66, or 120 ms RTT); zero loss"},
    {"name": "rand_1", "category": "loss", "stages": "0", "loss_pct": 1.0, "burst_ms": 0.0, "rate_kbps": None,
     "queue": "netem", "description": "1% independent per-packet random loss (offline calibration)"},
    {"name": "rand_3", "category": "loss", "stages": "0-3", "loss_pct": 3.0, "burst_ms": 0.0, "rate_kbps": None,
     "queue": "netem", "description": "3% independent per-packet random loss in each direction"},
    {"name": "rand_5", "category": "loss", "stages": "0-3", "loss_pct": 5.0, "burst_ms": 0.0, "rate_kbps": None,
     "queue": "netem", "description": "5% independent per-packet random loss in each direction"},
    {"name": "rand_10", "category": "loss", "stages": "0-6B", "loss_pct": 10.0, "burst_ms": 0.0, "rate_kbps": None,
     "queue": "netem", "description": "10% independent per-packet random loss in each direction"},
    {"name": "rand_20", "category": "loss", "stages": "0", "loss_pct": 20.0, "burst_ms": 0.0, "rate_kbps": None,
     "queue": "netem", "description": "20% independent per-packet random loss (offline calibration)"},
    # Gilbert-Elliott time-domain bursts & jitter
    {"name": "burst_5_100ms", "category": "burst", "stages": "0-3", "loss_pct": 5.0, "burst_ms": 100.0, "rate_kbps": None,
     "queue": "outage.py", "description": "5% mean loss, 100 ms mean time-domain Gilbert-Elliott outages (both directions)"},
    {"name": "burst_10_240ms", "category": "burst", "stages": "0-6B", "loss_pct": 10.0, "burst_ms": 240.0, "rate_kbps": None,
     "queue": "outage.py", "description": "10% mean loss, 240 ms mean time-domain Gilbert-Elliott outages (both directions)"},
    {"name": "jitter_40ms", "category": "burst", "stages": "1-3", "loss_pct": 0.0, "burst_ms": 0.0, "rate_kbps": None,
     "queue": "netem", "description": "Delay variation (paretonormal distribution, 40 ms jitter envelope)"},
    # Rate-limited byte caps
    {"name": "cap_32kbps", "category": "congestion", "stages": "1-6B", "loss_pct": None, "burst_ms": None, "rate_kbps": 32,
     "queue": "tbf_fifo_600B", "description": "32 kbit/s uplink cap with 150 ms byte FIFO (600 B limit)"},
    {"name": "cap_32kbps_mtu", "category": "congestion", "stages": "1-5", "loss_pct": None, "burst_ms": None, "rate_kbps": 32,
     "queue": "tbf_fifo_2200B", "description": "32 kbit/s uplink cap with MTU-accommodating byte FIFO (150 ms + 1600 B)"},
    {"name": "cap_64kbps", "category": "congestion", "stages": "1-5", "loss_pct": None, "burst_ms": None, "rate_kbps": 64,
     "queue": "tbf_fifo_1200B", "description": "64 kbit/s uplink cap with 150 ms byte FIFO (1200 B limit)"},
    {"name": "cap_64kbps_mtu", "category": "congestion", "stages": "1-5", "loss_pct": None, "burst_ms": None, "rate_kbps": 64,
     "queue": "tbf_fifo_2800B", "description": "64 kbit/s uplink cap with MTU-accommodating byte FIFO (150 ms + 1600 B)"},
    # Shared 1.5 Mbps queues
    {"name": "shared_1500kbps_fifo", "category": "congestion", "stages": "1-5", "loss_pct": None, "burst_ms": None, "rate_kbps": 1500,
     "queue": "tbf_bfifo_150ms", "description": "1.5 Mbit/s uplink shared with 1.8 Mbit/s UDP background flow behind 150 ms byte FIFO"},
    {"name": "shared_1500kbps_pfifo", "category": "congestion", "stages": "1-6B", "loss_pct": None, "burst_ms": None, "rate_kbps": 1500,
     "queue": "tbf_pfifo_23pkt", "description": "1.5 Mbit/s uplink shared with 1.8 Mbit/s UDP background flow behind 23-packet FIFO"},
    {"name": "shared_1500kbps_fqcodel", "category": "congestion", "stages": "1-5", "loss_pct": None, "burst_ms": None, "rate_kbps": 1500,
     "queue": "tbf_fq_codel", "description": "1.5 Mbit/s uplink shared with 1.8 Mbit/s UDP background flow behind fq_codel"},
    # Composite 120 s dynamic trajectories
    {"name": "composite_120s", "category": "dynamic", "stages": "6A-6B", "loss_pct": None, "burst_ms": None, "rate_kbps": None,
     "queue": "time_varying", "description": "120 s trajectory: clean(24s) -> cap_32kbps(24s) -> shared_1500kbps_pfifo(24s) -> burst_10_240ms(24s) -> clean(24s)"},
    {"name": "mobile_commuter_120s", "category": "dynamic", "stages": "6A-6B", "loss_pct": None, "burst_ms": None, "rate_kbps": None,
     "queue": "time_varying", "description": "120 s trajectory: clean(20s) -> burst_10_240ms(20s) -> rand_10(20s) -> cap_32kbps(25s) -> burst_10_240ms(15s) -> clean(20s)"},
    {"name": "office_wifi_pfifo_120s", "category": "dynamic", "stages": "6A-6B", "loss_pct": None, "burst_ms": None, "rate_kbps": None,
     "queue": "time_varying", "description": "120 s trajectory: clean(25s) -> shared_1500kbps_pfifo(30s) -> clean(20s) -> shared_1500kbps_pfifo(25s) -> clean(20s)"},
    {"name": "cap_to_pfifo_flip_120s", "category": "dynamic", "stages": "6A-6B", "loss_pct": None, "burst_ms": None, "rate_kbps": None,
     "queue": "time_varying", "description": "120 s trajectory: cap_32kbps(30s) -> shared_1500kbps_pfifo(30s) -> cap_32kbps(25s) -> burst_10_240ms(15s) -> clean(20s)"},
    # Topologies & relay hops
    {"name": "topo_1hop_netns", "category": "topology", "stages": "1-6B", "loss_pct": None, "burst_ms": None, "rate_kbps": None,
     "queue": "4_netns", "description": "1-hop relay topology (pub -> shaper -> relay -> sub) at 20, 66, or 120 ms RTT"},
    {"name": "topo_2hop_moqtail", "category": "topology", "stages": "6B", "loss_pct": None, "burst_ms": None, "rate_kbps": None,
     "queue": "6_netns", "description": "2-hop MOQT relay chain (pub -> sh1[16ms] -> relay1 -> sh2[50ms] -> relay2 -> sub; edge or core loss: rand_10_core, burst_10_240ms_core)"},
    {"name": "topo_4host_wan", "category": "topology", "stages": "1", "loss_pct": None, "burst_ms": None, "rate_kbps": None,
     "queue": "real_wan", "description": "4-machine wide-area check (m1b) with real WAN latency and jitter"},
]

_BASE_ARMS: list[dict] = [
    # WebSocket
    {"name": "ws_opus", "carrier": "ws", "codec": "opus", "frame_ms": 20.0, "stage": "core",
     "direction": "uplink", "description": "WebSocket over TCP carrying 24 kbit/s 20 ms Opus frames"},
    {"name": "ws_tts_burst_opus", "carrier": "ws", "codec": "opus", "frame_ms": 20.0, "stage": "core",
     "direction": "downlink", "description": "WebSocket downlink TTS burst at 5x real time (Opus 20 ms)"},
    # WebRTC Opus 20 ms
    {"name": "webrtc_opus_plc", "carrier": "webrtc", "codec": "opus", "frame_ms": 20.0, "stage": "core",
     "direction": "uplink", "description": "WebRTC DTLS-SRTP Opus 24 kbit/s 20 ms, Deep PLC concealment"},
    {"name": "webrtc_opus_lbrr", "carrier": "webrtc", "codec": "opus", "frame_ms": 20.0, "stage": "core",
     "direction": "uplink", "description": "WebRTC DTLS-SRTP Opus 24 kbit/s 20 ms, in-band FEC (LBRR)"},
    {"name": "webrtc_opus_red1", "carrier": "webrtc", "codec": "opus", "frame_ms": 20.0, "stage": "core",
     "direction": "uplink", "description": "WebRTC DTLS-SRTP Opus 24 kbit/s 20 ms, RFC 2198 RED (distance 1)"},
    {"name": "webrtc_opus_dred", "carrier": "webrtc", "codec": "opus", "frame_ms": 20.0, "stage": "core",
     "direction": "uplink", "description": "WebRTC DTLS-SRTP Opus 48 kbit/s 20 ms, LBRR + DRED (up to 1000 ms window)"},
    {"name": "webrtc_opus_dred_nofec", "carrier": "webrtc", "codec": "opus", "frame_ms": 20.0, "stage": "core",
     "direction": "uplink", "description": "WebRTC DTLS-SRTP Opus 44 kbit/s 20 ms, DRED without LBRR"},
    {"name": "webrtc_tts_paced_plc", "carrier": "webrtc", "codec": "opus", "frame_ms": 20.0, "stage": "core",
     "direction": "downlink", "description": "WebRTC downlink paced 20 ms RTP (Opus PLC)"},
    {"name": "webrtc_tts_paced_dred", "carrier": "webrtc", "codec": "opus", "frame_ms": 20.0, "stage": "core",
     "direction": "downlink", "description": "WebRTC downlink paced 20 ms RTP (Opus DRED)"},
    # Adapted WebRTC Opus 20/40/60 ms
    {"name": "webrtc_opus_12k_20ms", "carrier": "webrtc", "codec": "opus", "frame_ms": 20.0, "stage": "adapted",
     "direction": "uplink", "description": "Adapted WebRTC Opus 12 kbit/s, 20 ms ptime, Deep PLC"},
    {"name": "webrtc_opus_12k_40ms", "carrier": "webrtc", "codec": "opus", "frame_ms": 40.0, "stage": "adapted",
     "direction": "uplink", "description": "Adapted WebRTC Opus 12 kbit/s, 40 ms ptime, Deep PLC"},
    {"name": "webrtc_opus_16k_60ms", "carrier": "webrtc", "codec": "opus", "frame_ms": 60.0, "stage": "adapted",
     "direction": "uplink", "description": "Adapted WebRTC Opus 16 kbit/s, 60 ms ptime, Deep PLC"},
    {"name": "webrtc_opus_12k_lbrr_40ms", "carrier": "webrtc", "codec": "opus", "frame_ms": 40.0, "stage": "adapted",
     "direction": "uplink", "description": "Adapted WebRTC Opus 12 kbit/s, 40 ms ptime, LBRR requested"},
    {"name": "webrtc_opus_16k_lbrr_40ms", "carrier": "webrtc", "codec": "opus", "frame_ms": 40.0, "stage": "adapted",
     "direction": "uplink", "description": "Adapted WebRTC Opus 16 kbit/s, 40 ms ptime, LBRR active"},
    {"name": "webrtc_opus_dred_low_60ms", "carrier": "webrtc", "codec": "opus", "frame_ms": 60.0, "stage": "adapted",
     "direction": "uplink", "description": "Adapted WebRTC Opus 20 kbit/s, 60 ms ptime, low-rate DRED without LBRR"},
    # Dynamic WebRTC steering arms
    {"name": "webrtc_gcc_naive_dynamic", "carrier": "webrtc", "codec": "opus", "frame_ms": 20.0, "stage": "dynamic",
     "direction": "uplink", "description": "Dynamic WebRTC GCC-style queue-blind ladder (24k/20ms -> 12k/40ms -> 16k/60ms via RTCP XR)"},
    {"name": "webrtc_steering_dynamic", "carrier": "webrtc", "codec": "opus", "frame_ms": 20.0, "stage": "dynamic",
     "direction": "uplink", "description": "Dynamic WebRTC bottleneck-aware queue-drain steering (20/40/60 ms + DRED via RFC 3611 RTCP XR)"},
    # MOQT Opus per-frame & grouped streams
    {"name": "moq_opus_utt_500", "carrier": "moq", "codec": "opus", "frame_ms": 20.0, "stage": "core",
     "direction": "uplink", "description": "MOQT per-frame Opus stream, 500 ms reset deadline (@moqx, @moqtail)"},
    {"name": "moq_opus_utt_1500", "carrier": "moq", "codec": "opus", "frame_ms": 20.0, "stage": "core",
     "direction": "uplink", "description": "MOQT per-frame Opus stream, 1500 ms reset deadline (@moqx, @moqtail, @moqtail2hop)"},
    {"name": "moq_opus_utt_5000", "carrier": "moq", "codec": "opus", "frame_ms": 20.0, "stage": "core",
     "direction": "uplink", "description": "MOQT per-frame Opus stream, 5000 ms reset deadline (@moqx, @moqtail)"},
    {"name": "moq_opus_rt_160", "carrier": "moq", "codec": "opus", "frame_ms": 20.0, "stage": "core",
     "direction": "uplink", "description": "MOQT full-duplex Opus stream, 160 ms real-time reset deadline"},
    {"name": "moq_opus_rt_240", "carrier": "moq", "codec": "opus", "frame_ms": 20.0, "stage": "core",
     "direction": "uplink", "description": "MOQT full-duplex Opus stream, 240 ms real-time reset deadline"},
    {"name": "moq_opus_g2_1500", "carrier": "moq", "codec": "opus", "frame_ms": 20.0, "stage": "adapted",
     "direction": "uplink", "description": "MOQT grouped Opus stream: 2 frames (40 ms) per QUIC stream, 1500 ms reset"},
    {"name": "moq_opus_g4_1500", "carrier": "moq", "codec": "opus", "frame_ms": 20.0, "stage": "adapted",
     "direction": "uplink", "description": "MOQT grouped Opus stream: 4 frames (80 ms) per QUIC stream, 1500 ms reset"},
    {"name": "moq_tts_burst_opus", "carrier": "moq", "codec": "opus", "frame_ms": 20.0, "stage": "core",
     "direction": "downlink", "description": "MOQT downlink TTS burst at 5x real time (Opus)"},
    # MOQT Mimi 8-cb and 32-cb
    {"name": "moq_mimi32_split_1500", "carrier": "moq", "codec": "mimi", "frame_ms": 80.0, "stage": "core",
     "direction": "uplink", "description": "MOQT Mimi 32-cb split: CB0-3 reliable stream (1500 ms) + CB4-31 datagrams (@moqx, @moqtail, @moqtail2hop)"},
    {"name": "moq_mimi32_split_240", "carrier": "moq", "codec": "mimi", "frame_ms": 80.0, "stage": "core",
     "direction": "uplink", "description": "MOQT Mimi 32-cb split for full-duplex: CB0-3 stream (240 ms) + CB4-31 datagrams"},
    {"name": "moq_mimi32_uniform", "carrier": "moq", "codec": "mimi", "frame_ms": 80.0, "stage": "core",
     "direction": "uplink", "description": "MOQT Mimi 32-cb uniform single datagram track (unprotected)"},
    {"name": "moq_mimi32_uniform_rel_1500", "carrier": "moq", "codec": "mimi", "frame_ms": 80.0, "stage": "core",
     "direction": "uplink", "description": "MOQT Mimi 32-cb single reliable stream (1500 ms reset; @moqx, @moqtail, @moqtail2hop)"},
    {"name": "moq_mimi8_split_240", "carrier": "moq", "codec": "mimi", "frame_ms": 80.0, "stage": "core",
     "direction": "uplink", "description": "MOQT Mimi 8-cb split (Moshi native): CB0-3 stream (240 ms) + CB4-7 datagrams"},
    {"name": "moq_mimi8_uniform", "carrier": "moq", "codec": "mimi", "frame_ms": 80.0, "stage": "core",
     "direction": "uplink", "description": "MOQT Mimi 8-cb uniform single datagram track"},
    {"name": "moq_tts_burst_mimi", "carrier": "moq", "codec": "mimi", "frame_ms": 80.0, "stage": "core",
     "direction": "downlink", "description": "MOQT downlink TTS burst at 5x real time (Mimi 32-cb)"},
    # MOQT Haru int8
    {"name": "moq_haru_reliable_1500", "carrier": "moq", "codec": "haru", "frame_ms": 133.3, "stage": "core",
     "direction": "uplink", "description": "MOQT Haru-4B int8 latents (7.5 Hz), reliable stream with 1500 ms reset (@moqx, @moqtail, @moqtail2hop)"},
    {"name": "moq_haru_reliable_240", "carrier": "moq", "codec": "haru", "frame_ms": 133.3, "stage": "core",
     "direction": "uplink", "description": "MOQT Haru-4B int8 latents (7.5 Hz) for full-duplex, reliable stream with 240 ms reset"},
    {"name": "moq_haru_dup1", "carrier": "moq", "codec": "haru", "frame_ms": 133.3, "stage": "core",
     "direction": "uplink", "description": "MOQT Haru-4B int8 datagrams with distance-1 packet duplication"},
    {"name": "moq_haru_unprotected", "carrier": "moq", "codec": "haru", "frame_ms": 133.3, "stage": "core",
     "direction": "uplink", "description": "MOQT Haru-4B int8 unprotected datagrams"},
    {"name": "moq_tts_burst_haru", "carrier": "moq", "codec": "haru", "frame_ms": 133.3, "stage": "core",
     "direction": "downlink", "description": "MOQT downlink TTS burst at 5x real time (Haru int8 latents)"},
]


def _media_config(arm: dict) -> dict:
    name = arm["name"]
    codec = arm["codec"]
    frame_ms = arm["frame_ms"]
    if codec == "opus":
        if "dred_low_60ms" in name:
            bps, loss_hint, fec = 20_000, 25, "DRED (1000 ms cap, no LBRR)"
        elif "dred_nofec" in name:
            bps, loss_hint, fec = 44_000, 25, "DRED (1000 ms cap, no LBRR)"
        elif "dred" in name:
            bps, loss_hint, fec = 48_000, 25, "LBRR + DRED (1000 ms cap)"
        elif "red1" in name:
            bps, loss_hint, fec = 24_000, 0, "RFC 2198 RED distance-1 (PT 63/111)"
        elif "12k_lbrr" in name:
            bps, loss_hint, fec = 12_000, 25, "LBRR requested (suppressed <13 kbps by libopus decide_fec)"
        elif "16k_lbrr" in name:
            bps, loss_hint, fec = 16_000, 25, "LBRR in-band FEC"
        elif "lbrr" in name:
            bps, loss_hint, fec = 24_000, 25, "LBRR in-band FEC"
        elif "12k_" in name:
            bps, loss_hint, fec = 12_000, 0, "Deep PLC only"
        elif "16k_" in name:
            bps, loss_hint, fec = 16_000, 0, "Deep PLC only"
        elif "gcc_naive_dynamic" in name:
            bps, loss_hint, fec = 24_000, 0, "Dynamic switch: 24k/20ms -> 12k/40ms -> 16k/60ms"
        elif "steering_dynamic" in name:
            bps, loss_hint, fec = 24_000, 25, "Dynamic switch: 24k/20ms, 16k/60ms, 48k/20ms LBRR+DRED"
        else:
            bps, loss_hint, fec = 24_000, 0, "Deep PLC only"
        return {
            "codec": "opus",
            "version": "libopus 1.6.1 (DRED + Deep PLC)",
            "sample_rate_hz": 24_000,
            "channels": 1,
            "target_bitrate_bps": bps,
            "rate_control": "VBR (OPUS_APPLICATION_VOIP)",
            "dtx": False,
            "complexity": 10,
            "frame_ms": frame_ms,
            "loss_hint_pct": loss_hint,
            "fec_or_split": fec,
        }
    if codec == "mimi":
        is_8 = "mimi8" in name
        cb = 8 if is_8 else 32
        bps = 1_100 if is_8 else 4_400
        if "split" in name:
            split = f"Split tracks: Track a CB0-3 (6 B, 0.55 kbps) + Track b CB4-{cb - 1} ({6 if is_8 else 39} B)"
        else:
            split = f"Uniform single track: {cb} codebooks x 11-bit MSB ({11 if is_8 else 44} B/frame)"
        return {
            "codec": "mimi",
            "version": "kyutai-mimi-12.5hz",
            "sample_rate_hz": 24_000,
            "channels": 1,
            "target_bitrate_bps": bps,
            "rate_control": "CBR (11 bits/codebook, 12.5 Hz)",
            "dtx": False,
            "complexity": None,
            "frame_ms": 80.0,
            "loss_hint_pct": 0,
            "fec_or_split": split,
        }
    # haru
    dup = "dup1" in name
    return {
        "codec": "haru",
        "version": "haru-4b-7.5hz-int8",
        "sample_rate_hz": 24_000,
        "channels": 1,
        "target_bitrate_bps": 7_920 if dup else 3_960,
        "rate_control": "CBR (64x int8 + fp16 scale = 66 B/frame, 7.5 Hz)",
        "dtx": False,
        "complexity": None,
        "frame_ms": 133.3,
        "loss_hint_pct": 0,
        "fec_or_split": "Distance-1 frame duplication (132 B/pkt)" if dup else "Single 66 B latent frame",
    }


def _sender_config(arm: dict) -> dict:
    name = arm["name"]
    carrier = arm["carrier"]
    downlink = arm["direction"] == "downlink"
    if carrier == "ws":
        return {
            "protocol": "WebSocket (RFC 6455 over plain TCP)",
            "role": "tts_server" if downlink else "uplink_client",
            "mapping": "1 binary WS message per frame (8 B header + payload); in-band KIND_FLUSH on barge-in",
            "group_frames": 1,
            "priority": None,
            "delivery_timeout_ms": 0,
            "timeout_mechanism": "none (TCP reliable ordered stream)",
            "pacing": "5x_tts_burst (TTS_RTF=0.2)" if downlink else "1x_realtime_capture",
        }
    if carrier == "webrtc":
        mapping = "1 RFC 2198 RED RTP packet/frame (PT 63)" if "red1" in name else "1 RTP packet/frame (PT 111, 48 kHz clock)"
        return {
            "protocol": "WebRTC DTLS-SRTP / RTP (webrtc-rs 0.13)",
            "role": "tts_server" if downlink else "uplink_client",
            "mapping": mapping,
            "group_frames": 1,
            "priority": None,
            "delivery_timeout_ms": None,
            "timeout_mechanism": "optional RFC 4585 NACK/RTX (deadline_ms, max_retries=6) or none",
            "pacing": "1x_realtime_rtp_paced",
        }
    # MOQT draft-22
    m_group = re.search(r"_g(\d+)_", name)
    group_frames = int(m_group.group(1)) if m_group else 1
    m_dl = re.search(r"_(\d+)$", name)
    deadline_ms = int(m_dl.group(1)) if m_dl else 0
    if downlink:
        return {
            "protocol": "MOQT draft-22 (moqtail rev 926171a2)",
            "role": "publisher (tts_server)",
            "mapping": "1 uni QUIC stream per utterance (group=utt, object=idx) + ctl flush stream (priority 0)",
            "group_frames": None,
            "priority": {"audio": 128, "ctl": 0},
            "delivery_timeout_ms": 0,
            "timeout_mechanism": "RESET_STREAM(0x1 CANCELLED) + ctl flush on barge-in",
            "pacing": "5x_tts_burst (TTS_RTF=0.2)",
        }
    if "split" in name:
        return {
            "protocol": "MOQT draft-22 (moqtail rev 926171a2)",
            "role": "publisher (uplink_client)",
            "mapping": "Track a (CB0-3): 1 uni QUIC stream/frame; Track b (CB4-N): OBJECT_DATAGRAM",
            "group_frames": 1,
            "priority": {"track_a_semantic": 1, "track_b_acoustic": 128},
            "delivery_timeout_ms": deadline_ms,
            "timeout_mechanism": f"publisher-local RESET_STREAM(0x2) at {deadline_ms} ms on Track a; none on Track b",
            "pacing": "1x_realtime_capture",
        }
    if "uniform" in name and "rel" not in name or "dup1" in name or "unprotected" in name:
        return {
            "protocol": "MOQT draft-22 (moqtail rev 926171a2)",
            "role": "publisher (uplink_client)",
            "mapping": "1 OBJECT_DATAGRAM per frame (unreliable, zero retransmission)",
            "group_frames": 1,
            "priority": 128,
            "delivery_timeout_ms": 0,
            "timeout_mechanism": "none (datagram)",
            "pacing": "1x_realtime_capture",
        }
    mapping = (
        f"{group_frames} frames/group on 1 uni QUIC stream (incremental writes, subgroup_id=first_obj)"
        if group_frames > 1
        else "1 uni QUIC stream per frame (group=seq, subgroup=0, object=0, FIN)"
    )
    return {
        "protocol": "MOQT draft-22 (moqtail rev 926171a2)",
        "role": "publisher (uplink_client)",
        "mapping": mapping,
        "group_frames": group_frames,
        "priority": 128,
        "delivery_timeout_ms": deadline_ms,
        "timeout_mechanism": f"publisher-local RESET_STREAM(0x2 DELIVERY_TIMEOUT) at {deadline_ms} ms from sched_ns",
        "pacing": "1x_realtime_capture",
    }


def _receiver_config(arm: dict) -> dict:
    name = arm["name"]
    carrier = arm["carrier"]
    downlink = arm["direction"] == "downlink"
    if carrier == "ws":
        return {
            "role": "downlink_client (sends 100x20ms mic on barge-in)" if downlink else "uplink_server",
            "subscriber_priority": None,
            "group_order": None,
            "filter_type": None,
            "stop_sending": False,
            "nack_or_xr": "TCP ACK only; timestamps binary WS frames on arrival",
        }
    if carrier == "webrtc":
        if "dynamic" in name:
            fb = "RFC 3550 SR/RR + RFC 3611 RTCP XR VoIP Metrics (SSRC 0x56425431, 1 Hz or 5 Hz)"
        else:
            fb = "RFC 3550 SR/RR (optional RFC 4585 NACK: 20 ms poll, 75 ms retry, max 6 retries, 512-pkt SRTP window)"
        return {
            "role": "downlink_client (sends 100x20ms mic on barge-in)" if downlink else "uplink_server",
            "subscriber_priority": None,
            "group_order": None,
            "filter_type": None,
            "stop_sending": False,
            "nack_or_xr": fb,
        }
    return {
        "role": "subscriber (downlink_client; publishes mic priority 1, 500 ms reset)" if downlink else "subscriber (uplink_server)",
        "subscriber_priority": 128,
        "group_order": "ascending (configurable via MoqSubscriberSpec)",
        "filter_type": "next_object (configurable via MoqSubscriberSpec)",
        "stop_sending": "false by default (configurable via stop_sending_after_ms / stop_sending_on_cancel)",
        "nack_or_xr": "QUIC ACK + optional MOQT ObjectDeliveryTimeout subscribe parameter",
    }


def _transport_config(arm: dict) -> dict:
    carrier = arm["carrier"]
    if carrier == "ws":
        return {
            "stack": "tokio-tungstenite 0.26 over IPv4 TCP",
            "congestion_control": "kernel default TCP CC (Linux CUBIC)",
            "max_uni_streams": None,
            "initial_rtt_ms": None,
            "max_ack_delay_ms": None,
            "tls_or_nodelay": "TLS=off, TCP_NODELAY=true",
        }
    if carrier == "webrtc":
        return {
            "stack": "webrtc-rs 0.13 (DTLS-SRTP over UDP4, host ICE only, mDNS off)",
            "congestion_control": "none (static) or closed-loop RTCP XR SteeringSpec (dynamic)",
            "max_uni_streams": None,
            "initial_rtt_ms": None,
            "max_ack_delay_ms": None,
            "tls_or_nodelay": "DTLS-SRTP=on, fixed UDP port per arm",
        }
    return {
        "stack": "wtransport 0.7.2 / quinn raw QUIC (ALPN moqt-22); relays: moqx (mvfst) & moqtail (quinn)",
        "congestion_control": "bbr (default; configurable bbr|cubic on endpoints & moqx relay)",
        "max_uni_streams": 100_000,
        "initial_rtt_ms": 333,
        "max_ack_delay_ms": 25,
        "tls_or_nodelay": "QUIC TLS 1.3 (NoServerVerification on lab netns), keep_alive=2 s, idle_timeout=30 s",
    }


def _playout_config(arm: dict) -> dict:
    name = arm["name"]
    codec = arm["codec"]
    downlink = arm["direction"] == "downlink"
    if downlink:
        if arm["carrier"] == "webrtc":
            return {
                "policies": ["jb_strict60", "jb_dred_adaptive"],
                "rolling_base_window_ms": 10_000,
                "adaptive_target_ms": 40.0,
                "adaptive_max_wait_ms": 1_000.0,
                "adaptive_catch_up": 0.15,
                "multi_track_sync": "single paced RTP track; modeled 2-word in-flight cursor rollback (paced_1x_webrtc)",
            }
        return {
            "policies": ["burst_greedy_1x"],
            "rolling_base_window_ms": None,
            "adaptive_target_ms": None,
            "adaptive_max_wait_ms": None,
            "adaptive_catch_up": None,
            "multi_track_sync": "1x in-order playout from arr[0] (stall >1 ms gap); halts at min(FLUSH_RECV, RESET_RECV); PlaybackCursorPolicy models naive vs cursor-aligned rollback",
        }
    if codec == "opus":
        return {
            "policies": ["strict40", "strict60", "adaptive", "age240", "ideal"],
            "rolling_base_window_ms": 10_000,
            "adaptive_target_ms": 40.0,
            "adaptive_max_wait_ms": 1_000.0,
            "adaptive_catch_up": 0.15,
            "multi_track_sync": "single track; repair priority OK > LATE_OK > RED > LBRR > DRED > Deep PLC",
        }
    if codec == "mimi":
        sync = (
            "Track 0 (CB0-3) and Track 1 (CB4-N) aligned by clip-local 80 ms frame index under shared deadline (any or d240); missing CBs filled with -1 (ERASED)"
            if "split" in name
            else "single track gated by deadline (any or d240); missing frames filled with -1 (ERASED)"
        )
        return {
            "policies": ["any", "d240"],
            "rolling_base_window_ms": None,
            "adaptive_target_ms": None,
            "adaptive_max_wait_ms": None,
            "adaptive_catch_up": None,
            "multi_track_sync": sync,
        }
    return {
        "policies": ["any", "d240"],
        "rolling_base_window_ms": None,
        "adaptive_target_ms": None,
        "adaptive_max_wait_ms": None,
        "adaptive_catch_up": None,
        "multi_track_sync": "haru_dup1 merges fmin(latency[i], latency[i+1]) within clip; lost frames marked .lost=True (offline zero/repeat/1-frame lerp)"
        if "dup1" in name
        else "single track gated by deadline (any or d240); lost frames marked .lost=True",
    }


def _enrich_arm(arm: dict) -> dict:
    return {
        **arm,
        "media_config": _media_config(arm),
        "sender_config": _sender_config(arm),
        "receiver_config": _receiver_config(arm),
        "transport_config": _transport_config(arm),
        "playout_config": _playout_config(arm),
    }


ARMS: list[dict] = [_enrich_arm(arm) for arm in _BASE_ARMS]

__all__ = ["ARMS", "PROFILES"]

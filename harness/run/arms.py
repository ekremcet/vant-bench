"""The arms of the transport harness: carrier, relay, and payload pack of each one.

An arm name is ``<session>.<arm>`` or ``<session>.<arm>@<relay>``. The position of an arm
in :data:`ALL` gives its client port (20000 + position), which names the arm in the
packet counters.

Uplink arms (the client sends the pack):

    ws_opus                      WebSocket on TCP, Opus 24 kbit/s
    webrtc_opus_<mode>           WebRTC DTLS-SRTP: plc, lbrr, red1, dred, dred_nofec
    moq_opus_utt_<D>             MOQT, one stream for each Opus frame, reset after D ms (cascaded)
    moq_opus_rt_<D>              the same with a real-time deadline (full duplex)
    moq_mimi<N>_split_<D>        track a: codebooks 0 to 3, priority 1, stream with reset after D ms;
                                 track b: the other codebooks, priority 128, datagrams
    moq_mimi<N>_uniform          one track, all codebooks, datagrams (no protection)
    moq_mimi32_uniform_rel_<D>   one track, all codebooks, stream with reset after D ms
    moq_haru_reliable_<D>        Haru int8 latents, stream with reset after D ms
    moq_haru_dup1                datagrams; each one also has the frame before
    moq_haru_unprotected         datagrams

Downlink arms (the server sends the pack; the client sends the barge-in):

    webrtc_tts_paced_<mode>      one RTP packet each 20 ms (plc, dred)
    ws_tts_burst_opus            WebSocket, frames at 5 times real time
    moq_tts_burst_<codec>        MOQT, one stream for each utterance, frames at 5 times real time

Stage 5 arms (uplink; they are at the end of :data:`ALL`, thus the ports of the other arms do not change):

    webrtc_opus_<adapted mode>   WebRTC with Opus at a lower rate and a packet time of 20, 40, or 60 ms:
                                 12k_20ms, 12k_40ms, 16k_60ms, 12k_lbrr_40ms, 16k_lbrr_40ms, dred_low_60ms
    moq_opus_g<K>_1500           MOQT, K Opus frames of 20 ms on one stream (K = 2, 4), reset 1500 ms after
                                 the first frame of the group (cascaded)
"""

from __future__ import annotations

RELAYS = ("moqx", "moqtail")
OPUS_MODES = ("plc", "lbrr", "red1", "dred", "dred_nofec")
ADAPTED_OPUS_MODES = ("12k_20ms", "12k_40ms", "16k_60ms", "12k_lbrr_40ms", "16k_lbrr_40ms", "dred_low_60ms")
GROUP_FRAMES = (2, 4)


def _moq(session: str, arm: str, pack: str) -> list[dict]:
    return [{"name": f"{session}.{arm}@{relay}", "carrier": "moq", "relay": relay, "pack": f"{session}__{pack}"}
            for relay in RELAYS]


def uplink(session: str) -> list[dict]:
    """Arms of an uplink session: ``casc``, ``casc_short``, ``fd``, or ``fd_short``."""
    fd = session.startswith("fd")
    arms = [{"name": f"{session}.webrtc_opus_{m}", "carrier": "webrtc", "pack": f"{session}__opus_{m}__plain"}
            for m in OPUS_MODES]
    if fd:
        for deadline in (160, 240):
            arms += _moq(session, f"moq_opus_rt_{deadline}", f"opus_plc__stream{deadline}")
        arms += _moq(session, "moq_mimi8_split_240", "mimi8_split__split240")
        arms += _moq(session, "moq_mimi8_uniform", "mimi8_uniform__dgram")
        arms += _moq(session, "moq_mimi32_split_240", "mimi32_split__split240")
        arms += _moq(session, "moq_mimi32_uniform", "mimi32_uniform__dgram")
        arms += _moq(session, "moq_haru_reliable_240", "haru_int8__stream240")
    else:
        arms.insert(0, {"name": f"{session}.ws_opus", "carrier": "ws", "pack": f"{session}__opus_plc__plain"})
        for deadline in (500, 1500, 5000):
            arms += _moq(session, f"moq_opus_utt_{deadline}", f"opus_plc__stream{deadline}")
        arms += _moq(session, "moq_mimi32_split_1500", "mimi32_split__split1500")
        arms += _moq(session, "moq_mimi32_uniform", "mimi32_uniform__dgram")
        arms += _moq(session, "moq_mimi32_uniform_rel_1500", "mimi32_uniform__stream1500")
        arms += _moq(session, "moq_haru_reliable_1500", "haru_int8__stream1500")
    arms += _moq(session, "moq_haru_dup1", "haru_dup1__dgram")
    arms += _moq(session, "moq_haru_unprotected", "haru_int8__dgram")
    return arms


def downlink(session: str = "tts") -> list[dict]:
    arms = [{"name": f"{session}.webrtc_tts_paced_{m}", "carrier": "webrtc", "pack": f"{session}__opus_{m}__plain"}
            for m in ("plc", "dred")]
    arms.append({"name": f"{session}.ws_tts_burst_opus", "carrier": "ws", "pack": f"{session}__opus_plc__stream0__burst"})
    for codec, variant in (("opus", "opus_plc"), ("mimi", "mimi32_uniform"), ("haru", "haru_int8")):
        arms += _moq(session, f"moq_tts_burst_{codec}", f"{variant}__stream0__burst")
    return arms


def stage5(session: str) -> list[dict]:
    """The added arms of Stage 5 for an uplink session (``casc`` or ``fd``)."""
    arms = [{"name": f"{session}.webrtc_opus_{m}", "carrier": "webrtc", "pack": f"{session}__opus_{m}__plain"}
            for m in ADAPTED_OPUS_MODES]
    if not session.startswith("fd"):
        for frames in GROUP_FRAMES:
            arms += _moq(session, f"moq_opus_g{frames}_1500", f"opus_plc__stream1500g{frames}")
    return arms


ALL = uplink("casc") + uplink("fd") + uplink("casc_short") + uplink("fd_short") + downlink()
ALL += stage5("casc") + stage5("fd")
PORT = {arm["name"]: 20000 + index for index, arm in enumerate(ALL)}
BY_NAME = {arm["name"]: arm for arm in ALL}


def select(sessions: list[str], only: list[str] | None = None, exact: list[str] | None = None) -> list[dict]:
    """Arms of the sessions. ``only``: substrings that an arm name must contain (any of them).
    ``exact``: full arm names."""
    arms = [arm for arm in ALL if arm["name"].split(".")[0] in sessions]
    if only:
        arms = [arm for arm in arms if any(text in arm["name"] for text in only)]
    if exact:
        arms = [arm for arm in arms if arm["name"] in exact]
    return arms

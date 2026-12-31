"""ctypes wrapper over libopus 1.6.x (built with DRED and Deep PLC).

All arms are mono, 24 kHz API rate, VBR, VOIP application. The arms of Stage 0 to Stage 3
use 20 ms frames:

    opus_plc         24 kbps, no redundancy. The decoder conceals each loss with Deep PLC.
    opus_lbrr        24 kbps total, in-band FEC (LBRR) on.
    opus_red1        24 kbps, each packet also carries the previous packet (RFC 2198, distance 1).
    opus_dred        LBRR + DRED (maximum window 1000 ms). The total rate is raised so
                     that the measured base layer stays near 24 kbps (see ``DRED_TOTAL_BPS``).
    opus_dred_nofec  Extra arm: DRED without LBRR, at a wire rate near that of ``opus_plc``.

The adapted arms of Stage 5 have a lower rate and, in most cases, a longer packet time
(``ADAPTED``; a sender that adapts to a link of 32 kbit/s):

    opus_12k_20ms       12 kbps, 20 ms, no redundancy (the rate alone)
    opus_12k_40ms       12 kbps, 40 ms, no redundancy
    opus_16k_60ms       16 kbps, 60 ms, no redundancy
    opus_12k_lbrr_40ms  12 kbps total, 40 ms, LBRR requested. libopus 1.6.1 does not make LBRR
                        data below 13 kbps (``decide_fec()`` in src/opus_encoder.c), thus the
                        packets of this arm have none.
    opus_16k_lbrr_40ms  16 kbps total, 40 ms, LBRR on: the lowest of the tested rates with LBRR data.
    opus_dred_low_60ms  20 kbps total, 60 ms, DRED without LBRR (maximum window 1000 ms).

Any other setting: ``OpusConfig.custom(bitrate_bps, frame_ms, inband_fec, dred)``.

The receiver model is offline: a lost frame is repaired from a later packet when
one arrives (LBRR: next packet, RED: next packet, DRED: next received packet
inside the 1 s window). This ignores the playout delay that such a repair needs,
which is favourable to Opus.
"""

from __future__ import annotations

import ctypes as C
from dataclasses import dataclass

import numpy as np

from .paths import find_opus_lib

SAMPLE_RATE = 24_000
OPUS_LIB = find_opus_lib()

FRAME_MS = 20  # packet time of the Stage 0 to Stage 3 arms, and the default
FRAME_MS_CHOICES = (20, 40, 60)
OPUS_APPLICATION_VOIP = 2048
OPUS_OK = 0

_SET_BITRATE = 4002
_SET_VBR = 4006
_SET_COMPLEXITY = 4010
_SET_INBAND_FEC = 4012
_SET_PACKET_LOSS_PERC = 4014
_GET_LOOKAHEAD = 4027
_SET_DRED_DURATION = 4050

BASE_BPS = 24_000
# Sender protection profile of the LBRR and DRED arms (expected loss, percent).
# libopus scales LBRR and DRED redundancy with this value. 25 is above the
# highest average loss in the test grid and gives DRED its largest share, so
# this is the most robust profile. It is the same in all loss regimes.
PROTECT_LOSS_PERC = 25
DRED_DURATION = 100  # units of 10 ms -> maximum window of 1000 ms
# libopus 1.6.1 takes the DRED bits out of the total rate (compute_dred_bitrate()
# in src/opus_encoder.c). With LBRR on, DRED gets at most 0.7 * (total - 20000) and
# the redundancy that fits in this share sets the real window (scripts/dred_window.py):
#   total 33.3 kbps (nominal base 24.0 kbps): 4 DRED chunks = 160 ms
#   total 48.0 kbps (nominal base 28.4 kbps): 11 DRED chunks = 440 ms
# The full 1000 ms window needs a total rate near 96 kbps. 48 kbps is used
# here: the measured base layer is near 24 kbps on speech with pauses (VBR).
DRED_TOTAL_BPS = 48_000
# Without LBRR, DRED gets 0.8 * (total - 12000). Below 44768 bps the DRED
# quantizer stays coarse, and the share covers the full 1000 ms window.
DRED_NOFEC_TOTAL_BPS = 44_000

# Stage 5: the lowest total rate of 20 to 24 kbps at which the packets of 60 ms have DRED data
# and the wire rate stays below 32 kbit/s. Without LBRR, DRED gets 0.8 * (total - 12000).
DRED_LOW_TOTAL_BPS = 20_000

MODES = ("opus_plc", "opus_lbrr", "opus_red1", "opus_dred")
EXTRA_MODES = ("opus_dred_nofec",)
# name: (total rate in bps, packet time in ms, LBRR requested, DRED duration in units of 10 ms)
ADAPTED = {
    "opus_12k_20ms": (12_000, 20, False, 0),
    "opus_12k_40ms": (12_000, 40, False, 0),
    "opus_16k_60ms": (16_000, 60, False, 0),
    "opus_12k_lbrr_40ms": (12_000, 40, True, 0),
    "opus_16k_lbrr_40ms": (16_000, 40, True, 0),
    "opus_dred_low_60ms": (DRED_LOW_TOTAL_BPS, 60, False, DRED_DURATION),
}
ADAPTED_MODES = tuple(ADAPTED)

_lib = None


def lib() -> C.CDLL:
    global _lib
    if _lib is None:
        if not OPUS_LIB.exists():
            raise FileNotFoundError(f"{OPUS_LIB} not found; run scripts/build_opus.sh")
        _lib = C.CDLL(str(OPUS_LIB))
        _lib.opus_get_version_string.restype = C.c_char_p
        _lib.opus_encoder_create.restype = C.c_void_p
        _lib.opus_encoder_create.argtypes = [C.c_int32, C.c_int, C.c_int, C.POINTER(C.c_int)]
        _lib.opus_encoder_destroy.argtypes = [C.c_void_p]
        # The ctl functions are variadic. ctypes passes the arguments after
        # ``argtypes`` with the variadic convention, which arm64 macOS needs.
        _lib.opus_encoder_ctl.restype = C.c_int
        _lib.opus_encoder_ctl.argtypes = [C.c_void_p, C.c_int]
        _lib.opus_decoder_ctl.restype = C.c_int
        _lib.opus_decoder_ctl.argtypes = [C.c_void_p, C.c_int]
        _lib.opus_encode_float.restype = C.c_int32
        _lib.opus_encode_float.argtypes = [C.c_void_p, C.POINTER(C.c_float), C.c_int, C.c_char_p, C.c_int32]
        _lib.opus_decoder_create.restype = C.c_void_p
        _lib.opus_decoder_create.argtypes = [C.c_int32, C.c_int, C.POINTER(C.c_int)]
        _lib.opus_decoder_destroy.argtypes = [C.c_void_p]
        _lib.opus_decode_float.restype = C.c_int
        _lib.opus_decode_float.argtypes = [C.c_void_p, C.c_char_p, C.c_int32, C.POINTER(C.c_float), C.c_int, C.c_int]
        _lib.opus_packet_has_lbrr.restype = C.c_int
        _lib.opus_packet_has_lbrr.argtypes = [C.c_char_p, C.c_int32]
        _lib.opus_packet_parse.restype = C.c_int
        _lib.opus_packet_parse.argtypes = [
            C.c_char_p, C.c_int32, C.POINTER(C.c_ubyte), C.c_void_p, C.POINTER(C.c_int16), C.POINTER(C.c_int),
        ]
        _lib.opus_dred_decoder_create.restype = C.c_void_p
        _lib.opus_dred_decoder_create.argtypes = [C.POINTER(C.c_int)]
        _lib.opus_dred_decoder_destroy.argtypes = [C.c_void_p]
        _lib.opus_dred_alloc.restype = C.c_void_p
        _lib.opus_dred_alloc.argtypes = [C.POINTER(C.c_int)]
        _lib.opus_dred_free.argtypes = [C.c_void_p]
        _lib.opus_dred_parse.restype = C.c_int
        _lib.opus_dred_parse.argtypes = [
            C.c_void_p, C.c_void_p, C.c_char_p, C.c_int32, C.c_int32, C.c_int32, C.POINTER(C.c_int), C.c_int,
        ]
        _lib.opus_decoder_dred_decode_float.restype = C.c_int
        _lib.opus_decoder_dred_decode_float.argtypes = [
            C.c_void_p, C.c_void_p, C.c_int32, C.POINTER(C.c_float), C.c_int32,
        ]
    return _lib


def version() -> str:
    return lib().opus_get_version_string().decode()


def _check(code: int, what: str) -> int:
    if code < 0:
        raise RuntimeError(f"libopus error {code} in {what}")
    return code


@dataclass(frozen=True)
class OpusConfig:
    mode: str
    bitrate: int = BASE_BPS
    fec: bool = False
    loss_perc: int = 0
    dred_duration: int = 0
    red_distance: int = 0
    frame_ms: int = FRAME_MS

    def __post_init__(self):
        if self.frame_ms not in FRAME_MS_CHOICES:
            raise ValueError(f"packet time {self.frame_ms} ms: use one of {FRAME_MS_CHOICES}")

    @staticmethod
    def custom(bitrate_bps: int, frame_ms: int = FRAME_MS, inband_fec: bool = False, dred: int = 0,
               mode: str = "opus_custom") -> "OpusConfig":
        """An explicit setting. ``dred``: the DRED duration in units of 10 ms (0 = off).

        The sender protection profile (``PROTECT_LOSS_PERC``) is on when LBRR or DRED is on.
        """
        protected = inband_fec or dred > 0
        return OpusConfig(mode, bitrate=int(bitrate_bps), fec=bool(inband_fec),
                          loss_perc=PROTECT_LOSS_PERC if protected else 0, dred_duration=int(dred), frame_ms=int(frame_ms))

    @staticmethod
    def for_mode(mode: str) -> "OpusConfig":
        if mode in ADAPTED:
            bitrate, frame_ms, fec, dred = ADAPTED[mode]
            return OpusConfig.custom(bitrate, frame_ms, fec, dred, mode=mode)
        if mode == "opus_plc":
            return OpusConfig(mode)
        if mode == "opus_lbrr":
            return OpusConfig(mode, fec=True, loss_perc=PROTECT_LOSS_PERC)
        if mode == "opus_red1":
            return OpusConfig(mode, red_distance=1)
        if mode == "opus_dred":
            return OpusConfig(
                mode, bitrate=DRED_TOTAL_BPS, fec=True, loss_perc=PROTECT_LOSS_PERC, dred_duration=DRED_DURATION
            )
        if mode == "opus_dred_nofec":
            return OpusConfig(
                mode, bitrate=DRED_NOFEC_TOTAL_BPS, loss_perc=PROTECT_LOSS_PERC, dred_duration=DRED_DURATION
            )
        raise ValueError(f"unknown Opus mode {mode!r}")


class Encoder:
    def __init__(self, config: OpusConfig, sample_rate: int = SAMPLE_RATE, complexity: int = 10):
        L = lib()
        err = C.c_int(0)
        self.sample_rate = sample_rate
        self.frame = sample_rate * config.frame_ms // 1000
        self._st = L.opus_encoder_create(sample_rate, 1, OPUS_APPLICATION_VOIP, C.byref(err))
        _check(err.value, "opus_encoder_create")
        self._ctl(_SET_BITRATE, config.bitrate)
        self._ctl(_SET_VBR, 1)
        self._ctl(_SET_COMPLEXITY, complexity)
        self._ctl(_SET_INBAND_FEC, 1 if config.fec else 0)
        self._ctl(_SET_PACKET_LOSS_PERC, config.loss_perc)
        if config.dred_duration:
            self._ctl(_SET_DRED_DURATION, config.dred_duration)
        look = C.c_int32(0)
        _check(L.opus_encoder_ctl(C.c_void_p(self._st), C.c_int(_GET_LOOKAHEAD), C.byref(look)), "GET_LOOKAHEAD")
        self.lookahead = look.value
        self._buf = C.create_string_buffer(4000)

    def _ctl(self, request: int, value: int) -> None:
        _check(lib().opus_encoder_ctl(C.c_void_p(self._st), C.c_int(request), C.c_int32(value)), f"encoder ctl {request}")

    def encode(self, frame: np.ndarray) -> bytes:
        frame = np.ascontiguousarray(frame, dtype=np.float32)
        assert frame.shape == (self.frame,)
        n = lib().opus_encode_float(
            self._st, frame.ctypes.data_as(C.POINTER(C.c_float)), self.frame, self._buf, len(self._buf)
        )
        return self._buf.raw[: _check(n, "opus_encode_float")]

    def __del__(self):
        if getattr(self, "_st", None):
            lib().opus_encoder_destroy(self._st)
            self._st = None


class Decoder:
    """Decoder with Deep PLC (decoder complexity >= 5) and optional DRED."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, complexity: int = 10, dred: bool = False,
                 frame_ms: int = FRAME_MS):
        L = lib()
        err = C.c_int(0)
        self.sample_rate = sample_rate
        self.frame = sample_rate * frame_ms // 1000
        self._st = L.opus_decoder_create(sample_rate, 1, C.byref(err))
        _check(err.value, "opus_decoder_create")
        _check(L.opus_decoder_ctl(C.c_void_p(self._st), C.c_int(_SET_COMPLEXITY), C.c_int32(complexity)), "dec complexity")
        self._out = np.zeros(self.frame * 6, dtype=np.float32)
        self._dred_dec = self._dred = None
        if dred:
            self._dred_dec = L.opus_dred_decoder_create(C.byref(err))
            _check(err.value, "opus_dred_decoder_create")
            self._dred = L.opus_dred_alloc(C.byref(err))
            _check(err.value, "opus_dred_alloc")

    def _ptr(self):
        return self._out.ctypes.data_as(C.POINTER(C.c_float))

    def decode(self, packet: bytes) -> np.ndarray:
        n = lib().opus_decode_float(self._st, packet, len(packet), self._ptr(), self.frame, 0)
        return self._out[: _check(n, "opus_decode_float")].copy()

    def conceal(self) -> np.ndarray:
        """Packet loss concealment for one frame (Deep PLC)."""
        n = lib().opus_decode_float(self._st, None, 0, self._ptr(), self.frame, 0)
        return self._out[: _check(n, "opus_decode_float(plc)")].copy()

    def decode_lbrr(self, next_packet: bytes) -> np.ndarray:
        """Decode the frame before ``next_packet`` from its in-band FEC data."""
        n = lib().opus_decode_float(self._st, next_packet, len(next_packet), self._ptr(), self.frame, 1)
        return self._out[: _check(n, "opus_decode_float(fec)")].copy()

    def dred_parse(self, packet: bytes) -> int:
        """Parse all DRED data of ``packet`` (up to 1 s); returns the samples of history it covers."""
        end = C.c_int(0)
        n = lib().opus_dred_parse(
            self._dred_dec, self._dred, packet, len(packet), self.sample_rate, self.sample_rate, C.byref(end), 0
        )
        return max(0, n)

    def dred_decode(self, offset_samples: int) -> np.ndarray:
        """Decode the frame that starts ``offset_samples`` before the parsed packet."""
        n = lib().opus_decoder_dred_decode_float(self._st, self._dred, offset_samples, self._ptr(), self.frame)
        return self._out[: _check(n, "opus_decoder_dred_decode_float")].copy()

    def __del__(self):
        L = lib()
        if getattr(self, "_dred", None):
            L.opus_dred_free(self._dred)
            self._dred = None
        if getattr(self, "_dred_dec", None):
            L.opus_dred_decoder_destroy(self._dred_dec)
            self._dred_dec = None
        if getattr(self, "_st", None):
            L.opus_decoder_destroy(self._st)
            self._st = None


def has_lbrr(packet: bytes) -> bool:
    return lib().opus_packet_has_lbrr(packet, len(packet)) > 0


def base_size(packet: bytes) -> int:
    """Packet size without padding. DRED travels as an extension in the padding."""
    toc = C.c_ubyte(0)
    sizes = (C.c_int16 * 48)()
    offset = C.c_int(0)
    n = _check(
        lib().opus_packet_parse(packet, len(packet), C.byref(toc), None, sizes, C.byref(offset)), "opus_packet_parse"
    )
    return offset.value + sum(sizes[:n])


@dataclass
class Encoded:
    config: OpusConfig
    packets: list[bytes]
    num_samples: int  # samples of the source signal
    lookahead: int
    sample_rate: int

    @property
    def frame(self) -> int:
        return self.sample_rate * self.config.frame_ms // 1000


def encode(pcm: np.ndarray, mode: "str | OpusConfig", sample_rate: int = SAMPLE_RATE) -> Encoded:
    """Encode mono float32 ``pcm``. Extra frames are appended to flush the encoder delay.

    ``mode``: the name of an arm, or an :class:`OpusConfig` (``OpusConfig.custom``).
    """
    config = mode if isinstance(mode, OpusConfig) else OpusConfig.for_mode(mode)
    enc = Encoder(config, sample_rate)
    frame = enc.frame
    pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
    total = len(pcm) + enc.lookahead
    count = -(-total // frame)
    padded = np.zeros(count * frame, dtype=np.float32)
    padded[: len(pcm)] = pcm
    packets = [enc.encode(padded[i * frame : (i + 1) * frame]) for i in range(count)]
    return Encoded(config, packets, len(pcm), enc.lookahead, sample_rate)


# RFC 2198: 4 header bytes for each redundant block, 1 for the primary block.
RED_BLOCK_HEADER = 4
RED_PRIMARY_HEADER = 1
# RTP (12) + UDP (8) + IPv4 (20) for each packet.
TRANSPORT_HEADER = 40


def wire_sizes(encoded: Encoded) -> np.ndarray:
    """Payload bytes of each packet on the wire."""
    sizes = np.array([len(p) for p in encoded.packets], dtype=np.int64)
    d = encoded.config.red_distance
    if d:
        out = sizes + RED_PRIMARY_HEADER
        for k in range(1, d + 1):
            out[k:] += sizes[:-k] + RED_BLOCK_HEADER
        return out
    return sizes


def wire_stats(encoded: Encoded) -> dict:
    """Measured bit rates. ``payload`` counts codec bytes and RED headers only."""
    sizes = wire_sizes(encoded)
    seconds = len(sizes) * encoded.config.frame_ms / 1000
    base = np.array([base_size(p) for p in encoded.packets], dtype=np.int64)
    raw = np.array([len(p) for p in encoded.packets], dtype=np.int64)
    return {
        "packets": int(len(sizes)),
        "seconds": seconds,
        "payload_bytes": int(sizes.sum()),
        "payload_kbps": float(sizes.sum() * 8 / seconds / 1000),
        "base_kbps": float(base.sum() * 8 / seconds / 1000),
        "extension_kbps": float((raw - base).sum() * 8 / seconds / 1000),
        "transport_kbps": float((sizes.sum() + TRANSPORT_HEADER * len(sizes)) * 8 / seconds / 1000),
        "lbrr_packet_fraction": float(np.mean([has_lbrr(p) for p in encoded.packets])),
    }


def received_frames(encoded: Encoded, lost: np.ndarray) -> list[bytes | None]:
    """Frame payloads the receiver has after RED repair (``None`` = still missing)."""
    packets = encoded.packets
    lost = np.asarray(lost, dtype=bool)
    assert len(lost) == len(packets)
    d = encoded.config.red_distance
    frames: list[bytes | None] = []
    for i, packet in enumerate(packets):
        ok = not lost[i]
        for k in range(1, d + 1):
            ok = ok or (i + k < len(packets) and not lost[i + k])
        frames.append(packet if ok else None)
    return frames


def decode(encoded: Encoded, lost: np.ndarray | None = None, deep_plc: bool = True) -> tuple[np.ndarray, dict]:
    """Decode with the loss pattern ``lost`` (one flag for each packet).

    Returns the signal aligned to the encoder input (same length) and repair counts.
    """
    packets = encoded.packets
    n = len(packets)
    if lost is None:
        lost = np.zeros(n, dtype=bool)
    frames = received_frames(encoded, lost)
    use_dred = encoded.config.dred_duration > 0
    use_lbrr = encoded.config.fec
    dec = Decoder(encoded.sample_rate, complexity=10 if deep_plc else 0, dred=use_dred,
                  frame_ms=encoded.config.frame_ms)
    frame = dec.frame
    out = np.zeros(n * frame, dtype=np.float32)
    counts = {"frames": n, "lost_packets": int(np.sum(lost)), "missing": 0, "lbrr": 0, "dred": 0, "plc": 0}
    counts["missing"] = sum(f is None for f in frames)

    i = 0
    while i < n:
        if frames[i] is not None:
            out[i * frame : (i + 1) * frame] = dec.decode(frames[i])
            i += 1
            continue
        j = i
        while j < n and frames[j] is None:
            j += 1
        run = j - i
        nxt = frames[j] if j < n else None
        dred_samples = 0
        if nxt is not None and use_dred:
            dred_samples = dec.dred_parse(nxt)
        for fr in range(run):
            k = i + fr
            if nxt is not None and use_lbrr and fr == run - 1 and has_lbrr(nxt):
                pcm = dec.decode_lbrr(nxt)
                counts["lbrr"] += 1
            elif nxt is not None and dred_samples > 0:
                offset = (run - fr) * frame
                pcm = dec.dred_decode(offset)
                counts["dred" if offset <= dred_samples else "plc"] += 1
            else:
                pcm = dec.conceal()
                counts["plc"] += 1
            out[k * frame : k * frame + len(pcm)] = pcm
        i = j
    aligned = out[encoded.lookahead : encoded.lookahead + encoded.num_samples]
    if len(aligned) < encoded.num_samples:
        aligned = np.pad(aligned, (0, encoded.num_samples - len(aligned)))
    return aligned, counts

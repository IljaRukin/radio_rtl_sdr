"""Burst grouping, channel decoding and message parsing.

The demodulator in :mod:`gsmdec.demod` returns individual bursts with soft
bits.  This module puts them back into the GSM TDMA grid (8 timeslots x
frames), decodes the logical channels it recognises, and parses the LAPDm /
RR payload of xCCH blocks.

Decoded channels
----------------
* SCH  -- synchronisation burst -> frame number + BSIC
* RACH -- access burst -> random-access value (requires a known BSIC)
* xCCH -- four consecutive normal bursts -> 184-bit LAPDm frame
* TCH/F -- eight consecutive normal bursts -> 260 speech bits (class-1 CRC)

The receiver is intentionally conservative about weak CRCs: SCH/RACH are
validated with the CRC built into the channel code, and TCH/F (whose CRC is
only three bits) additionally requires a decent soft-bit fit.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import constants as C
from .bursts import (
    Burst,
    extract_access_data,
    extract_normal_data,
    extract_sch_data,
    extract_xcch_burst,
)
from .coding import (
    soft_quality,
    xcch_decode,
    xcch_encode,
)
from .lapdm import LapdmFrame, describe_lapdm, parse_lapdm
from .rach import RachInfo, decode_rach as _decode_rach_bits, encode_rach
from .sch import SchInfo, decode_sch, encode_sch
from .tch_f import (
    TchFBlock,
    decode_tch_f_bursts,
    encode_tch_f,
    tch_f_burst_unmap,
    tch_f_deinterleave,
)


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------
@dataclass
class DecodedMessage:
    """One decoded logical-channel block."""

    channel: str                       #: "SCH", "RACH", "xCCH", "TCH/F"
    slot: int
    frame_index: int
    frame_number: Optional[int] = None
    tsc: Optional[int] = None
    crc_ok: bool = False
    quality: float = 0.0
    info_bits: Optional[np.ndarray] = None
    lapdm: Optional[LapdmFrame] = None
    sch: Optional[SchInfo] = None
    rach: Optional[RachInfo] = None
    tch: Optional[TchFBlock] = None
    flags: dict = field(default_factory=dict)

    @property
    def description(self) -> str:
        fn = "-" if self.frame_number is None else str(self.frame_number)
        prefix = f"slot {self.slot} fn {fn}"
        if self.tsc is not None:
            prefix += f" tsc {self.tsc}"
        if self.channel == "SCH" and self.sch is not None:
            return (f"{prefix} SCH BSIC={self.sch.bsic} "
                    f"(NCC={self.sch.ncc} BCC={self.sch.bcc}) "
                    f"T1={self.sch.t1} T2={self.sch.t2} T3={self.sch.t3}")
        if self.channel == "RACH" and self.rach is not None:
            return (f"{prefix} RACH RA={self.rach.ra:#04x} "
                    f"BSIC={self.rach.bsic} q={self.quality:.2f}")
        if self.channel == "xCCH":
            lap = (describe_lapdm(self.lapdm) if self.lapdm is not None
                   else (self.info_bits.tobytes().hex() if self.info_bits is not None else ""))
            return f"{prefix} xCCH {lap}"
        if self.channel == "TCH/F" and self.tch is not None:
            return (f"{prefix} TCH/F crc={'ok' if self.crc_ok else 'bad'} "
                    f"q={self.quality:.2f} speech={self.tch.speech_bits.tobytes().hex()[:48]}...")
        return prefix

    def as_dict(self, max_bits: int = 256) -> dict:
        out: dict = {
            "channel": self.channel,
            "slot": self.slot,
            "frame_index": self.frame_index,
            "frame_number": self.frame_number,
            "tsc": self.tsc,
            "crc_ok": bool(self.crc_ok),
            "quality": round(float(self.quality), 4),
            "flags": self.flags,
        }
        if self.info_bits is not None:
            bits = np.asarray(self.info_bits, dtype=np.int8)
            out["info_bits"] = bits[:max_bits].tolist()
            out["info_hex"] = np.packbits(bits[:len(bits) // 8 * 8]).tobytes().hex()
        if self.sch is not None:
            out["sch"] = {
                "t1": self.sch.t1, "t2": self.sch.t2, "t3": self.sch.t3,
                "t3p": self.sch.t3p, "ncc": self.sch.ncc,
                "bcc": self.sch.bcc, "bsic": self.sch.bsic,
                "frame_number": self.sch.frame_number,
            }
        if self.rach is not None:
            out["rach"] = {"ra": self.rach.ra, "bsic": self.rach.bsic}
        if self.lapdm is not None:
            out["lapdm"] = {
                "raw_hex": self.lapdm.raw.hex(),
                "format": self.lapdm.format,
                "sapi": self.lapdm.sapi,
                "cr": self.lapdm.cr,
                "control": self.lapdm.control,
                "control_type": self.lapdm.control_type,
                "u_function": self.lapdm.u_function,
                "length": self.lapdm.length,
                "more": self.lapdm.more,
                "idle": self.lapdm.idle,
                "l1_power": self.lapdm.l1_power,
                "l1_timing_advance": self.lapdm.l1_timing_advance,
                "pd": self.lapdm.pd,
                "msg_type": self.lapdm.msg_type,
                "message_name": self.lapdm.message_name,
                "fields": self.lapdm.fields,
                "payload_hex": self.lapdm.payload.hex(),
                "warning": self.lapdm.warning,
            }
        if self.tch is not None:
            out["tch"] = {
                "speech_bits": self.tch.speech_bits.tolist(),
                "class1": self.tch.class1.tolist(),
                "class2": self.tch.class2.tolist(),
                "parity": self.tch.parity.tolist(),
            }
        return out


@dataclass
class ReceiverResult:
    bursts: List[Burst]
    messages: List[DecodedMessage]
    stats: dict
    offset: float = 0.0
    fs: float = 0.0
    sps: int = C.DEFAULT_SPS
    bsic: Optional[int] = None
    frame_offset: Optional[int] = None

    @property
    def sch_messages(self) -> List[DecodedMessage]:
        return [m for m in self.messages if m.channel == "SCH"]

    @property
    def rach_messages(self) -> List[DecodedMessage]:
        return [m for m in self.messages if m.channel == "RACH"]

    @property
    def xcch_messages(self) -> List[DecodedMessage]:
        return [m for m in self.messages if m.channel == "xCCH"]

    @property
    def tch_messages(self) -> List[DecodedMessage]:
        return [m for m in self.messages if m.channel == "TCH/F"]

    def as_dict(self) -> dict:
        return {
            "offset_hz": self.offset,
            "sample_rate": self.fs,
            "sps": self.sps,
            "bsic": self.bsic,
            "frame_offset": self.frame_offset,
            "stats": self.stats,
            "messages": [m.as_dict() for m in self.messages],
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _burst_time(burst: Burst, sps: int) -> float:
    if burst.sample_start is not None:
        return float(burst.sample_start)
    return float(burst.start * sps)


def assign_frame_slot(bursts: Sequence[Burst], sps: int = C.DEFAULT_SPS) -> None:
    """Attach ``frame_index`` and ``slot`` to each burst.

    The burst's first tail bit is at the beginning of its timeslot, so the
    absolute slot number is simply the rounded sample position divided by
    the slot length.  This is independent of the capture's absolute frame
    timing; SCH decoding calibrates the frame number later.
    """
    slot_samples = C.GSM_SLOT_SYMBOLS * float(sps)
    for b in bursts:
        t = _burst_time(b, sps)
        slot_abs = int(round(t / slot_samples))
        b.slot = slot_abs % 8
        b.frame_index = slot_abs // 8


def _consecutive_runs(frames: Iterable[int]) -> List[List[int]]:
    """Group sorted frame numbers into runs of consecutive integers."""
    fs = sorted(set(int(f) for f in frames))
    runs: List[List[int]] = []
    for f in fs:
        if runs and f == runs[-1][-1] + 1:
            runs[-1].append(f)
        else:
            runs.append([f])
    return runs


def _frames_block(frames: Dict[int, Burst], start: int, n: int):
    keys = list(range(start, start + n))
    if not all(k in frames for k in keys):
        return None
    return [frames[k] for k in keys]


def _tch_quality(soft_bursts: Sequence[np.ndarray], block: TchFBlock) -> float:
    """Soft fit of a decoded TCH/F block against its re-encoded codeword."""
    iB = np.zeros(912, dtype=np.float64)
    for i, soft148 in enumerate(soft_bursts):
        eB = extract_normal_data(soft148)
        burst_iB, _h = tch_f_burst_unmap(eB, i >> 2)
        iB[i * 114:(i + 1) * 114] = burst_iB
    cB = tch_f_deinterleave(iB)
    ref = tch_f_deinterleave(encode_tch_f(block.speech_bits))
    return soft_quality(cB, ref)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def decode_bursts(bursts: Sequence[Burst], sps: int = C.DEFAULT_SPS,
                  bsic: Optional[int] = None,
                  decode_tch: bool = True,
                  decode_rach: bool = True,
                  parse_lapdm_frames: bool = True,
                  tch_quality_threshold: float = 0.50,
                  rach_quality_threshold: float = 0.50,
                  verbose: bool = False) -> ReceiverResult:
    """Group bursts and decode all supported logical channels."""
    bursts = list(bursts)
    assign_frame_slot(bursts, sps=sps)

    stats: dict = {
        "bursts": len(bursts),
        "burst_kinds": dict(Counter(b.kind for b in bursts)),
        "slots": dict(Counter(b.slot for b in bursts)),
        "sch_candidates": 0,
        "sch_decoded": 0,
        "rach_candidates": 0,
        "rach_decoded": 0,
        "xcch_blocks": 0,
        "xcch_crc_failures": 0,
        "tch_blocks": 0,
        "tch_crc_failures": 0,
    }

    messages: List[DecodedMessage] = []
    sch_infos: List[Tuple[Burst, SchInfo, float]] = []
    known_bsic = bsic

    # --- SCH ---------------------------------------------------------------
    for b in bursts:
        if b.kind != "sch":
            continue
        stats["sch_candidates"] += 1
        soft78 = extract_sch_data(b.soft)
        info, _metric = decode_sch(soft78)
        if info is None:
            continue
        ref = encode_sch(info.frame_number, info.bsic)
        q = soft_quality(soft78, ref)
        if q < 0.30:
            continue
        b.frame_number = info.frame_number
        sch_infos.append((b, info, q))
        stats["sch_decoded"] += 1
        messages.append(DecodedMessage(
            channel="SCH", slot=int(b.slot), frame_index=int(b.frame_index),
            frame_number=info.frame_number, tsc=b.tsc, crc_ok=True,
            quality=q, sch=info,
        ))

    frame_offset: Optional[int] = None
    bcch_slot: Optional[int] = None
    if sch_infos:
        if known_bsic is None:
            known_bsic = Counter(info.bsic for _b, info, _q in sch_infos).most_common(1)[0][0]
        offsets = [info.frame_number - int(b.frame_index)
                   for b, info, _q in sch_infos]
        frame_offset = int(round(float(np.median(offsets))))
        # FCCH/SCH always sit in timeslot 0 of the BCCH carrier, so the
        # slot index they land on identifies the BCCH timeslot in the
        # receiver's (arbitrary) slot numbering.
        bcch_slot = Counter(int(b.slot) for b, _i, _q in sch_infos).most_common(1)[0][0]
    if bcch_slot is None:
        fcch_slots = [int(b.slot) for b in bursts if b.kind == "fcch"]
        if fcch_slots:
            bcch_slot = Counter(fcch_slots).most_common(1)[0][0]

    for b in bursts:
        b.absolute_frame = (int(b.frame_index) + frame_offset
                            if frame_offset is not None else int(b.frame_index))

    def abs_fn(local_frame: int) -> int:
        if frame_offset is None:
            return int(local_frame) % (51 * 26 * 2048)
        return (int(local_frame) + frame_offset) % (51 * 26 * 2048)

    # --- RACH --------------------------------------------------------------
    if decode_rach:
        for b in bursts:
            if b.kind != "access":
                continue
            stats["rach_candidates"] += 1
            soft36 = extract_access_data(b.soft)
            guess = known_bsic is None
            info = _decode_rach_bits(soft36, bsic=known_bsic,
                                     exhaustive_bsic=guess)
            if info is None:
                continue
            ref = encode_rach(info.ra, info.bsic)
            q = soft_quality(soft36, ref)
            # With an unknown BSIC every parity pattern can be explained by
            # some BSIC, so require a convincing soft-bit fit in that case.
            if q < (rach_quality_threshold if guess else 0.20):
                continue
            stats["rach_decoded"] += 1
            flags = {"bsic_guess": guess}
            messages.append(DecodedMessage(
                channel="RACH", slot=int(b.slot), frame_index=int(b.frame_index),
                frame_number=b.absolute_frame, tsc=b.tsc, crc_ok=True,
                quality=q, rach=info, flags=flags,
            ))

    # --- normal bursts: xCCH and TCH/F -------------------------------------
    groups: Dict[Tuple[int, int], Dict[int, Burst]] = defaultdict(dict)
    for b in bursts:
        if b.kind != "normal":
            continue
        if b.tsc is None or not (0 <= b.tsc < C.N_TSC):
            continue
        groups[(int(b.slot), int(b.tsc))][int(b.frame_index)] = b

    xcch_cover: set = set()
    tch_candidates: List[DecodedMessage] = []

    for (slot, tsc), frames in sorted(groups.items()):
        idxs = sorted(frames)
        if not idxs:
            continue
        slot_is_bcch = (bcch_slot is not None and slot == bcch_slot)
        # xCCH: real blocks cover four consecutive frames, but a burst is
        # frequently missed.  Decode every plausible window and treat a
        # missing burst as an erasure (neutral soft bits): the rate-1/2
        # code plus CRC-40 usually recovers a block from three bursts.
        lo = max(0, idxs[0] - 3)
        hi = idxs[-1]
        for start in range(lo, hi + 1):
            if slot_is_bcch:
                # On TS0 the 51-multiframe fixes the block grid; only try
                # windows that lie inside one BCCH or CCCH block.
                t3 = abs_fn(start) % 51
                kind = C.CCCH_BLOCK_TABLE[t3]
                if not (kind == C.BLOCK_BCCH or kind >= 0):
                    continue
                if C.CCCH_BLOCK_TABLE[abs_fn(start + 3) % 51] != kind:
                    continue
            span = range(start, start + 4)
            present = [frames.get(k) for k in span]
            n_present = sum(b is not None for b in present)
            if n_present < 3:
                continue
            stats["xcch_windows"] = stats.get("xcch_windows", 0) + 1
            iB_parts = []
            flags = []
            for b in present:
                if b is None:
                    iB_parts.append(np.zeros(114, dtype=np.float32))
                    flags.append((-1, -1))
                else:
                    iB114, hl, hn = extract_xcch_burst(b.soft)
                    iB_parts.append(iB114)
                    flags.append((int(hl), int(hn)))
            iB456 = np.concatenate(iB_parts)
            info, _metric, ok = xcch_decode(iB456)
            if not ok:
                stats["xcch_crc_failures"] += 1
                continue
            ref = xcch_encode(info)[1]
            q = soft_quality(iB456, ref)
            stats["xcch_blocks"] += 1
            if n_present < 4:
                stats["xcch_erasure_blocks"] = stats.get("xcch_erasure_blocks", 0) + 1
            fn = abs_fn(start)
            block_kind = C.block_kind(fn) if slot_is_bcch else "TRAFFIC"
            if slot_is_bcch:
                hint = "BCCH" if block_kind == "BCCH" else "CCCH"
            else:
                hint = "SDCCH"
            lap = (parse_lapdm(info, channel_hint=hint)
                   if parse_lapdm_frames else None)
            for k in span:
                xcch_cover.add((slot, k))
            messages.append(DecodedMessage(
                channel="xCCH", slot=slot, frame_index=start,
                frame_number=fn, tsc=tsc, crc_ok=True,
                quality=q, info_bits=info, lapdm=lap,
                flags={"stealing": flags,
                       "frame_span": [fn, abs_fn(start + 3)],
                       "t3": fn % 51,
                       "block_kind": block_kind,
                       "bursts_present": n_present,
                       "timeslot": ((slot - bcch_slot) % 8
                                    if bcch_slot is not None else None),
                       "logical_hint": ("BCCH" if block_kind == "BCCH"
                                        else "CCCH" if block_kind == "CCCH"
                                        else "SDCCH/SACCH")},
            ))

        for run in _consecutive_runs(frames):
            # TCH/F: eight consecutive frames.  A block occupies half of
            # each burst, and consecutive blocks start four frames apart.
            if not decode_tch:
                continue
            for start in run:
                if any((slot, k) in xcch_cover
                       for k in range(start, start + 8)):
                    continue
                block = _frames_block(frames, start, 8)
                if block is None:
                    continue
                block = [b for b in block if b.kind == "normal"]
                if len(block) != 8:
                    continue
                softs = [b.soft for b in block]
                tch = decode_tch_f_bursts(softs)
                if tch is None:
                    continue
                if not tch.crc_ok:
                    stats["tch_crc_failures"] += 1
                    continue
                q = _tch_quality(softs, tch)
                if q < tch_quality_threshold:
                    stats["tch_crc_failures"] += 1
                    continue
                tch_candidates.append(DecodedMessage(
                    channel="TCH/F", slot=slot, frame_index=start,
                    frame_number=abs_fn(start), tsc=tsc, crc_ok=True,
                    quality=q, tch=tch,
                    flags={"frame_span": [abs_fn(start), abs_fn(start + 7)]},
                ))

    # Keep at most one TCH/F candidate per four-frame boundary.  Spurious
    # decodes one or two frames away from the true boundary are common
    # because the TCH/F CRC is only three bits long.
    tch_candidates.sort(key=lambda m: m.quality, reverse=True)
    selected_tch: List[DecodedMessage] = []
    for m in tch_candidates:
        if any(m.slot == s.slot and m.tsc == s.tsc and
               abs(m.frame_index - s.frame_index) < 4 for s in selected_tch):
            continue
        selected_tch.append(m)
    selected_tch.sort(key=lambda m: (m.frame_index, m.slot))
    stats["tch_blocks"] = len(selected_tch)
    messages.extend(selected_tch)

    # Sort all messages into a natural TDMA order.
    order = {"SCH": 0, "RACH": 1, "xCCH": 2, "TCH/F": 3}
    messages.sort(key=lambda m: (m.frame_index, m.slot, order.get(m.channel, 9)))

    return ReceiverResult(
        bursts=bursts, messages=messages, stats=stats,
        bsic=known_bsic, frame_offset=frame_offset,
    )


def decode_iq(iq, fs: float, offset: Optional[float] = None,
              sps: int = C.DEFAULT_SPS, cutoff: float = 150e3,
              tsc_filter: Optional[Sequence[int]] = None,
              threshold: float = 0.55,
              bsic: Optional[int] = None,
              decode_tch: bool = True,
              verbose: bool = False) -> ReceiverResult:
    """Convenience wrapper: demodulate IQ and decode all recognised channels."""
    from .demod import demodulate

    demod = demodulate(iq, fs=fs, offset=offset, sps=sps, cutoff=cutoff,
                       tsc_filter=tsc_filter, threshold=threshold,
                       verbose=verbose)
    result = decode_bursts(demod.bursts, sps=demod.sps, bsic=bsic,
                           decode_tch=decode_tch, verbose=verbose)
    result.offset = demod.offset
    result.fs = fs
    result.sps = demod.sps
    return result

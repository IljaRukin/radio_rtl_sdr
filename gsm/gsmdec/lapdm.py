"""Minimal LAPDm (TS 44.006) and GSM RR (TS 44.018) message parsing.

The input is the 184 information bits of a decoded xCCH block, i.e. 23
octets after :func:`gsmdec.coding.bits_to_bytes` (LSB first).

Three on-air LAPDm layouts occur on the channels this decoder sees:

``Bbis`` (BCCH, PCH, AGCH, NCH)
    Octet 1 is the L2 pseudo-length ``(len << 2) | EL`` (bits 2..1 are the
    EL/MORE flags).  The L3 message follows in octets 2..1+len, the rest of
    the block is fill.  There is no address/control field.

``B`` (SDCCH, FACCH)
    Octet 1 address, octet 2 control, octet 3 length indicator
    ``(len << 2) | EL``, then the L3 message.

``SACCH``
    Like ``B`` but preceded by a two-octet L1 header (MS power level and
    timing advance) that the BTS does not strip before LAPDm.  An idle
    SACCH is a valid L1 header followed only by fill octets.

Only a handful of RR fields are decoded here; the raw octets are always
preserved so other tools can take over.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .coding import bits_to_bytes


# Message types from 3GPP TS 44.018 table 10.4.2 (RR protocol).
RR_MESSAGE_TYPES = {
    0x00: "SYSTEM INFORMATION TYPE 13",
    0x02: "SYSTEM INFORMATION TYPE 2bis",
    0x03: "SYSTEM INFORMATION TYPE 2ter",
    0x04: "SYSTEM INFORMATION TYPE 9",
    0x05: "SYSTEM INFORMATION TYPE 5bis",
    0x06: "SYSTEM INFORMATION TYPE 5ter",
    0x07: "SYSTEM INFORMATION TYPE 2quater",
    0x08: "CELL CHANGE ORDER",
    0x0a: "PARTIAL RELEASE",
    0x0d: "CHANNEL RELEASE",
    0x0f: "PARTIAL RELEASE COMPLETE",
    0x18: "SYSTEM INFORMATION TYPE 8",
    0x19: "SYSTEM INFORMATION TYPE 1",
    0x1a: "SYSTEM INFORMATION TYPE 2",
    0x1b: "SYSTEM INFORMATION TYPE 3",
    0x1c: "SYSTEM INFORMATION TYPE 4",
    0x1d: "SYSTEM INFORMATION TYPE 5",
    0x1e: "SYSTEM INFORMATION TYPE 6",
    0x1f: "SYSTEM INFORMATION TYPE 7",
    0x20: "NOTIFICATION NCH",
    0x21: "PAGING REQUEST TYPE 1",
    0x22: "PAGING REQUEST TYPE 2",
    0x23: "PDCH ASSIGNMENT COMMAND",
    0x24: "PAGING REQUEST TYPE 3",
    0x25: "NOTIFICATION FACCH",
    0x26: "NOTIFICATION RESPONSE",
    0x27: "PAGING RESPONSE",
    0x28: "HANDOVER FAILURE",
    0x29: "ASSIGNMENT COMPLETE",
    0x2b: "HANDOVER COMMAND",
    0x2c: "HANDOVER COMPLETE",
    0x2d: "HANDOVER INFO",
    0x2e: "ASSIGNMENT COMMAND",
    0x2f: "ASSIGNMENT FAILURE",
    0x30: "CONFIGURATION CHANGE COMMAND",
    0x31: "CONFIGURATION CHANGE ACK",
    0x32: "CIPHERING MODE COMPLETE",
    0x33: "CONFIGURATION CHANGE REJECT",
    0x35: "CIPHERING MODE COMMAND",
    0x39: "IMMEDIATE ASSIGNMENT EXTENDED",
    0x3a: "IMMEDIATE ASSIGNMENT REJECT",
    0x3b: "ADDITIONAL ASSIGNMENT",
    0x3c: "INITIAL REQUEST",
    0x3d: "SYSTEM INFORMATION TYPE 16",
    0x3e: "SYSTEM INFORMATION TYPE 17",
    0x3f: "IMMEDIATE ASSIGNMENT",
    0x40: "SYSTEM INFORMATION TYPE 18",
    0x41: "SYSTEM INFORMATION TYPE 19",
    0x42: "SYSTEM INFORMATION TYPE 20",
    0x44: "SYSTEM INFORMATION TYPE 13 (alt)",
    0x45: "SYSTEM INFORMATION TYPE 2n",
    0x46: "SYSTEM INFORMATION TYPE 21",
    0x47: "SYSTEM INFORMATION TYPE 22",
    0x48: "DTM ASSIGNMENT FAILURE",
    0x49: "DTM REJECT",
    0x4a: "DTM REQUEST",
    0x4b: "PACKET ASSIGNMENT",
    0x4c: "DTM ASSIGNMENT COMMAND",
    0x4e: "PACKET NOTIFICATION",
    0x4f: "SYSTEM INFORMATION TYPE 23",
}

PD_NAMES = {
    0x05: "MM",
    0x06: "RR",
    0x08: "GPRS SM",
    0x09: "GPRS MM",
}

#: LAPDm fill octet (``0010 1011`` transmitted LSB first).
L2_FILL = 0x2B
#: Length-indicator end bit (LAPDm ``EL``).
EL = 0x01
#: Length-indicator "more data" bit (LAPDm ``MORE``).
MORE = 0x02
#: Two-octet SACCH L1 header (MS power level + timing advance).
L1_HEADER_LEN = 2

IDENTITY_TYPES = {
    0x0: "no identity",
    0x1: "IMSI",
    0x2: "IMEI",
    0x3: "IMEISV",
    0x4: "TMSI",
    0x5: "TMGI",
}

#: U-frame function codes (TS 44.006 table 3).
U_FUNCTION_NAMES = {
    0x00: "UI",
    0x03: "DM",
    0x07: "SABM",
    0x10: "FRMR",
    0x20: "DISC",
    0x2C: "UA",
}


@dataclass
class LapdmFrame:
    raw: bytes
    format: str = "unknown"            #: "Bbis", "B", "SACCH", "unknown"
    address: Optional[int] = None
    sapi: Optional[int] = None
    cr: Optional[int] = None
    lpd: Optional[int] = None
    control: Optional[int] = None
    control_type: str = "unknown"      #: "I", "S", "U"
    u_function: Optional[str] = None
    length: Optional[int] = None       #: declared L2/L3 length
    more: bool = False
    payload: bytes = b""               #: L3 message octets
    pd: Optional[int] = None
    msg_type: Optional[int] = None
    message_name: str = ""
    l1_power: Optional[int] = None     #: SACCH L1 header: MS power level
    l1_timing_advance: Optional[int] = None
    idle: bool = False                 #: valid frame with no L3 payload
    fields: Dict[str, object] = field(default_factory=dict)
    warning: str = ""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _parse_bcd_mcc_mnc(b0: int, b1: int, b2: int):
    """Decode the 3-octet MCC/MNC field of a Location Area Identity."""
    def digit(x):
        return x if 0 <= x <= 9 else None

    mcc_digits = [digit(b0 & 0x0F), digit((b0 >> 4) & 0x0F),
                  digit(b1 & 0x0F)]
    mnc_digits = [digit((b1 >> 4) & 0x0F), digit(b2 & 0x0F),
                  digit((b2 >> 4) & 0x0F)]
    mcc = "".join(str(d) for d in mcc_digits if d is not None)
    mnc2 = "".join(str(d) for d in mnc_digits[:2] if d is not None)
    mnc3 = "".join(str(d) for d in mnc_digits if d is not None)
    return mcc, mnc2, mnc3


def _decode_mobile_identity(ident: bytes) -> dict:
    """Decode an RR Mobile Identity value (type octet + identity octets)."""
    out: dict = {"raw_hex": ident.hex()}
    if not ident:
        return out
    itype = ident[0] & 0x07
    out["type"] = IDENTITY_TYPES.get(itype, f"type {itype}")
    out["type_code"] = itype
    if itype == 0x4 and len(ident) >= 5:
        tmsi = ident[1:5]
        out["tmsi_hex"] = tmsi.hex()
        out["tmsi"] = int.from_bytes(tmsi, "little")
    elif itype == 0x1 and len(ident) >= 2:
        # IMSI: BCD digits, low nibble first, filler 0xf.
        digits = []
        for b in ident[1:]:
            for nib in (b & 0x0F, (b >> 4) & 0x0F):
                if nib == 0x0F:
                    break
                digits.append(str(nib))
        out["imsi"] = "".join(digits)
    return out


def _parse_lai(payload: bytes, off: int) -> dict:
    """Parse a Location Area Identity at ``payload[off:off+5]``."""
    if len(payload) < off + 5:
        return {}
    mcc, mnc2, mnc3 = _parse_bcd_mcc_mnc(
        payload[off], payload[off + 1], payload[off + 2])
    lac = (payload[off + 3] << 8) | payload[off + 4]
    return {
        "mcc": mcc,
        "mnc": mnc3 if mnc3 and mnc3 != mnc2 else mnc2,
        "mnc2": mnc2,
        "mnc3": mnc3,
        "lac": lac,
    }


def _decode_tmsi4(tmsi: bytes) -> dict:
    """Decode a bare 4-octet TMSI (as used by PAGING REQUEST TYPE 2)."""
    return {
        "type": "TMSI",
        "type_code": 4,
        "tmsi_hex": bytes(tmsi).hex(),
        "tmsi": int.from_bytes(bytes(tmsi), "little"),
        "raw_hex": bytes(tmsi).hex(),
    }


def _parse_paging(payload: bytes, msg_type: int) -> dict:
    """Extract the mobile-identity list of a PAGING REQUEST message."""
    out: dict = {}
    identities: List[dict] = []
    if msg_type == 0x22:
        # Two bare 4-octet TMSIs (no length/type octets).
        for off in (3, 7):
            if off + 4 <= len(payload):
                identities.append(_decode_tmsi4(payload[off:off + 4]))
    else:
        off = 3  # PD/skip, message type, page-mode/channels-needed
        while off < len(payload):
            length = payload[off]
            if length == 0 or off + 1 + length > len(payload):
                break
            identities.append(_decode_mobile_identity(
                payload[off + 1:off + 1 + length]))
            off += 1 + length
            if len(identities) >= 4:
                break
    if identities:
        out["identities"] = identities
    return out


def _parse_rr(payload: bytes) -> Dict[str, object]:
    """Parse the beginning of a GSM RR message.

    ``payload`` starts at the protocol-discriminator octet.
    """
    out: Dict[str, object] = {}
    if len(payload) < 2:
        return out
    pd = payload[0] & 0x0F
    skip = (payload[0] >> 4) & 0x0F
    msg_type = payload[1]
    out["pd"] = pd
    out["skip"] = skip
    out["msg_type"] = msg_type
    out["message_name"] = RR_MESSAGE_TYPES.get(
        msg_type, f"RR message 0x{msg_type:02x}")

    if msg_type == 0x1B and len(payload) >= 9:
        # SYSTEM INFORMATION TYPE 3: Cell Identity then LAI.
        out["cell_id"] = (payload[2] << 8) | payload[3]
        out.update(_parse_lai(payload, 4))
        if len(payload) >= 10:
            out["control_channel_description"] = payload[9]
    elif msg_type == 0x1C and len(payload) >= 7:
        # SYSTEM INFORMATION TYPE 4: LAI only (no Cell Identity).
        out.update(_parse_lai(payload, 2))
    elif msg_type in (0x21, 0x22, 0x23, 0x24):
        out.update(_parse_paging(payload, msg_type))

    return out


# ---------------------------------------------------------------------------
# Frame-format detection
# ---------------------------------------------------------------------------
def _pd_known(payload: bytes) -> bool:
    return len(payload) >= 2 and (payload[0] & 0x0F) in (0x05, 0x06)


def _looks_like_l3(payload: bytes, strict: bool = False) -> bool:
    """Heuristic check that ``payload`` begins with a GSM L3 message."""
    if not _pd_known(payload):
        return False
    pd = payload[0] & 0x0F
    if pd == 0x06:
        if payload[1] in RR_MESSAGE_TYPES:
            return True
        # Skip indicator should be 0 in network->MS messages.
        return not strict and (payload[0] >> 4) == 0 and payload[1] <= 0x5F
    return not strict


def _control_info(ctrl: int) -> Tuple[str, dict]:
    """Classify a LAPDm control octet like libosmocore does."""
    if (ctrl & 0x01) == 0:
        return "I", {"ns": (ctrl >> 1) & 0x07, "nr": (ctrl >> 5) & 0x07,
                     "pf": (ctrl >> 4) & 0x01}
    if (ctrl & 0x03) == 0x01:
        return "S", {"nr": (ctrl >> 5) & 0x07, "s": (ctrl >> 2) & 0x03,
                     "pf": (ctrl >> 4) & 0x01}
    u = ((ctrl & 0x0C) >> 2) | ((ctrl & 0xE0) >> 3)
    return "U", {"u": u, "pf": (ctrl >> 4) & 0x01,
                 "name": U_FUNCTION_NAMES.get(u, f"U(0x{u:02x})")}


def _make_candidate(fmt: str, raw: bytes, off: int, length: int,
                    more: bool, l3_off: int) -> dict:
    return {
        "format": fmt,
        "length": length,
        "more": more,
        "l3_offset": l3_off,
        "payload": raw[l3_off:l3_off + length],
    }


def _try_bbis(raw: bytes) -> Optional[dict]:
    """Try the BCCH/CCCH format-Bbis layout."""
    if len(raw) < 2:
        return None
    if all(b == L2_FILL for b in raw):
        # An all-fill block carries no L3 data; on BCCH/CCCH it is an idle
        # block rather than a SACCH header (whose L1 bytes would be fill).
        return {
            "format": "Bbis",
            "length": 0,
            "more": False,
            "l3_offset": 0,
            "payload": b"",
            "idle": True,
        }
    first = raw[0]
    if not (first & EL):
        return None
    length = first >> 2
    more = bool(first & MORE)
    if length < 1:
        # A zero-length Bbis frame is an idle block; everything after the
        # length octet must be fill.
        if all(b == L2_FILL for b in raw[1:]):
            return {
                "format": "Bbis",
                "length": 0,
                "more": more,
                "l3_offset": 1,
                "payload": b"",
                "idle": True,
            }
        return None
    l3 = raw[1:1 + length]
    if not _looks_like_l3(l3):
        return None
    cand = _make_candidate("Bbis", raw, 0, length, more, 1)
    if len(l3) < length:
        cand["truncated"] = True
    return cand


def _try_format_b(raw: bytes, off: int = 0,
                  fmt: str = "B") -> Optional[dict]:
    """Try the address/control/length layout used by SDCCH/FACCH/SACCH."""
    if len(raw) < off + 3:
        return None
    addr = raw[off]
    if not (addr & EL):          # EA bit must be 1 for a one-octet address
        return None
    ctrl = raw[off + 1]
    ctype, cinfo = _control_info(ctrl)
    li = raw[off + 2]
    if not (li & EL):
        return None
    length = li >> 2
    more = bool(li & MORE)
    l3 = raw[off + 3:off + 3 + length]
    if l3:
        if not _looks_like_l3(l3):
            return None
    elif ctype != "U":
        # An empty payload is only plausible for a supervisory/control frame.
        return None
    cand = _make_candidate(fmt, raw, off, length, more, off + 3)
    cand.update({
        "address": addr,
        "sapi": (addr >> 2) & 0x07,
        "cr": (addr >> 1) & 0x01,
        "lpd": (addr >> 5) & 0x03,
        "control": ctrl,
        "control_type": ctype,
        "control_info": cinfo,
    })
    return cand


def _try_sacch(raw: bytes) -> Optional[dict]:
    """Try the SACCH layout: two L1 header octets, then LAPDm format B."""
    if len(raw) < L1_HEADER_LEN + 3:
        return None
    power = raw[0] & 0x1F
    ta = raw[1] & 0x3F
    inner = _try_format_b(raw, L1_HEADER_LEN, "SACCH")
    if inner is not None:
        inner["l1_power"] = power
        inner["l1_timing_advance"] = ta
        inner["l3_offset"] = inner["l3_offset"]
        return inner
    # An idle SACCH is a valid header followed only by fill octets.
    body = raw[L1_HEADER_LEN:]
    if body and all(b == L2_FILL for b in body):
        return {
            "format": "SACCH",
            "length": 0,
            "more": False,
            "l3_offset": L1_HEADER_LEN,
            "payload": b"",
            "l1_power": power,
            "l1_timing_advance": ta,
            "idle": True,
        }
    return None


def _trim_fill(payload: bytes) -> bytes:
    """Strip trailing LAPDm fill octets from an unscanned payload."""
    end = len(payload)
    while end > 0 and payload[end - 1] == L2_FILL:
        end -= 1
    return payload[:end]


def _scan_for_l3(raw: bytes, allow_si: bool = True) -> Optional[dict]:
    """Last-resort scan for an RR message start inside a damaged frame.

    Only accept a *known* RR message type with a zero skip indicator; this
    keeps fill octets and unrelated payloads from being reported as bogus
    system-information messages.  ``allow_si=False`` also rejects system
    information messages, which never belong on CCCH.
    """
    for i in range(len(raw) - 1):
        skip = (raw[i] >> 4) & 0x0F
        mt = raw[i + 1]
        if not allow_si and RR_MESSAGE_TYPES.get(mt, "").startswith(
                "SYSTEM INFORMATION"):
            continue
        if (raw[i] & 0x0F) == 0x06 and skip == 0 and mt in RR_MESSAGE_TYPES:
            payload = _trim_fill(raw[i:])
            return {
                "format": "Bbis",
                "length": len(payload),
                "more": False,
                "l3_offset": i,
                "payload": payload,
                "scanned": True,
            }
    return None


def _normalise_hint(channel_hint: Optional[str]) -> str:
    if not channel_hint:
        return ""
    hint = channel_hint.strip().upper()
    if hint in ("BCCH", "CCCH", "PCH", "AGCH", "NCH", "BBIS", "BCCH/CCCH"):
        return "bbis"
    if hint in ("SACCH", "ACCH"):
        return "sacch"
    if hint in ("SDCCH", "FACCH", "DCCH"):
        return "b"
    return ""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def parse_lapdm(info_bits, channel_hint: Optional[str] = None) -> LapdmFrame:
    """Parse 184 decoded xCCH information bits into a LAPDm/RR frame.

    ``channel_hint`` may be ``"BCCH"``/``"CCCH"`` (format Bbis),
    ``"SACCH"`` (two-octet L1 header + format B) or ``"SDCCH"``/``"FACCH"``
    (format B).  Without a hint the format is detected heuristically.
    """
    raw = bits_to_bytes(np.asarray(info_bits, dtype=np.int8)[:184],
                        msb_first=False)
    frame = LapdmFrame(raw=raw)
    raw_hint = (channel_hint or "").strip().upper()
    allow_si = raw_hint not in ("CCCH", "PCH", "AGCH", "NCH")
    hint = _normalise_hint(channel_hint)

    candidates: List[dict] = []
    if hint in ("", "bbis"):
        bbis = _try_bbis(raw)
        if bbis is not None:
            candidates.append(bbis)
    if hint in ("", "b"):
        fmtb = _try_format_b(raw, 0, "B")
        if fmtb is not None:
            candidates.append(fmtb)
    if hint in ("", "sacch"):
        sacch = _try_sacch(raw)
        if sacch is not None:
            candidates.append(sacch)
    # Allow the other layouts as a fallback even when a hint is present.
    if hint:
        if hint != "bbis":
            bbis = _try_bbis(raw)
            if bbis is not None:
                candidates.append(bbis)
        if hint != "b":
            fmtb = _try_format_b(raw, 0, "B")
            if fmtb is not None:
                candidates.append(fmtb)
        if hint != "sacch":
            sacch = _try_sacch(raw)
            if sacch is not None:
                candidates.append(sacch)

    chosen: Optional[dict] = None
    if candidates:
        if hint == "bbis":
            order = {"Bbis": 0, "B": 1, "SACCH": 2}
        elif hint == "sacch":
            order = {"SACCH": 0, "B": 1, "Bbis": 2}
        elif hint == "b":
            order = {"B": 0, "SACCH": 1, "Bbis": 2}
        else:
            order = {"Bbis": 0, "B": 1, "SACCH": 2}
        chosen = min(candidates, key=lambda c: order.get(c["format"], 9))
    else:
        chosen = _scan_for_l3(raw, allow_si=allow_si)

    if chosen is None:
        # Nothing parsed: still expose the raw octets.
        frame.format = "unknown"
        if raw and all(b == L2_FILL for b in raw):
            frame.idle = True
            frame.warning = "all fill"
        else:
            frame.warning = "no LAPDm/RR payload found"
        return frame

    frame.format = str(chosen["format"])
    frame.length = int(chosen["length"])
    frame.more = bool(chosen.get("more", False))
    frame.payload = bytes(chosen["payload"])
    frame.address = chosen.get("address")
    frame.sapi = chosen.get("sapi")
    if frame.sapi is None and frame.format == "Bbis":
        frame.sapi = 0
    frame.cr = chosen.get("cr")
    frame.lpd = chosen.get("lpd")
    frame.control = chosen.get("control")
    frame.control_type = chosen.get("control_type", "unknown")
    if frame.control is not None:
        ctype, cinfo = _control_info(frame.control)
        frame.control_type = ctype
        if ctype == "U":
            frame.u_function = cinfo.get("name")
    frame.l1_power = chosen.get("l1_power")
    frame.l1_timing_advance = chosen.get("l1_timing_advance")
    frame.idle = bool(chosen.get("idle", False))
    if chosen.get("truncated"):
        frame.warning = "declared length exceeds block"
    elif chosen.get("scanned"):
        frame.warning = "length/header inconsistent; RR message located by scan"
    elif frame.length == 0:
        frame.idle = True

    fields = _parse_rr(frame.payload) if frame.payload else {}
    frame.fields = fields
    frame.pd = fields.get("pd")
    frame.msg_type = fields.get("msg_type")
    frame.message_name = str(fields.get("message_name", ""))
    return frame


def describe_lapdm(frame: LapdmFrame) -> str:
    """Return a one-line human-readable description."""
    if not frame.payload:
        if frame.idle:
            if frame.format == "SACCH":
                return (f"SACCH idle (power={frame.l1_power} "
                        f"TA={frame.l1_timing_advance})")
            return f"{frame.format} idle"
        return f"LAPDm[{frame.format}] raw={frame.raw.hex()} (no L3 payload)"

    parts: List[str] = [frame.format]
    if frame.format == "SACCH":
        parts.append(f"power={frame.l1_power} TA={frame.l1_timing_advance}")
    if frame.sapi is not None:
        parts.append(f"SAPI={frame.sapi}")
    if frame.control_type != "unknown":
        if frame.control_type == "U" and frame.u_function:
            parts.append(f"U/{frame.u_function}")
        else:
            parts.append(frame.control_type)
    name = (frame.message_name
            or f"PD=0x{(frame.pd or 0):02x} MT=0x{(frame.msg_type or 0):02x}")
    parts.append(name)
    if "mcc" in frame.fields:
        parts.append(f"MCC={frame.fields['mcc']} MNC={frame.fields['mnc']} "
                     f"LAC={int(frame.fields['lac']):#06x}")
    if "cell_id" in frame.fields:
        parts.append(f"CID={int(frame.fields['cell_id']):#06x}")
    for ident in frame.fields.get("identities", []):  # type: ignore[union-attr]
        if "tmsi_hex" in ident:
            parts.append(f"TMSI={ident['tmsi_hex']}")
        elif "imsi" in ident:
            parts.append(f"IMSI={ident['imsi']}")
        elif ident.get("type"):
            parts.append(str(ident["type"]))
    if frame.warning:
        parts.append(f"[{frame.warning}]")
    parts.append(frame.payload.hex())
    return " | ".join(parts)

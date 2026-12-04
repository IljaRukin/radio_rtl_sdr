"""LAPDm framing (Bbis / B / SACCH) and RR message parsing."""

import numpy as np
import pytest

from gsm.gsmdec import lapdm
from gsm.gsmdec.coding import bytes_to_bits


def _block(hex_octets: str) -> np.ndarray:
    """Build 184 information bits from LSB-first hex octets, padded with fill."""
    data = bytes.fromhex(hex_octets.replace(" ", ""))
    raw = (data + bytes([lapdm.L2_FILL]) * 23)[:23]
    return bytes_to_bits(raw, msb_first=False)


def _parse(hex_octets: str, hint=None):
    return lapdm.parse_lapdm(_block(hex_octets), channel_hint=hint)


# ---------------------------------------------------------------------------
# Format Bbis (BCCH / CCCH)
# ---------------------------------------------------------------------------
def test_bbis_paging_type1_tmsi():
    frame = _parse("25 06 21 00 05 f4 d3 e8 e6 4f", "BCCH")
    assert frame.format == "Bbis"
    assert frame.length == 9
    assert frame.message_name == "PAGING REQUEST TYPE 1"
    assert frame.pd == 0x06
    idents = frame.fields["identities"]
    assert len(idents) == 1
    assert idents[0]["tmsi_hex"] == "d3e8e64f"


def test_bbis_paging_type1_no_identity():
    frame = _parse("15 06 21 00 01 f0", "BCCH")
    assert frame.message_name == "PAGING REQUEST TYPE 1"
    idents = frame.fields["identities"]
    assert len(idents) == 1
    assert idents[0]["type"] == "no identity"


def test_bbis_paging_type2_two_tmsis():
    frame = _parse("2d 06 22 00 cf ef a2 4f c2 cd e7 0f", "CCCH")
    assert frame.message_name == "PAGING REQUEST TYPE 2"
    tmsis = [i["tmsi_hex"] for i in frame.fields["identities"]]
    assert tmsis == ["cfefa24f", "c2cde70f"]


def test_bbis_si3_fields():
    frame = _parse("2d 06 1b 71 86 62 f2 20 01 b3 c8 01", "BCCH")
    assert frame.message_name == "SYSTEM INFORMATION TYPE 3"
    assert frame.fields["cell_id"] == 0x7186
    assert frame.fields["mcc"] == "262"
    assert frame.fields["mnc"] == "02"
    assert frame.fields["lac"] == 435


def test_bbis_si4_fields():
    frame = _parse("2d 06 1c 62 f2 20 01 b3 65 44 b8", "BCCH")
    assert frame.message_name == "SYSTEM INFORMATION TYPE 4"
    assert frame.fields["mcc"] == "262"
    assert frame.fields["mnc"] == "02"
    assert frame.fields["lac"] == 435


def test_bbis_idle_block():
    frame = _parse("01", "BCCH")
    assert frame.format == "Bbis"
    assert frame.idle
    assert frame.length == 0
    assert frame.payload == b""


def test_zero_length_but_not_fill_is_not_idle():
    frame = _parse("01 06 21 00", "BCCH")
    assert not frame.idle


# ---------------------------------------------------------------------------
# Format B / SACCH
# ---------------------------------------------------------------------------
def test_format_b_si3():
    frame = _parse("01 03 31 06 1b 12 34 21 43 65 12 34 56 00 00", "SDCCH")
    assert frame.format == "B"
    assert frame.control_type == "U"
    assert frame.u_function == "UI"
    assert frame.length == 12
    assert frame.fields["cell_id"] == 0x1234
    assert frame.fields["mcc"] == "123"
    assert frame.fields["lac"] == 0x1234


def test_sacch_with_l1_header():
    frame = _parse("18 0a 01 03 31 06 1b 12 34 21 43 65 12 34 56 00 00",
                   "SACCH")
    assert frame.format == "SACCH"
    assert frame.l1_power == 24
    assert frame.l1_timing_advance == 10
    assert frame.message_name == "SYSTEM INFORMATION TYPE 3"


def test_sacch_idle():
    frame = _parse("40 94", "SACCH")
    assert frame.format == "SACCH"
    assert frame.idle
    assert frame.l1_power == 0
    assert frame.l1_timing_advance == 20
    assert frame.payload == b""


def test_sacch_too_short():
    bits = bytes_to_bits(bytes([0x40]), msb_first=False)
    frame = lapdm.parse_lapdm(bits, channel_hint="SACCH")
    assert frame.format == "unknown"


# ---------------------------------------------------------------------------
# Scan fallback and rejection
# ---------------------------------------------------------------------------
def test_scan_fallback_finds_si13():
    frame = _parse("01 06 00 b0 00 58 40 e5 52 12 a5 38 31 42 db", "BCCH")
    assert frame.message_name == "SYSTEM INFORMATION TYPE 13"
    assert "scan" in frame.warning
    assert frame.payload.startswith(bytes([0x06, 0x00]))
    assert not frame.payload.endswith(bytes([lapdm.L2_FILL]))


def test_scan_on_ccch_rejects_system_information():
    frame = _parse("05 06 07 64 80 04 c6 61 87 08 14", "CCCH")
    assert frame.format == "unknown"
    assert frame.message_name == ""


def test_all_fill_block_is_idle():
    frame = lapdm.parse_lapdm(_block(""))
    assert frame.format == "Bbis"
    assert frame.idle
    assert frame.payload == b""


def test_short_payload_has_no_message():
    frame = _parse("01 06", "BCCH")
    assert not frame.message_name


# ---------------------------------------------------------------------------
# Presentation
# ---------------------------------------------------------------------------
def test_describe_si3():
    text = lapdm.describe_lapdm(
        _parse("2d 06 1b 71 86 62 f2 20 01 b3 c8 01", "BCCH"))
    assert "SYSTEM INFORMATION TYPE 3" in text
    assert "MCC=262" in text
    assert "CID=0x7186" in text


def test_describe_idle_sacch():
    text = lapdm.describe_lapdm(_parse("40 94", "SACCH"))
    assert "SACCH idle" in text


def test_describe_paging_tmsi():
    text = lapdm.describe_lapdm(
        _parse("25 06 21 00 05 f4 d3 e8 e6 4f", "BCCH"))
    assert "PAGING REQUEST TYPE 1" in text
    assert "TMSI=d3e8e64f" in text

"""Receiver: TDMA slot assignment, block schedule and burst grouping."""

import numpy as np
import pytest

from gsm.gsmdec import constants as C
from gsm.gsmdec.bursts import Burst, normal_burst, sch_burst
from gsm.gsmdec.coding import xcch_encode
from gsm.gsmdec.receiver import assign_frame_slot, decode_bursts
from gsm.gsmdec.sch import encode_sch


SPS = 4
SLOT_SAMPLES = C.GSM_SLOT_SYMBOLS * SPS


def _burst_at(bits, frame, slot, kind="normal", tsc=3):
    b = Burst(start=0, bits=bits, soft=1.0 - 2.0 * bits.astype(np.float64))
    b.kind = kind
    b.tsc = tsc
    b.sample_start = (int(frame) * 8 + int(slot)) * SLOT_SAMPLES
    return b


def _xcch_bursts(info, tsc=3, slot=2, start_frame=5):
    _coded, inter = xcch_encode(info)
    return [
        _burst_at(normal_burst(inter[i * 114:(i + 1) * 114], tsc),
                  start_frame + i, slot, tsc=tsc)
        for i in range(4)
    ]


# ---------------------------------------------------------------------------
# Block schedule
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fn,expected", [
    (0, "FCCH"), (1, "SCH"), (10, "FCCH"), (11, "SCH"),
    (2, "BCCH"), (5, "BCCH"), (6, "CCCH"), (9, "CCCH"),
    (16, "CCCH"), (22, "CCCH"), (41, "SCH"), (49, "CCCH"),
    (50, "IDLE"), (51, "FCCH"), (56, "BCCH"),
])
def test_block_kind(fn, expected):
    assert C.block_kind(fn) == expected


def test_block_table_length():
    assert len(C.CCCH_BLOCK_TABLE) == 51


def test_ccch_block_number_ranges():
    for fn in range(51):
        value = C.CCCH_BLOCK_TABLE[fn]
        if value >= 0:
            assert 0 <= value <= 8


# ---------------------------------------------------------------------------
# Slot / frame assignment
# ---------------------------------------------------------------------------
def test_assign_frame_slot_from_sample_start():
    bursts = [_burst_at(np.zeros(148, dtype=np.int8), f, s)
              for f, s in ((0, 0), (0, 7), (5, 3), (42, 6))]
    assign_frame_slot(bursts, sps=SPS)
    assert [(b.frame_index, b.slot) for b in bursts] == \
        [(0, 0), (0, 7), (5, 3), (42, 6)]


def test_assign_frame_slot_falls_back_to_start():
    b = Burst(start=21 * C.GSM_SLOT_SYMBOLS,
              bits=np.zeros(148, dtype=np.int8), soft=np.zeros(148))
    assign_frame_slot([b], sps=SPS)
    assert b.frame_index == 21 // 8
    assert b.slot == 21 % 8


# ---------------------------------------------------------------------------
# xCCH grouping
# ---------------------------------------------------------------------------
def test_decode_xcch_bursts():
    rng = np.random.default_rng(21)
    info = rng.integers(0, 2, 184).astype(np.int8)
    result = decode_bursts(_xcch_bursts(info), sps=SPS)
    messages = result.xcch_messages
    assert len(messages) == 1
    msg = messages[0]
    assert msg.flags["bursts_present"] == 4
    assert np.array_equal(msg.info_bits, info)
    assert msg.quality > 0.9
    assert msg.slot == 2


def test_decode_xcch_with_missing_burst():
    rng = np.random.default_rng(22)
    info = rng.integers(0, 2, 184).astype(np.int8)
    bursts = _xcch_bursts(info)
    del bursts[1]  # one erasure inside the four-frame window
    result = decode_bursts(bursts, sps=SPS)
    messages = result.xcch_messages
    assert len(messages) == 1
    assert result.stats["xcch_erasure_blocks"] == 1
    assert np.array_equal(messages[0].info_bits, info)
    assert messages[0].flags["bursts_present"] == 3


def test_xcch_garbage_is_rejected():
    rng = np.random.default_rng(23)
    bursts = []
    for i in range(4):
        bits = rng.integers(0, 2, 148).astype(np.int8)
        bursts.append(_burst_at(bits, 5 + i, 2))
    result = decode_bursts(bursts, sps=SPS)
    assert result.xcch_messages == []


# ---------------------------------------------------------------------------
# BCCH slot detection and block kind
# ---------------------------------------------------------------------------
def test_bcch_slot_detection_and_block_kind():
    info = np.zeros(184, dtype=np.int8)
    bursts = []
    # SCH at local frames 5 and 15 in slot 0 identifies the BCCH carrier.
    for local_frame, fn in ((5, 1), (15, 11)):
        bits = sch_burst(encode_sch(fn, 42))
        bursts.append(_burst_at(bits, local_frame, 0, kind="sch", tsc=None))
    bursts += _xcch_bursts(info, tsc=7, slot=0, start_frame=6)
    result = decode_bursts(bursts, sps=SPS)

    assert result.bsic == 42
    assert result.frame_offset == -4
    xcch = result.xcch_messages
    assert len(xcch) == 1
    msg = xcch[0]
    assert msg.flags["timeslot"] == 0
    assert msg.flags["block_kind"] == "BCCH"
    assert msg.flags["logical_hint"] == "BCCH"
    assert msg.frame_number == 2


def test_ccch_window_uses_lapdm_ccch_hint():
    # An idle Bbis block on TS0 at a CCCH frame is still recognised.
    info = np.zeros(184, dtype=np.int8)
    from gsm.gsmdec.coding import bytes_to_bits
    raw = bytes([0x01] + [0x2B] * 22)
    info = bytes_to_bits(raw, msb_first=False)
    bursts = []
    for local_frame, fn in ((5, 1), (15, 11)):
        bits = sch_burst(encode_sch(fn, 42))
        bursts.append(_burst_at(bits, local_frame, 0, kind="sch", tsc=None))
    # abs frame 22 -> t3 22 -> CCCH block B3
    bursts += _xcch_bursts(info, tsc=7, slot=0, start_frame=26)
    result = decode_bursts(bursts, sps=SPS)
    msg = [m for m in result.xcch_messages if m.frame_number == 22][0]
    assert msg.flags["block_kind"] == "CCCH"
    assert msg.flags["logical_hint"] == "CCCH"
    assert msg.lapdm is not None and msg.lapdm.idle

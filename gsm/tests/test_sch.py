"""SCH: encode/decode round-trips, frame-number parsing and CRC gating."""

import numpy as np
import pytest

from gsm.gsmdec import constants as C
from gsm.gsmdec import sch


FRAME_NUMBERS = [1, 11, 1337, 51 * 26 * 5 + 31, 51 * 26 * 2000 + 31]


@pytest.mark.parametrize("fn", FRAME_NUMBERS)
@pytest.mark.parametrize("bsic", [0, 42, 63])
def test_sch_roundtrip(fn, bsic):
    coded = sch.encode_sch(fn, bsic)
    assert len(coded) == 78
    info, metric = sch.decode_sch(1.0 - 2.0 * coded)
    assert info is not None
    assert info.frame_number == fn
    assert info.bsic == bsic
    assert info.ncc == (bsic >> 3) & 7
    assert info.bcc == bsic & 7
    assert info.t3 == fn % 51
    assert metric > 0


@pytest.mark.parametrize("fn", [1, 21, 31, 41, 51 * 26 * 3 + 11])
def test_sch_info_layout(fn):
    info_bits = sch.build_sch_info(fn, 0x2A)
    assert len(info_bits) == 25
    parsed = sch.parse_sch_info(info_bits)
    assert parsed.frame_number == fn
    assert parsed.bsic == 0x2A
    assert parsed.t3 == fn % 51


def test_sch_parse_rejects_short():
    with pytest.raises(ValueError):
        sch.parse_sch_info(np.zeros(20, dtype=np.int8))


def test_sch_requires_78_bits():
    info, metric = sch.decode_sch(np.zeros(77))
    assert info is None
    assert metric == float("-inf")


def test_sch_crc_rejects_noise():
    rng = np.random.default_rng(11)
    failures = 0
    for _ in range(20):
        info, _metric = sch.decode_sch(rng.normal(size=78))
        if info is None:
            failures += 1
    assert failures == 20


def test_sch_burst_placement():
    coded = sch.encode_sch(11, 42)
    bits = sch_burst_bits(coded)
    assert np.array_equal(bits[C.SCH_SYNC], C.SCH_SYNC_BITS)
    soft = 1.0 - 2.0 * bits
    data = np.concatenate([soft[C.SCH_DATA1], soft[C.SCH_DATA2]])
    info, _metric = sch.decode_sch(data)
    assert info is not None and info.frame_number == 11


def sch_burst_bits(coded):
    from gsm.gsmdec.bursts import sch_burst

    return sch_burst(coded)

"""RACH: encode/decode with a known and an unknown BSIC."""

import numpy as np
import pytest

from gsm.gsmdec import constants as C
from gsm.gsmdec import rach
from gsm.gsmdec.bursts import access_burst, extract_access_data


RA_VALUES = [0, 1, 0x3F, 0x7F, 0xA5, 0xFF]


@pytest.mark.parametrize("ra", RA_VALUES)
@pytest.mark.parametrize("bsic", [0, 42, 63])
def test_rach_roundtrip_known_bsic(ra, bsic):
    coded = rach.encode_rach(ra, bsic)
    assert len(coded) == 36
    info = rach.decode_rach(1.0 - 2.0 * coded, bsic=bsic)
    assert info is not None
    assert info.ra == ra
    assert info.bsic == bsic


@pytest.mark.parametrize("ra", RA_VALUES)
def test_rach_roundtrip_unknown_bsic(ra):
    bsic = 42
    coded = rach.encode_rach(ra, bsic)
    info = rach.decode_rach(1.0 - 2.0 * coded)
    assert info is not None
    assert info.ra == ra
    assert info.bsic == bsic


def test_rach_wrong_bsic_fails():
    coded = rach.encode_rach(0x55, 42)
    info = rach.decode_rach(1.0 - 2.0 * coded, bsic=43)
    assert info is None


def test_rach_requires_36_bits():
    assert rach.decode_rach(np.zeros(35), bsic=1) is None


def test_rach_burst_extraction():
    coded = rach.encode_rach(0xA5, 42)
    bits = access_burst(coded)
    assert np.array_equal(bits[C.ACCESS_SYNC], C.RACH_SYNC_BITS)
    soft = 1.0 - 2.0 * bits
    data = extract_access_data(soft)
    info = rach.decode_rach(data, bsic=42)
    assert info is not None and info.ra == 0xA5

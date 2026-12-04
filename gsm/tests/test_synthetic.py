"""End-to-end tests through the synthetic GMSK transmitter."""

import numpy as np
import pytest

from gsm.gsmdec.receiver import decode_iq
from gsm.gsmdec.synthetic import (
    rach_transmission,
    sch_transmission,
    tch_f_transmission,
    xcch_transmission,
)


OFFSET = 40e3
SNR = 40.0


@pytest.fixture(scope="module")
def xcch_case():
    rng = np.random.default_rng(42)
    info = rng.integers(0, 2, 184).astype(np.int8)
    tx = xcch_transmission(info, tsc=3, slot=2, frame_start=5,
                           offset=OFFSET, snr_db=SNR)
    return info, decode_iq(tx.iq, fs=tx.fs, offset=tx.offset)


def test_synthetic_xcch(xcch_case):
    info, result = xcch_case
    assert result.offset == pytest.approx(OFFSET, rel=1e-6)
    messages = result.xcch_messages
    assert len(messages) == 1
    assert messages[0].crc_ok
    assert messages[0].slot == 2
    assert messages[0].frame_number == 5
    assert np.array_equal(messages[0].info_bits, info)


def test_synthetic_sch():
    tx = sch_transmission(1, 42, slot=0, frame_start=0,
                          offset=OFFSET, snr_db=SNR)
    result = decode_iq(tx.iq, fs=tx.fs, offset=tx.offset)
    assert result.stats["sch_decoded"] == 1
    info = result.sch_messages[0].sch
    assert info.frame_number == 1
    assert info.bsic == 42
    assert result.bsic == 42
    assert result.frame_offset == 1


def test_synthetic_rach_known_bsic():
    tx = rach_transmission(0xA5, 42, slot=0, frame_start=0,
                           offset=OFFSET, snr_db=SNR)
    result = decode_iq(tx.iq, fs=tx.fs, offset=tx.offset, bsic=42)
    assert result.stats["rach_decoded"] == 1
    info = result.rach_messages[0].rach
    assert info.ra == 0xA5
    assert info.bsic == 42
    assert result.rach_messages[0].flags["bsic_guess"] is False


def test_synthetic_rach_blind_bsic():
    tx = rach_transmission(0xA5, 42, slot=0, frame_start=0,
                           offset=OFFSET, snr_db=SNR)
    result = decode_iq(tx.iq, fs=tx.fs, offset=tx.offset)
    assert result.stats["rach_decoded"] == 1
    info = result.rach_messages[0].rach
    assert info.ra == 0xA5
    assert info.bsic == 42
    assert result.rach_messages[0].flags["bsic_guess"] is True


def test_synthetic_tch_f():
    rng = np.random.default_rng(3)
    speech = rng.integers(0, 2, 260).astype(np.int8)
    tx = tch_f_transmission(speech, tsc=3, slot=2, frame_start=5,
                            offset=OFFSET, snr_db=SNR)
    result = decode_iq(tx.iq, fs=tx.fs, offset=tx.offset)
    assert result.stats["tch_blocks"] == 1
    block = result.tch_messages[0].tch
    assert block.crc_ok
    assert np.array_equal(block.speech_bits, speech)


def test_synthetic_xcch_tonal_offset():
    """A larger carrier offset is corrected by the receiver."""
    rng = np.random.default_rng(7)
    info = rng.integers(0, 2, 184).astype(np.int8)
    tx = xcch_transmission(info, tsc=0, slot=1, frame_start=3,
                           offset=80e3, snr_db=SNR)
    result = decode_iq(tx.iq, fs=tx.fs, offset=tx.offset)
    assert len(result.xcch_messages) == 1
    assert np.array_equal(result.xcch_messages[0].info_bits, info)

"""TCH/F coding: direct and eight-burst round-trips."""

import numpy as np
import pytest

from gsm.gsmdec import tch_f


def _speech_bits(seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, tch_f.TCH_F_SPEECH_BITS).astype(np.int8)


def test_tch_f_encode_lengths():
    sp = _speech_bits()
    inter = tch_f.encode_tch_f(sp)
    assert len(inter) == tch_f.TCH_F_INTERLEAVED_BITS
    coded = tch_f.tch_f_deinterleave(inter)
    assert len(coded) == tch_f.TCH_F_CODED_BITS


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_tch_f_direct_roundtrip(seed):
    sp = _speech_bits(seed)
    inter = tch_f.encode_tch_f(sp)
    block = tch_f.decode_tch_f(1.0 - 2.0 * tch_f.tch_f_deinterleave(inter))
    assert block.crc_ok
    assert np.array_equal(block.speech_bits, sp)


def test_tch_f_eight_burst_roundtrip():
    sp = _speech_bits(4)
    bursts = tch_f.encode_tch_f_bursts(sp)
    assert len(bursts) == tch_f.TCH_F_BURSTS
    assert all(len(b) == 148 for b in bursts)
    block = tch_f.decode_tch_f_bursts([1.0 - 2.0 * b for b in bursts])
    assert block is not None
    assert block.crc_ok
    assert np.array_equal(block.speech_bits, sp)


def test_tch_f_interleave_inverse():
    rng = np.random.default_rng(5)
    coded = rng.integers(0, 2, tch_f.TCH_F_CODED_BITS).astype(np.int8)
    inter = tch_f.tch_f_interleave(coded)
    assert np.array_equal(tch_f.tch_f_deinterleave(inter), coded)


def test_tch_f_burst_map_inverse():
    rng = np.random.default_rng(5)
    iB = rng.integers(0, 2, 114).astype(np.int8)
    for odd in (0, 1):
        eB = tch_f.tch_f_burst_map(iB, odd, h=1)
        assert len(eB) == 116
        recovered, h = tch_f.tch_f_burst_unmap(eB, odd)
        assert h == 1
        used = list(range(odd, 57, 2)) + list(range(58 - odd, 114, 2))
        assert np.array_equal(recovered[used], iB[used])


def test_tch_f_decode_rejects_noise():
    rng = np.random.default_rng(6)
    block = tch_f.decode_tch_f(rng.normal(size=tch_f.TCH_F_CODED_BITS))
    assert not block.crc_ok


def test_tch_f_requires_correct_sizes():
    with pytest.raises(ValueError):
        tch_f.encode_tch_f(np.zeros(259, dtype=np.int8))
    with pytest.raises(ValueError):
        tch_f.decode_tch_f(np.zeros(455))
    assert tch_f.decode_tch_f_bursts([np.zeros(148)] * 7) is None

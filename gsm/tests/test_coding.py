"""Tests for the channel-coding primitives and byte packing."""

import numpy as np
import pytest

from gsm.gsmdec import coding as K


def test_conv_roundtrip():
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2, 100).astype(np.int8)
    coded = K.conv_encode(bits)
    assert len(coded) == 2 * (len(bits) + K.CONV_TAIL)
    dec, metric = K.conv_decode(1.0 - 2.0 * coded, len(bits))
    assert np.array_equal(dec, bits)
    assert metric > 0


def test_conv_roundtrip_hard_bits():
    rng = np.random.default_rng(2)
    bits = rng.integers(0, 2, 64).astype(np.int8)
    coded = K.conv_encode(bits)
    dec, _metric = K.conv_decode(coded, len(bits), soft=False)
    assert np.array_equal(dec, bits)


@pytest.mark.parametrize("code", [K.FIRE_CRC40, K.SCH_CRC10, K.RACH_CRC6])
def test_crc_roundtrip(code):
    rng = np.random.default_rng(3)
    info = rng.integers(0, 2, 120).astype(np.int8)
    parity = K.crc_bits(code, info)
    assert K.crc_check(code, info, parity)
    broken = parity.copy()
    broken[0] ^= 1
    assert not K.crc_check(code, info, broken)


def test_crc_detects_info_error():
    info = np.zeros(184, dtype=np.int8)
    parity = K.crc_bits(K.FIRE_CRC40, info)
    info[7] = 1
    assert not K.crc_check(K.FIRE_CRC40, info, parity)


def test_fire_helpers_match():
    info = np.array([1, 0, 1, 1, 0, 0, 1, 0], dtype=np.int8)
    parity = K.fire_crc_bits(info)
    assert np.array_equal(parity, K.crc_bits(K.FIRE_CRC40, info))
    assert K.fire_check(info, parity)


def test_xcch_interleave_inverse():
    rng = np.random.default_rng(4)
    coded = rng.integers(0, 2, K.XCCH_CODED_BITS).astype(np.int8)
    inter = K.xcch_interleave(coded)
    assert np.array_equal(K.xcch_deinterleave(inter), coded)


def test_xcch_roundtrip():
    rng = np.random.default_rng(5)
    info = rng.integers(0, 2, K.XCCH_INFO_BITS).astype(np.int8)
    coded, inter = K.xcch_encode(info)
    assert len(coded) == K.XCCH_CODED_BITS
    assert len(inter) == K.XCCH_CODED_BITS
    decoded, _metric, ok = K.xcch_decode(1.0 - 2.0 * inter)
    assert ok
    assert np.array_equal(decoded, info)


def test_xcch_decode_with_erasures():
    """Three good bursts plus one erasure must still decode."""
    rng = np.random.default_rng(6)
    info = rng.integers(0, 2, K.XCCH_INFO_BITS).astype(np.int8)
    _coded, inter = K.xcch_encode(info)
    soft = 1.0 - 2.0 * inter.astype(np.float64)
    for burst in range(4):
        erased = soft.copy()
        erased[burst * 114:(burst + 1) * 114] = 0.0
        decoded, _metric, ok = K.xcch_decode(erased)
        assert ok, f"erasing burst {burst} broke decoding"
        assert np.array_equal(decoded, info)


def test_xcch_rejects_garbage():
    rng = np.random.default_rng(7)
    noise = rng.normal(size=K.XCCH_CODED_BITS)
    _info, _metric, ok = K.xcch_decode(noise)
    assert not ok


def test_bits_to_bytes_lsb_and_msb():
    bits = np.array([1, 0, 0, 0, 0, 0, 0, 0,
                     0, 1, 1, 0, 1, 0, 1, 0], dtype=np.int8)
    assert K.bits_to_bytes(bits, msb_first=False) == bytes([0x01, 0x56])
    assert K.bits_to_bytes(bits, msb_first=True) == bytes([0x80, 0x6A])


def test_bytes_to_bits_roundtrip():
    data = bytes([0x2B, 0x06, 0x1B, 0xA5])
    for msb_first in (True, False):
        bits = K.bytes_to_bits(data, msb_first=msb_first)
        assert len(bits) == 32
        assert K.bits_to_bytes(bits, msb_first=msb_first) == data


def test_soft_quality_bounds():
    bits = np.array([0, 1, 0, 1], dtype=np.int8)
    ref = bits
    assert K.soft_quality(1.0 - 2.0 * bits, ref) == pytest.approx(1.0)
    assert K.soft_quality(-(1.0 - 2.0 * bits), ref) == pytest.approx(-1.0)

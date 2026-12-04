"""GSM channel coding primitives (3GPP TS 45.003 / 05.03).

Implements:

* the rate-1/2 K=5 convolutional code used by xCCH, SCH and RACH,
* soft-decision Viterbi decoding,
* the FIRE CRC-40, CRC-10 (SCH) and CRC-6 (RACH) checks,
* xCCH block interleaving and burst mapping.

All bit arrays are numpy ``int8`` arrays of 0/1 unless stated otherwise.
Soft bits use the "sbit" convention: positive means bit 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Convolutional code
# ---------------------------------------------------------------------------
#: Generator polynomials for the common GSM rate-1/2, K=5 code.
G0 = 0b11001  # 1 + D^3 + D^4
G1 = 0b11011  # 1 + D + D^3 + D^4
CONV_K = 5
CONV_STATES = 1 << (CONV_K - 1)
CONV_TAIL = 4


def _parity(x: int) -> int:
    return bin(x).count("1") & 1


def _build_trellis(g0: int = G0, g1: int = G1, k: int = CONV_K):
    """Return (next_state, out0, out1) arrays indexed by [state, input_bit]."""
    n_states = 1 << (k - 1)
    ns = np.zeros((n_states, 2), dtype=np.int16)
    o0 = np.zeros((n_states, 2), dtype=np.int8)
    o1 = np.zeros((n_states, 2), dtype=np.int8)
    for st in range(n_states):
        for b in (0, 1):
            src = b | (st << 1)
            o0[st, b] = _parity(src & g0)
            o1[st, b] = _parity(src & g1)
            ns[st, b] = ((st << 1) | b) & (n_states - 1)
    return ns, o0, o1


_TRELLIS = _build_trellis()


def conv_encode(bits, g0: int = G0, g1: int = G1, k: int = CONV_K,
                tail: int = CONV_TAIL) -> np.ndarray:
    """Encode ``bits`` and append ``tail`` zero bits (terminated code)."""
    bits = np.asarray(bits, dtype=np.int8).ravel()
    data = np.concatenate([bits, np.zeros(tail, dtype=np.int8)])
    state = 0
    mask = (1 << (k - 1)) - 1
    out = np.empty(len(data) * 2, dtype=np.int8)
    for i, b in enumerate(data):
        src = int(b) | (state << 1)
        out[2 * i] = _parity(src & g0)
        out[2 * i + 1] = _parity(src & g1)
        state = ((state << 1) | int(b)) & mask
    return out


def conv_decode(rx, nbits: int, g0: int = G0, g1: int = G1,
                k: int = CONV_K, tail: int = CONV_TAIL,
                soft: bool = True) -> Tuple[np.ndarray, float]:
    """Viterbi-decode ``rx``.

    Parameters
    ----------
    rx : array-like
        Coded bits.  If ``soft`` is true, values are soft bits where
        positive means 0 (the usual sbit convention).  Otherwise they are
        hard 0/1 bits.
    nbits : int
        Number of information bits (excluding the ``tail`` zero bits).

    Returns
    -------
    (bits, metric)
        Decoded information bits and the path metric (higher is better for
        soft input; for hard input this is the negated Hamming distance).
    """
    n_states = 1 << (k - 1)
    n = nbits + tail
    rx_raw = np.asarray(rx).ravel()
    if len(rx_raw) < 2 * n:
        raise ValueError(f"need {2*n} coded bits, got {len(rx_raw)}")
    ns, o0, o1 = _TRELLIS

    if soft:
        rx = rx_raw.astype(np.float64)
        r0 = rx[0:2 * n:2]
        r1 = rx[1:2 * n:2]
    else:
        # hard 0/1 -> +1 for zero, -1 for one
        hard = rx_raw.astype(np.int64) & 1
        r0 = 1.0 - 2.0 * hard[0:2 * n:2]
        r1 = 1.0 - 2.0 * hard[1:2 * n:2]

    NEG = -1.0e18
    metrics = np.full(n_states, NEG, dtype=np.float64)
    metrics[0] = 0.0
    # backpointers: predecessor state and input bit, per destination state
    prev_state = np.zeros((n, n_states), dtype=np.int16)
    prev_bit = np.zeros((n, n_states), dtype=np.int8)

    for i in range(n):
        bm0 = np.where(o0 == 0, r0[i], -r0[i]).astype(np.float64)
        bm1 = np.where(o1 == 0, r1[i], -r1[i]).astype(np.float64)
        new_metrics = np.full(n_states, NEG, dtype=np.float64)
        for st in range(n_states):
            base = metrics[st]
            if base <= NEG / 2:
                continue
            for b in (0, 1):
                dest = int(ns[st, b])
                m = base + (bm0[st, b] + bm1[st, b])
                if m > new_metrics[dest]:
                    new_metrics[dest] = m
                    prev_state[i, dest] = st
                    prev_bit[i, dest] = b
        metrics = new_metrics

    state = 0  # terminated code
    out = np.zeros(n, dtype=np.int8)
    for i in range(n - 1, -1, -1):
        out[i] = prev_bit[i, state]
        state = int(prev_state[i, state])
    return out[:nbits], float(metrics[0])


# ---------------------------------------------------------------------------
# CRC (matches libosmocoding's osmo_crcXXgen_compute_bits)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CrcCode:
    poly: int
    width: int
    init: int = 0
    remainder: int = 0


FIRE_CRC40 = CrcCode(0x0004820009, 40, 0, 0xFFFFFFFFFF)
SCH_CRC10 = CrcCode(0x175, 10, 0, 0x3FF)
RACH_CRC6 = CrcCode(0x2F, 6, 0, 0x3F)


def crc_compute(bits, code: CrcCode) -> int:
    """Compute a GSM-style CRC over ``bits``."""
    bits = np.asarray(bits, dtype=np.int8).ravel()
    n = code.width - 1
    mask = (1 << code.width) - 1
    crc = code.init & mask
    top = 1 << n
    for bit in bits:
        crc ^= (int(bit) & 1) << n
        if crc & top:
            crc = ((crc << 1) ^ code.poly) & mask
        else:
            crc = (crc << 1) & mask
    return crc ^ code.remainder


def crc_bits(code: CrcCode, bits) -> np.ndarray:
    """Return the CRC of ``bits`` as a list of 0/1 bits, MSB first."""
    crc = crc_compute(bits, code)
    return np.array([(crc >> (code.width - 1 - i)) & 1
                     for i in range(code.width)], dtype=np.int8)


def crc_check(code: CrcCode, info, parity) -> bool:
    """Check ``parity`` against the CRC of ``info``."""
    info = np.asarray(info, dtype=np.int8).ravel()
    parity = np.asarray(parity, dtype=np.int8).ravel()
    if len(parity) != code.width:
        return False
    expected = crc_bits(code, info)
    return bool(np.array_equal(expected, parity))


# Backwards-friendly aliases used by some tests.
def fire_crc_bits(bits) -> np.ndarray:
    return crc_bits(FIRE_CRC40, bits)


def fire_check(info, parity) -> bool:
    return crc_check(FIRE_CRC40, info, parity)


# ---------------------------------------------------------------------------
# xCCH interleaving and burst mapping
# ---------------------------------------------------------------------------
XCCH_CODED_BITS = 456       # 228 * 2
XCCH_INFO_BITS = 184        # L2 frame
XCCH_PARITY_BITS = 40
XCCH_INPUT_BITS = XCCH_INFO_BITS + XCCH_PARITY_BITS  # 224 + 4 tail
XCCH_BURST_DATA_BITS = 114  # per burst, after removing stealing flags
XCCH_BURSTS = 4


def xcch_interleave(cB) -> np.ndarray:
    """Interleave 456 coded bits into 456 bits (4 x 114)."""
    cB = np.asarray(cB, dtype=np.int8).ravel()
    if len(cB) != XCCH_CODED_BITS:
        raise ValueError(f"expected {XCCH_CODED_BITS} coded bits")
    iB = np.zeros(XCCH_CODED_BITS, dtype=np.int8)
    for k in range(XCCH_CODED_BITS):
        B = k & 3
        j = 2 * ((49 * k) % 57) + ((k & 7) >> 2)
        iB[B * 114 + j] = cB[k]
    return iB


def xcch_deinterleave(iB) -> np.ndarray:
    """Inverse of :func:`xcch_interleave` (preserves input dtype)."""
    iB = np.asarray(iB).ravel()
    if len(iB) != XCCH_CODED_BITS:
        raise ValueError(f"expected {XCCH_CODED_BITS} interleaved bits")
    cB = np.zeros(XCCH_CODED_BITS, dtype=iB.dtype)
    for k in range(XCCH_CODED_BITS):
        B = k & 3
        j = 2 * ((49 * k) % 57) + ((k & 7) >> 2)
        cB[k] = iB[B * 114 + j]
    return cB


def xcch_burst_map(iB114, hl: int = 0, hn: int = 0) -> np.ndarray:
    """Map 114 interleaved bits into the 116 data bits of a normal burst.

    The returned array is ``eB``: burst bits 3..61 followed by 87..145.
    """
    iB114 = np.asarray(iB114, dtype=np.int8).ravel()
    if len(iB114) != 114:
        raise ValueError("expected 114 bits")
    eB = np.zeros(116, dtype=np.int8)
    eB[0:57] = iB114[0:57]
    eB[57] = hl & 1
    eB[58] = hn & 1
    eB[59:116] = iB114[57:114]
    return eB


def xcch_burst_unmap(eB116):
    """Inverse of :func:`xcch_burst_map`.

    Returns ``(iB114, hl, hn)``.
    """
    eB = np.asarray(eB116, dtype=np.int8).ravel()
    if len(eB) != 116:
        raise ValueError("expected 116 bits")
    return np.concatenate([eB[0:57], eB[59:116]]), int(eB[57]), int(eB[58])


def xcch_encode(info_bits) -> Tuple[np.ndarray, np.ndarray]:
    """Encode 184 L2 bits into 456 interleaved bits.

    Returns ``(coded, interleaved)``.
    """
    info_bits = np.asarray(info_bits, dtype=np.int8).ravel()
    if len(info_bits) != XCCH_INFO_BITS:
        raise ValueError(f"expected {XCCH_INFO_BITS} info bits")
    payload = np.concatenate([info_bits, crc_bits(FIRE_CRC40, info_bits)])
    coded = conv_encode(payload)
    return coded, xcch_interleave(coded)


def xcch_decode(iB456, soft: bool = True) -> Tuple[Optional[np.ndarray], float, bool]:
    """Decode 456 interleaved (soft) bits.

    Returns ``(info_bits, metric, crc_ok)``.  ``info_bits`` is ``None`` when
    the length is wrong.
    """
    iB456 = np.asarray(iB456, dtype=np.float64).ravel()
    if len(iB456) != XCCH_CODED_BITS:
        return None, float("-inf"), False
    cB = xcch_deinterleave(iB456)
    dec, metric = conv_decode(cB, XCCH_INPUT_BITS, soft=soft)
    info = dec[:XCCH_INFO_BITS]
    parity = dec[XCCH_INFO_BITS:]
    ok = crc_check(FIRE_CRC40, info, parity)
    return info, metric, ok


# ---------------------------------------------------------------------------
# Helpers for packed bytes
# ---------------------------------------------------------------------------
def bits_to_bytes(bits, msb_first: bool = True) -> bytes:
    """Pack 0/1 bits into bytes.

    ``msb_first=True`` puts the first bit in bit 7 (conventional binary
    packing).  LAPDm/GSM L2 octets are transmitted least-significant bit
    first, so use ``msb_first=False`` for those.
    """
    bits = np.asarray(bits, dtype=np.int8).ravel()
    n = len(bits) // 8
    out = bytearray(n)
    for i in range(n):
        b = 0
        for j in range(8):
            bit = int(bits[8 * i + j] & 1)
            if msb_first:
                b = (b << 1) | bit
            else:
                b |= bit << j
        out[i] = b
    return bytes(out)


def bytes_to_bits(data, msb_first: bool = True) -> np.ndarray:
    """Unpack bytes into 0/1 bits."""
    out = np.empty(len(data) * 8, dtype=np.int8)
    for i, byte in enumerate(data):
        for j in range(8):
            if msb_first:
                out[8 * i + j] = (byte >> (7 - j)) & 1
            else:
                out[8 * i + j] = (byte >> j) & 1
    return out


def sbits_to_hard(soft) -> np.ndarray:
    """Convert sbit-style soft values (positive = 0) to hard 0/1 bits."""
    return (np.asarray(soft) < 0).astype(np.int8)


def soft_quality(soft, hard) -> float:
    """Normalised agreement between soft values and expected hard bits.

    The result is in ``[-1, 1]``: ``1`` means every soft value has the
    expected sign and full magnitude, ``0`` means the soft values are
    uncorrelated with the hypothesis.  This is useful for judging decodes
    whose CRC is weak (notably the 3-bit TCH/F CRC).
    """
    soft = np.asarray(soft, dtype=np.float64).ravel()
    hard = np.asarray(hard, dtype=np.int8).ravel()
    n = min(len(soft), len(hard))
    if n == 0:
        return 0.0
    ref = 1.0 - 2.0 * hard[:n]
    return float(np.sum(soft[:n] * ref) / (np.sum(np.abs(soft[:n])) + 1e-12))

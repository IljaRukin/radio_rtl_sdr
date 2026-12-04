"""TCH/F full-rate speech channel coding (TS 45.003 section 3.1).

This is included so that captures of active voice channels can at least be
identified and their class-1 CRC validated.  Decoding the 260 speech bits
into audio is outside the scope of this package (it would require a GSM
speech codec and, for a real call, the ciphering key).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .coding import CrcCode, conv_decode, conv_encode, crc_bits, crc_check
from .bursts import extract_normal_data

TCH_F_CODED_BITS = 456
TCH_F_INTERLEAVED_BITS = 912  # 8 bursts * 114 positions, half unused
TCH_F_CLASS1_BITS = 182
TCH_F_CLASS2_BITS = 78
TCH_F_SPEECH_BITS = 260
TCH_F_BURSTS = 8

TCH_F_CRC3 = CrcCode(0x3, 3, 0, 0x7)


# ---------------------------------------------------------------------------
# Burst mapping
# ---------------------------------------------------------------------------
def tch_f_burst_unmap(eB116, odd: int):
    """Extract the 114 interleaved positions of one TCH/F burst.

    ``odd`` is 0 for the first four bursts of a block and 1 for the last
    four.  Unused positions are returned as 0.
    """
    eB = np.asarray(eB116)
    iB = np.zeros(114, dtype=eB.dtype)
    odd = int(odd) & 1
    for i in range(odd, 57, 2):
        iB[i] = eB[i]
    for i in range(58 - odd, 114, 2):
        iB[i] = eB[i + 2]
    h = eB[58] if odd == 0 else eB[57]
    return iB, h


def tch_f_burst_map(iB114, odd: int, h: int = 0) -> np.ndarray:
    """Map one burst's 114 interleaved positions into a 116-bit ``eB``."""
    iB = np.asarray(iB114)
    eB = np.zeros(116, dtype=iB.dtype)
    odd = int(odd) & 1
    for i in range(odd, 57, 2):
        eB[i] = iB[i]
    for i in range(58 - odd, 114, 2):
        eB[i + 2] = iB[i]
    eB[57 if odd else 58] = h
    return eB


def tch_f_interleave(cB456) -> np.ndarray:
    cB = np.asarray(cB456)
    iB = np.zeros(TCH_F_INTERLEAVED_BITS, dtype=cB.dtype)
    for k in range(TCH_F_CODED_BITS):
        B = k & 7
        j = 2 * ((49 * k) % 57) + ((k & 7) >> 2)
        iB[B * 114 + j] = cB[k]
    return iB


def tch_f_deinterleave(iB912) -> np.ndarray:
    iB = np.asarray(iB912)
    cB = np.zeros(TCH_F_CODED_BITS, dtype=iB.dtype)
    for k in range(TCH_F_CODED_BITS):
        B = k & 7
        j = 2 * ((49 * k) % 57) + ((k & 7) >> 2)
        cB[k] = iB[B * 114 + j]
    return cB


# ---------------------------------------------------------------------------
# Speech-bit reordering
# ---------------------------------------------------------------------------
def _unreorder(u185):
    """Split the 185 decoded bits into 182 data bits + 3 parity bits."""
    u = np.asarray(u185, dtype=np.int8)
    d = np.zeros(185, dtype=np.int8)
    p = np.zeros(3, dtype=np.int8)
    for i in range(91):
        d[2 * i] = u[i]
        d[2 * i + 1] = u[184 - i]
    p[:] = u[91:94]
    return d, p


def _reorder(d182, p3):
    """Inverse of :func:`_unreorder`."""
    d = np.asarray(d182, dtype=np.int8)
    u = np.zeros(185, dtype=np.int8)
    for i in range(91):
        u[i] = d[2 * i]
        u[184 - i] = d[2 * i + 1]
    u[91:94] = np.asarray(p3, dtype=np.int8)
    return u


# ---------------------------------------------------------------------------
# Decoding / encoding
# ---------------------------------------------------------------------------
@dataclass
class TchFBlock:
    speech_bits: np.ndarray       #: 260 bits, class 1 followed by class 2
    crc_ok: bool
    metric: float
    class1: np.ndarray
    class2: np.ndarray
    parity: np.ndarray


def decode_tch_f(soft456) -> TchFBlock:
    """Decode one 456-bit deinterleaved TCH/F block."""
    soft = np.asarray(soft456, dtype=np.float64).ravel()
    if len(soft) != TCH_F_CODED_BITS:
        raise ValueError("TCH/F block needs 456 coded bits")
    dec, metric = conv_decode(soft[:378], 185, soft=True)
    d, p = _unreorder(dec)
    class2 = (soft[378:456] < 0).astype(np.int8)
    speech = np.zeros(260, dtype=np.int8)
    speech[:182] = d[:182]
    speech[182:] = class2
    ok = crc_check(TCH_F_CRC3, d[:50], p)
    return TchFBlock(speech_bits=speech, crc_ok=ok, metric=metric,
                     class1=d[:182], class2=class2, parity=p)


def encode_tch_f(speech260) -> np.ndarray:
    """Encode 260 speech bits into 456 interleaved bits."""
    d = np.asarray(speech260, dtype=np.int8).ravel()
    if len(d) != 260:
        raise ValueError("TCH/F speech block needs 260 bits")
    class1 = d[:182]
    class2 = d[182:]
    parity = crc_bits(TCH_F_CRC3, class1[:50])
    u = _reorder(class1, parity)
    coded1 = conv_encode(u, tail=4)  # 378 bits
    cB = np.concatenate([coded1, class2])
    return tch_f_interleave(cB)


def decode_tch_f_bursts(soft_bursts: Sequence[np.ndarray]) -> Optional[TchFBlock]:
    """Decode a block from eight consecutive normal bursts (soft 148 bits)."""
    if len(soft_bursts) != TCH_F_BURSTS:
        return None
    iB = np.zeros(TCH_F_INTERLEAVED_BITS, dtype=np.float64)
    for i, soft148 in enumerate(soft_bursts):
        eB = extract_normal_data(soft148)
        burst_iB, _h = tch_f_burst_unmap(eB, i >> 2)
        iB[i * 114:(i + 1) * 114] = burst_iB
    return decode_tch_f(tch_f_deinterleave(iB))


def encode_tch_f_bursts(speech260):
    """Encode a speech block into eight 148-bit bursts."""
    from .bursts import normal_burst

    iB = encode_tch_f(speech260)
    bursts = []
    for i in range(TCH_F_BURSTS):
        eB = tch_f_burst_map(iB[i * 114:(i + 1) * 114], i >> 2)
        bits = np.zeros(148, dtype=np.int8)
        bits[3:61] = eB[0:58]
        bits[87:145] = eB[58:116]
        # The midamble is not part of the channel coding; the caller can
        # replace it with a TSC.
        bursts.append(bits)
    return bursts

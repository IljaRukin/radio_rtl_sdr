"""Random access channel (RACH) coding and decoding.

TS 45.003 section 5.3: 8 random-access bits are protected by a CRC-6, whose
parity is masked with the six BSIC bits, then terminated and convolutionally
encoded to 36 bits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .coding import RACH_CRC6, conv_decode, conv_encode, crc_bits, crc_check


@dataclass(frozen=True)
class RachInfo:
    ra: int
    bsic: int
    metric: float


def _bsic_bits(bsic: int) -> np.ndarray:
    return np.array([(int(bsic) >> (5 - i)) & 1 for i in range(6)],
                    dtype=np.int8)


def decode_rach(soft36, bsic: Optional[int] = None,
                exhaustive_bsic: bool = True) -> Optional[RachInfo]:
    """Decode 36 soft RACH bits.

    If ``bsic`` is unknown, all 64 possible BSICs are tried (the six parity
    bits are masked with the BSIC).
    """
    soft36 = np.asarray(soft36, dtype=np.float64).ravel()
    if len(soft36) != 36:
        return None
    dec, metric = conv_decode(soft36, 14, soft=True)
    info = dec[:8]
    parity = dec[8:14]
    candidates = [int(bsic)] if bsic is not None else (
        range(64) if exhaustive_bsic else [])
    for b in candidates:
        adjusted = parity ^ _bsic_bits(b)
        if crc_check(RACH_CRC6, info, adjusted):
            ra = 0
            for bit in info:
                ra = (ra << 1) | int(bit)
            return RachInfo(ra=ra, bsic=int(b), metric=metric)
    return None


def encode_rach(ra: int, bsic: int) -> np.ndarray:
    """Encode an 8-bit RACH value into 36 coded bits."""
    info = np.array([(int(ra) >> (7 - i)) & 1 for i in range(8)],
                    dtype=np.int8)
    parity = crc_bits(RACH_CRC6, info) ^ _bsic_bits(bsic)
    payload = np.concatenate([info, parity])
    return conv_encode(payload, tail=4)

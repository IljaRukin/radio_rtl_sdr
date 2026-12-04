"""Synchronisation channel (SCH) coding and frame-number decoding.

TS 45.003 section 4.1: 25 information bits (19-bit reduced frame number +
6-bit BSIC) are protected by a CRC-10, terminated with four zero bits and
encoded with the rate-1/2 K=5 convolutional code.  The resulting 78 bits are
placed around the 64-bit SCH sync word.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .coding import SCH_CRC10, conv_decode, conv_encode, crc_bits, crc_check


@dataclass(frozen=True)
class SchInfo:
    t1: int
    t2: int
    t3: int
    t3p: int
    ncc: int
    bcc: int
    frame_number: int
    bsic: int


def parse_sch_info(info25) -> SchInfo:
    """Parse the 25 decoded SCH information bits."""
    d = np.asarray(info25, dtype=np.int8).ravel()
    if len(d) < 25:
        raise ValueError("SCH info must be 25 bits")
    bcc = (int(d[4]) << 2) | (int(d[3]) << 1) | int(d[2])
    ncc = (int(d[7]) << 2) | (int(d[6]) << 1) | int(d[5])
    t1 = (
        (int(d[1]) << 10) | (int(d[0]) << 9) | (int(d[15]) << 8) |
        (int(d[14]) << 7) | (int(d[13]) << 6) | (int(d[12]) << 5) |
        (int(d[11]) << 4) | (int(d[10]) << 3) | (int(d[9]) << 2) |
        (int(d[8]) << 1) | int(d[23])
    )
    t2 = ((int(d[22]) << 4) | (int(d[21]) << 3) | (int(d[20]) << 2) |
          (int(d[19]) << 1) | int(d[18]))
    t3p = (int(d[17]) << 2) | (int(d[16]) << 1) | int(d[24])
    t3 = 10 * t3p + 1
    fn = 51 * 26 * t1 + 51 * ((t3 - t2) % 26) + t3
    return SchInfo(t1=t1, t2=t2, t3=t3, t3p=t3p, ncc=ncc, bcc=bcc,
                   frame_number=fn, bsic=(ncc << 3) | bcc)


def decode_sch(soft78) -> Tuple[Optional[SchInfo], float]:
    """Decode 78 soft SCH bits (positive = 0)."""
    soft78 = np.asarray(soft78, dtype=np.float64).ravel()
    if len(soft78) != 78:
        return None, float("-inf")
    dec, metric = conv_decode(soft78, 35, soft=True)
    info = dec[:25]
    parity = dec[25:35]
    if not crc_check(SCH_CRC10, info, parity):
        return None, metric
    return parse_sch_info(info), metric


def build_sch_info(frame_number: int, bsic: int) -> np.ndarray:
    """Build the 25 information bits for a frame number and BSIC."""
    fn = int(frame_number) % (51 * 26 * 2048)
    t1 = fn // (51 * 26)
    t2 = fn % 26
    t3 = fn % 51
    t3p = (t3 - 1) // 10
    ncc = (int(bsic) >> 3) & 7
    bcc = int(bsic) & 7
    d = np.zeros(25, dtype=np.int8)
    d[0] = (t1 >> 9) & 1
    d[1] = (t1 >> 10) & 1
    d[2] = bcc & 1
    d[3] = (bcc >> 1) & 1
    d[4] = (bcc >> 2) & 1
    d[5] = ncc & 1
    d[6] = (ncc >> 1) & 1
    d[7] = (ncc >> 2) & 1
    for i in range(8):
        d[8 + i] = (t1 >> (1 + i)) & 1
    d[15] = (t1 >> 8) & 1
    d[16] = (t3p >> 1) & 1
    d[17] = (t3p >> 2) & 1
    for i in range(5):
        d[18 + i] = (t2 >> i) & 1
    d[23] = t1 & 1
    d[24] = t3p & 1
    return d


def encode_sch(frame_number: int, bsic: int) -> np.ndarray:
    """Encode a frame number/BSIC into the 78 coded SCH bits."""
    info = build_sch_info(frame_number, bsic)
    payload = np.concatenate([info, crc_bits(SCH_CRC10, info)])
    return conv_encode(payload, tail=4)

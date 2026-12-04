"""GSM physical-layer constants.

Most values come from 3GPP TS 45.002 (bursts / training sequences),
TS 45.003 (channel coding) and TS 45.004 (modulation).  They are kept in
one place so the decoder, encoder and tests all agree.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------
# GSM symbol rate is exactly 1625000/6 symbols/s (= 270.8333 kBd).
GSM_SYMBOL_RATE = 1625000.0 / 6.0
GSM_SYMBOL_PERIOD = 1.0 / GSM_SYMBOL_RATE

# One timeslot contains 156.25 symbols (576.9 us), one frame 8 slots
# (120/26 ms) and one 26-frame multiframe 120 ms.
GSM_SLOT_SYMBOLS = 156.25
GSM_FRAME_SYMBOLS = 1250.0
GSM_FRAME_SECONDS = 120.0e-3 / 26.0
GSM_SLOT_SECONDS = GSM_FRAME_SECONDS / 8.0
GSM_FRAME_RATE = 1.0 / GSM_FRAME_SECONDS

#: Samples per symbol used by the decoder internals.
DEFAULT_SPS = 4

# ---------------------------------------------------------------------------
# Burst geometry (bit indices refer to the 148 useful burst bits)
# ---------------------------------------------------------------------------
TAIL_BITS = 3
BURST_BITS = 148          # 3 + 58 + 26 + 58 + 3
BURST_WITH_GUARD = 156.25

# Normal burst:
#   0..3      tail
#   3..61     data (57 payload + 1 stealing flag at bit 60)
#   61..87    training sequence
#   87..145   data (1 stealing flag at bit 87 + 57 payload)
#   145..148  tail
NORMAL_DATA1 = slice(3, 61)
NORMAL_TSC = slice(61, 87)
NORMAL_DATA2 = slice(87, 145)
NORMAL_TAIL1 = slice(0, 3)
NORMAL_TAIL2 = slice(145, 148)
STEALING_BIT_LOW = 60
STEALING_BIT_HIGH = 87

# SCH burst:
SCH_DATA1 = slice(3, 42)       # 39 coded bits
SCH_SYNC = slice(42, 106)      # 64-bit sync word
SCH_DATA2 = slice(106, 145)    # 39 coded bits

# Access (RACH) burst:
ACCESS_TAIL = slice(0, 8)      # 8 extended tail bits
ACCESS_SYNC = slice(8, 49)     # 41-bit sync word
ACCESS_DATA = slice(49, 85)    # 36 coded bits
ACCESS_TAIL2 = slice(85, 88)

# ---------------------------------------------------------------------------
# Training sequence codes (TSC0..TSC7) and the dummy-burst midamble.
# 3GPP TS 45.002, annex A.
# ---------------------------------------------------------------------------
TRAINING_SEQUENCES = np.array(
    [
        [0, 0, 1, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1],
        [0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1],
        [0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0],
        [0, 1, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 0],
        [0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1],
        [0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0],
        [1, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 1, 1],
        [1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0],
        # Dummy burst midamble (TSC index 8 in gr-gsm terminology).
        [0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1],
    ],
    dtype=np.int8,
)
N_TSC = 8
DUMMY_TSC = 8

# ---------------------------------------------------------------------------
# Synchronisation words
# ---------------------------------------------------------------------------
#: 64-bit SCH sync word (TS 45.002, "synchronisation sequence").
SCH_SYNC_BITS = np.array(
    [
        1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 0,
        0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1,
        0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1,
        0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 1, 1,
    ],
    dtype=np.int8,
)

#: 41-bit access-burst sync word (TS 45.002).
RACH_SYNC_BITS = np.array(
    [0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1,
     0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0],
    dtype=np.int8,
)

#: Complete dummy burst (148 bits), used for explicit dummy-burst tests.
DUMMY_BURST_BITS = np.array(
    [
        0, 0, 0,
        1, 1, 1, 1, 1, 0, 1, 1, 0, 1,
        1, 1, 0, 1, 1, 0, 0, 0, 0, 0,
        1, 0, 1, 0, 0, 1, 0, 0, 1, 1,
        1, 0, 0, 0, 0, 0, 1, 0, 0, 1,
        0, 0, 0, 1, 0, 0, 0, 0, 0, 0,
        0, 1, 1, 1, 1, 1, 0, 0,
        0, 1, 1, 1, 0, 0, 0, 1, 0, 1,
        1, 1, 0, 0, 0, 1, 0, 1, 1, 1,
        0, 0, 0, 1, 0, 1,
        0, 1, 1, 1, 0, 1, 0, 0, 1, 0,
        1, 0, 0, 0, 1, 1, 0, 0, 1, 1,
        0, 0, 1, 1, 1, 0, 0, 1, 1, 1,
        1, 0, 1, 0, 0, 1, 1, 1, 1, 1,
        0, 0, 0, 1, 0, 0, 1, 0, 1, 1,
        1, 1, 1, 0, 1, 0, 1, 0,
        0, 0, 0,
    ],
    dtype=np.int8,
)

# ---------------------------------------------------------------------------
# Differential templates for detection.
# ---------------------------------------------------------------------------
def differential_template(bits: np.ndarray) -> np.ndarray:
    """Return +1/-1 per bit transition (+1 = same bit, -1 = flip)."""
    bits = np.asarray(bits, dtype=np.int8)
    return 1.0 - 2.0 * (bits[1:] ^ bits[:-1])


#: Differential training sequence templates, shape (9, 25).
TSC_DIFF_TEMPLATES = np.stack([differential_template(t) for t in TRAINING_SEQUENCES])
SCH_SYNC_DIFF = differential_template(SCH_SYNC_BITS)
RACH_SYNC_DIFF = differential_template(RACH_SYNC_BITS)

# ---------------------------------------------------------------------------
# BCCH / CCCH block schedule in the 51-frame multiframe.
# ---------------------------------------------------------------------------
#: Sentinel values used by :data:`CCCH_BLOCK_TABLE`.
BLOCK_FCCH = -1
BLOCK_SCH = -2
BLOCK_BCCH = -3
BLOCK_IDLE = -4

#: TS 45.002 clause 7, table 3 / figure 8a.  Indexed by ``frame_number % 51``.
#: Values >= 0 are CCCH block numbers B0..B8.
CCCH_BLOCK_TABLE = [
    BLOCK_FCCH, BLOCK_SCH,                              # 0..1
    BLOCK_BCCH, BLOCK_BCCH, BLOCK_BCCH, BLOCK_BCCH,     # 2..5
    0, 0, 0, 0,                                         # 6..9   B0
    BLOCK_FCCH, BLOCK_SCH,                              # 10..11
    1, 1, 1, 1,                                         # 12..15 B1
    2, 2, 2, 2,                                         # 16..19 B2
    BLOCK_FCCH, BLOCK_SCH,                              # 20..21
    3, 3, 3, 3,                                         # 22..25 B3
    4, 4, 4, 4,                                         # 26..29 B4
    BLOCK_FCCH, BLOCK_SCH,                              # 30..31
    5, 5, 5, 5,                                         # 32..35 B5
    6, 6, 6, 6,                                         # 36..39 B6
    BLOCK_FCCH, BLOCK_SCH,                              # 40..41
    7, 7, 7, 7,                                         # 42..45 B7
    8, 8, 8, 8,                                         # 46..49 B8
    BLOCK_IDLE,                                         # 50
]


def block_kind(frame_number: int) -> str:
    """Return the TS0 logical block kind for a frame number."""
    v = CCCH_BLOCK_TABLE[int(frame_number) % 51]
    if v == BLOCK_FCCH:
        return "FCCH"
    if v == BLOCK_SCH:
        return "SCH"
    if v == BLOCK_BCCH:
        return "BCCH"
    if v == BLOCK_IDLE:
        return "IDLE"
    return "CCCH"


# ---------------------------------------------------------------------------
# ARFCN helpers (GSM 900 uplink/downlink)
# ---------------------------------------------------------------------------
def arfcn_to_freq(arfcn: int, uplink: bool = False) -> float:
    """Return the carrier frequency in Hz for a GSM 900 ARFCN."""
    if 1 <= arfcn <= 124:
        base = 890.0e6 if uplink else 935.0e6
        return base + arfcn * 0.2e6
    if arfcn == 0:
        return (890.0e6 if uplink else 935.0e6) + 0.2e6
    raise ValueError(f"ARFCN {arfcn} is not in GSM 900")

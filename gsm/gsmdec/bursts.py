"""GSM burst construction, extraction and classification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import constants as C
from .coding import XCCH_BURST_DATA_BITS, xcch_burst_map, xcch_burst_unmap


# ---------------------------------------------------------------------------
# Construction (used by the synthetic transmitter and tests)
# ---------------------------------------------------------------------------
def normal_burst(iB114, tsc: int, hl: int = 0, hn: int = 0) -> np.ndarray:
    """Build the 148 useful bits of a normal burst."""
    eB = xcch_burst_map(iB114, hl, hn)
    bits = np.zeros(C.BURST_BITS, dtype=np.int8)
    bits[C.NORMAL_DATA1] = eB[0:58]
    bits[C.NORMAL_TSC] = C.TRAINING_SEQUENCES[tsc]
    bits[C.NORMAL_DATA2] = eB[58:116]
    return bits


def sch_burst(coded78) -> np.ndarray:
    """Build the 148 useful bits of a synchronisation burst."""
    coded78 = np.asarray(coded78, dtype=np.int8).ravel()
    if len(coded78) != 78:
        raise ValueError("SCH needs 78 coded bits")
    bits = np.zeros(C.BURST_BITS, dtype=np.int8)
    bits[C.SCH_DATA1] = coded78[:39]
    bits[C.SCH_SYNC] = C.SCH_SYNC_BITS
    bits[C.SCH_DATA2] = coded78[39:]
    return bits


def access_burst(coded36) -> np.ndarray:
    """Build the 148 useful bits of an access burst (RACH)."""
    coded36 = np.asarray(coded36, dtype=np.int8).ravel()
    if len(coded36) != 36:
        raise ValueError("access burst needs 36 coded bits")
    bits = np.zeros(C.BURST_BITS, dtype=np.int8)
    bits[C.ACCESS_SYNC] = C.RACH_SYNC_BITS
    bits[C.ACCESS_DATA] = coded36
    return bits


def dummy_burst() -> np.ndarray:
    return C.DUMMY_BURST_BITS.copy()


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
def extract_normal_data(soft148) -> np.ndarray:
    """Extract the 116 data/stealing bits (``eB``) from a normal burst."""
    soft148 = np.asarray(soft148)
    return np.concatenate([soft148[C.NORMAL_DATA1], soft148[C.NORMAL_DATA2]])


def extract_xcch_burst(soft148):
    """Extract one xCCH burst: ``(iB114, hl, hn)``."""
    eB = extract_normal_data(soft148)
    # For soft values, preserve the sign of the stealing flags.
    hl = 0 if eB[57] >= 0 else 1
    hn = 0 if eB[58] >= 0 else 1
    return np.concatenate([eB[0:57], eB[59:116]]), hl, hn


def extract_sch_data(soft148) -> np.ndarray:
    """Extract the 78 coded SCH bits."""
    soft148 = np.asarray(soft148)
    return np.concatenate([soft148[C.SCH_DATA1], soft148[C.SCH_DATA2]])


def extract_access_data(soft148) -> np.ndarray:
    """Extract the 36 coded RACH bits."""
    return np.asarray(soft148)[C.ACCESS_DATA]


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
@dataclass
class Burst:
    """A detected burst and everything the decoder learned about it."""

    start: int                 #: start symbol index in the differential stream
    bits: np.ndarray           #: hard bits, length 148
    soft: np.ndarray           #: absolute-bit soft values (positive = 0), 148
    diff_soft: Optional[np.ndarray] = None  #: one-symbol differential metrics
    tsc: Optional[int] = None
    tsc_errors: int = 999
    kind: str = "unknown"      #: normal / dummy / sch / access / fcch / unknown
    correlation: float = 0.0
    amplitude: float = 0.0
    frame_number: Optional[int] = None
    extra: dict = field(default_factory=dict)
    phase: int = 0                       #: sample phase (0 .. sps-1)
    sample_start: Optional[float] = None  #: absolute start sample in the IQ stream
    frame_index: Optional[int] = None     #: frame index derived from sample timing
    slot: Optional[int] = None            #: timeslot 0..7
    absolute_frame: Optional[int] = None  #: frame number after SCH calibration

    def is_candidate_xcch(self) -> bool:
        return self.kind in ("normal", "dummy")


def _bit_errors(bits, pattern) -> int:
    pattern = np.asarray(pattern, dtype=np.int8)
    return int(np.sum(np.asarray(bits, dtype=np.int8)[:len(pattern)] != pattern))


def classify_burst(bits148, soft148=None, tsc_threshold: int = 6,
                   sync_threshold: int = 10) -> tuple[str, Optional[int], int, dict]:
    """Classify a 148-bit burst.

    Returns ``(kind, tsc, tsc_errors, extra)``.
    """
    bits148 = np.asarray(bits148, dtype=np.int8)
    if len(bits148) < C.BURST_BITS:
        return "unknown", None, 999, {}

    # Normal burst: find the closest training sequence.
    tsc_region = bits148[C.NORMAL_TSC]
    errors = np.sum(C.TRAINING_SEQUENCES != tsc_region[None, :], axis=1)
    best = int(np.argmin(errors))
    best_err = int(errors[best])
    extra = {"tsc_errors_all": errors.tolist()}

    if best_err <= tsc_threshold:
        kind = "dummy" if best == C.DUMMY_TSC else "normal"
        return kind, best, best_err, extra

    # SCH: check the 64-bit sync word.
    sch_err = _bit_errors(bits148[C.SCH_SYNC], C.SCH_SYNC_BITS)
    if sch_err <= sync_threshold:
        extra["sch_sync_errors"] = sch_err
        return "sch", None, best_err, extra

    # Access burst: check the 41-bit sync word.
    rach_err = _bit_errors(bits148[C.ACCESS_SYNC], C.RACH_SYNC_BITS)
    if rach_err <= sync_threshold:
        extra["rach_sync_errors"] = rach_err
        return "access", None, best_err, extra

    # FCCH: an unmodulated (all-zero differential) burst.
    region = bits148[C.NORMAL_DATA1.start:C.NORMAL_DATA2.stop]
    if len(region):
        zero_frac = float(np.mean(region == 0))
        if zero_frac >= 0.90:
            extra["fcch_zero_fraction"] = zero_frac
            return "fcch", None, best_err, extra

    return "unknown", None, best_err, extra


# ---------------------------------------------------------------------------
# Frequency-burst analysis
# ---------------------------------------------------------------------------
def fcch_frequency_offset(diff_soft148, sps: int = C.DEFAULT_SPS) -> Optional[float]:
    """Estimate the residual carrier offset from an FCCH burst.

    The FCCH is a pure tone at +67.7 kHz relative to the carrier (a phase
    advance of +pi/2 per symbol).  ``diff_soft148`` must be the *differential*
    phase per symbol (``Burst.diff_soft``), in radians, after mixing to
    baseband.  The returned value is in Hz.
    """
    soft148 = np.asarray(diff_soft148, dtype=np.float64).ravel()
    if len(soft148) < 100:
        return None
    # Use the middle of the burst, away from the tails.
    mid = soft148[10:138]
    if np.mean(np.abs(mid)) < 0.2:
        return None
    # Mean phase increment, with the FCCH's nominal +pi/2 removed.
    dphi = np.mean(mid[np.abs(mid) < np.pi]) - np.pi / 2.0
    return float(dphi / (2.0 * np.pi * C.GSM_SYMBOL_PERIOD))

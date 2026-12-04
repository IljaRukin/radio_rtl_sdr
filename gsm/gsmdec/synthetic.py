"""Synthetic GSM transmitter for end-to-end tests and experiments.

The modulator is a straightforward GMSK implementation (Gaussian-filtered
MSK, BT=0.3 by default).  It is not bit-exact with a real base station, but
it produces the same differential phase trajectory that the receiver
expects, so the complete demodulation -> burst classification -> channel
decoding chain can be exercised without a radio.

A transmission is described as ``{slot: {frame: 148_bit_burst}}``.  Use the
helpers below to build the burst bits for xCCH, SCH, RACH and TCH/F, then
call :func:`build_iq` to turn the whole TDMA frame structure into IQ.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
from scipy import signal

from . import constants as C
from .bursts import access_burst, normal_burst, sch_burst
from .coding import xcch_encode
from .rach import encode_rach
from .sch import encode_sch
from .tch_f import encode_tch_f_bursts


# ---------------------------------------------------------------------------
# Burst helpers
# ---------------------------------------------------------------------------
def xcch_bursts(info_bits, tsc: int = 0, hl: int = 0,
                hn: int = 0) -> List[np.ndarray]:
    """Encode 184 L2 bits into four normal bursts."""
    _coded, interleaved = xcch_encode(info_bits)
    return [normal_burst(interleaved[i * 114:(i + 1) * 114], tsc, hl, hn)
            for i in range(4)]


def sch_bursts(frame_number: int, bsic: int) -> List[np.ndarray]:
    """Encode an SCH burst (one frame)."""
    return [sch_burst(encode_sch(frame_number, bsic))]


def rach_bursts(ra: int, bsic: int) -> List[np.ndarray]:
    """Encode a RACH access burst (one frame)."""
    return [access_burst(encode_rach(ra, bsic))]


def tch_f_bursts(speech_bits, tsc: int = 0) -> List[np.ndarray]:
    """Encode 260 speech bits into eight normal bursts with a real TSC."""
    bursts = encode_tch_f_bursts(speech_bits)
    for bits in bursts:
        bits[C.NORMAL_TSC] = C.TRAINING_SEQUENCES[tsc]
        bits[C.NORMAL_TAIL1] = 0
        bits[C.NORMAL_TAIL2] = 0
    return bursts


def dummy_bursts() -> List[np.ndarray]:
    return [C.DUMMY_BURST_BITS.copy()]


def place_bursts(sequence: Sequence[np.ndarray],
                 start_frame: int = 0) -> Dict[int, np.ndarray]:
    """Turn a list of bursts into ``{frame: burst}`` starting at a frame."""
    return {int(start_frame) + i: b for i, b in enumerate(sequence)}


# ---------------------------------------------------------------------------
# GMSK modulation
# ---------------------------------------------------------------------------
def _gaussian_taps(sps_gen: int, bt: float = 0.3) -> np.ndarray:
    """Samples of the Gaussian frequency pulse at ``sps_gen`` samples/symbol."""
    if bt <= 0:
        return np.array([1.0])
    sigma = np.sqrt(np.log(2.0)) / (2.0 * np.pi * bt) * sps_gen
    length = max(1, int(4.0 * sigma))
    k = np.arange(-length, length + 1, dtype=np.float64)
    h = np.exp(-0.5 * (k / sigma) ** 2)
    return h / np.sum(h)


def gmsk_modulate_bits(bits, fs: float = 2.0e6,
                       gen_sps: int = 24, bt: float = 0.3,
                       offset: float = 0.0,
                       snr_db: Optional[float] = None,
                       seed: int = 0) -> np.ndarray:
    """Modulate a continuous bit stream (one bit per symbol) to IQ.

    Bits are 0/1; bit 0 produces a +pi/2 phase advance, bit 1 a -pi/2
    advance.  The signal is generated at ``gen_sps * symbol_rate`` and
    resampled to ``fs``.
    """
    bits = np.asarray(bits, dtype=np.int8).ravel()
    gen_fs = C.GSM_SYMBOL_RATE * gen_sps
    freq = np.zeros(len(bits) * gen_sps, dtype=np.float64)
    # GSM uses differential encoding: the phase change over a symbol is
    # determined by the *transition* between adjacent bits (equal bits ->
    # +pi/2, a change -> -pi/2), not by the absolute bit value.
    transitions = bits ^ np.concatenate([[np.int8(0)], bits[:-1]])
    levels = (1 - 2 * transitions.astype(np.float64)) * (C.GSM_SYMBOL_RATE / 4.0)
    for i, level in enumerate(levels):
        if level:
            freq[i * gen_sps:(i + 1) * gen_sps] = level
    taps = _gaussian_taps(gen_sps, bt)
    if len(taps) > 1:
        freq = signal.lfilter(taps, [1.0], freq)
    phase = 2.0 * np.pi * np.cumsum(freq) / gen_fs
    x = np.exp(1j * phase)
    if fs != gen_fs:
        ratio = Fraction(fs / gen_fs).limit_denominator(10000)
        x = signal.resample_poly(x, ratio.numerator, ratio.denominator)
    if offset:
        t = np.arange(len(x), dtype=np.float64) / fs
        x = x * np.exp(2j * np.pi * offset * t)
    if snr_db is not None:
        rng = np.random.default_rng(seed)
        power = float(np.mean(np.abs(x) ** 2)) or 1.0
        noise_power = power * 10.0 ** (-float(snr_db) / 10.0)
        sigma = np.sqrt(noise_power / 2.0)
        x = x + sigma * (rng.standard_normal(len(x)) +
                         1j * rng.standard_normal(len(x)))
    return x.astype(np.complex128, copy=False)


def build_iq(slot_bursts: Mapping[int, Mapping[int, np.ndarray]],
             n_frames: int, fs: float = 2.0e6,
             offset: float = 0.0, snr_db: Optional[float] = None,
             bt: float = 0.3, gen_sps: int = 24,
             seed: int = 0) -> np.ndarray:
    """Build IQ for a TDMA frame structure.

    Parameters
    ----------
    slot_bursts : mapping
        ``{slot: {frame: 148-bit array}}``.  Missing slots/frames are
        silent, which is what a single-channel capture looks like.
    n_frames : int
        Number of frames to generate.
    """
    gen_fs = C.GSM_SYMBOL_RATE * gen_sps
    slot_samples = int(round(C.GSM_SLOT_SYMBOLS * gen_sps))
    frame_samples = slot_samples * 8
    total = int(n_frames) * frame_samples
    freq = np.zeros(total, dtype=np.float64)
    envelope = np.zeros(total, dtype=np.float64)
    amplitude = C.GSM_SYMBOL_RATE / 4.0

    for slot, per_frame in slot_bursts.items():
        slot = int(slot)
        if not (0 <= slot < 8):
            raise ValueError("slot must be 0..7")
        for frame, bits in per_frame.items():
            frame = int(frame)
            if not (0 <= frame < n_frames):
                continue
            bits = np.asarray(bits, dtype=np.int8).ravel()
            if len(bits) != C.BURST_BITS:
                raise ValueError("bursts must contain 148 bits")
            start = frame * frame_samples + slot * slot_samples
            # Differential encoding: the phase increment for a symbol is
            # set by the transition from the previous bit (reference 0 at
            # the burst boundary), matching gmsk_modulate_bits() and the
            # receiver's cumulative-XOR bit recovery.
            transitions = bits ^ np.concatenate([[np.int8(0)], bits[:-1]])
            for i, transition in enumerate(transitions):
                a = start + i * gen_sps
                freq[a:a + gen_sps] = (1 - 2 * int(transition)) * amplitude

            end = start + C.BURST_BITS * gen_sps
            envelope[start:end] = 1.0
            # Raised-cosine ramps in the guard period.  Keeping the gaps at
            # zero amplitude mirrors an idle base station and, importantly,
            # avoids a constant-phase "DC" that would look like an FCCH.
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, gen_sps,
                                                   endpoint=False)))
            ramp_in = start - gen_sps
            if ramp_in >= 0:
                envelope[ramp_in:start] = np.maximum(envelope[ramp_in:start],
                                                      ramp)
            ramp_out = end + gen_sps
            if ramp_out <= total:
                envelope[end:ramp_out] = np.maximum(envelope[end:ramp_out],
                                                    ramp[::-1])

    taps = _gaussian_taps(gen_sps, bt)
    if len(taps) > 1:
        freq = signal.lfilter(taps, [1.0], freq)
    phase = 2.0 * np.pi * np.cumsum(freq) / gen_fs
    x = np.exp(1j * phase) * envelope

    if fs != gen_fs:
        ratio = Fraction(fs / gen_fs).limit_denominator(10000)
        x = signal.resample_poly(x, ratio.numerator, ratio.denominator)

    if offset:
        t = np.arange(len(x), dtype=np.float64) / fs
        x = x * np.exp(2j * np.pi * offset * t)

    if snr_db is not None:
        rng = np.random.default_rng(seed)
        power = float(np.mean(np.abs(x) ** 2)) or 1.0
        noise_power = power * 10.0 ** (-float(snr_db) / 10.0)
        sigma = np.sqrt(noise_power / 2.0)
        x = x + sigma * (rng.standard_normal(len(x)) +
                         1j * rng.standard_normal(len(x)))
    return x.astype(np.complex128, copy=False)


@dataclass
class SyntheticTransmission:
    iq: np.ndarray
    fs: float
    offset: float
    slot_bursts: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.iq)


# ---------------------------------------------------------------------------
# End-to-end convenience constructors
# ---------------------------------------------------------------------------
def xcch_transmission(info_bits, tsc: int = 0, slot: int = 0,
                      frame_start: int = 0, n_frames: Optional[int] = None,
                      fs: float = 2.0e6, offset: float = 0.0,
                      snr_db: Optional[float] = None,
                      seed: int = 0) -> SyntheticTransmission:
    bursts = xcch_bursts(info_bits, tsc=tsc)
    frames = place_bursts(bursts, frame_start)
    n_frames = n_frames or (frame_start + len(bursts) + 1)
    slot_bursts = {slot: frames}
    iq = build_iq(slot_bursts, n_frames, fs=fs, offset=offset,
                  snr_db=snr_db, seed=seed)
    return SyntheticTransmission(iq, fs, offset, slot_bursts)


def sch_transmission(frame_number: int, bsic: int, slot: int = 0,
                     frame_start: int = 0, n_frames: Optional[int] = None,
                     fs: float = 2.0e6, offset: float = 0.0,
                     snr_db: Optional[float] = None,
                     seed: int = 0) -> SyntheticTransmission:
    bursts = sch_bursts(frame_number, bsic)
    frames = place_bursts(bursts, frame_start)
    n_frames = n_frames or (frame_start + 2)
    slot_bursts = {slot: frames}
    iq = build_iq(slot_bursts, n_frames, fs=fs, offset=offset,
                  snr_db=snr_db, seed=seed)
    return SyntheticTransmission(iq, fs, offset, slot_bursts)


def rach_transmission(ra: int, bsic: int, slot: int = 0,
                      frame_start: int = 0, n_frames: Optional[int] = None,
                      fs: float = 2.0e6, offset: float = 0.0,
                      snr_db: Optional[float] = None,
                      seed: int = 0) -> SyntheticTransmission:
    bursts = rach_bursts(ra, bsic)
    frames = place_bursts(bursts, frame_start)
    n_frames = n_frames or (frame_start + 2)
    slot_bursts = {slot: frames}
    iq = build_iq(slot_bursts, n_frames, fs=fs, offset=offset,
                  snr_db=snr_db, seed=seed)
    return SyntheticTransmission(iq, fs, offset, slot_bursts)


def tch_f_transmission(speech_bits, tsc: int = 0, slot: int = 0,
                       frame_start: int = 0, n_frames: Optional[int] = None,
                       fs: float = 2.0e6, offset: float = 0.0,
                       snr_db: Optional[float] = None,
                       seed: int = 0) -> SyntheticTransmission:
    bursts = tch_f_bursts(speech_bits, tsc=tsc)
    frames = place_bursts(bursts, frame_start)
    n_frames = n_frames or (frame_start + len(bursts) + 1)
    slot_bursts = {slot: frames}
    iq = build_iq(slot_bursts, n_frames, fs=fs, offset=offset,
                  snr_db=snr_db, seed=seed)
    return SyntheticTransmission(iq, fs, offset, slot_bursts)

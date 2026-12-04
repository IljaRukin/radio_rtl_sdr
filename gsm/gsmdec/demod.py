"""GMSK differential demodulation and burst detection.

The front-end is deliberately simple and dependency-light:

1. optional mixing of a carrier offset to baseband,
2. low-pass filtering and polyphase resampling to ``sps`` samples/symbol,
3. one-symbol differential detection,
4. correlation against the nine training sequences, the SCH sync word and
   the RACH sync word,
5. per-burst timing / polarity / residual-frequency refinement.

The output is a list of :class:`~gsmdec.bursts.Burst` objects with soft bits.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal

from . import constants as C
from .bursts import Burst, classify_burst

# ---------------------------------------------------------------------------
# IQ loading / channelisation
# ---------------------------------------------------------------------------
def load_iq(path: str, dtype: str = "complex64") -> np.ndarray:
    """Load interleaved complex IQ samples from a raw file.

    ``dtype="int16"`` means interleaved signed 16-bit I/Q pairs (the usual
    ``rtl_sdr`` output); the samples are scaled to ``[-1, 1)``.
    """
    if str(dtype).lower() in ("int16", "i16", "s16"):
        raw = np.fromfile(path, dtype=np.int16)
        if len(raw) % 2:
            raw = raw[:-1]
        x = (raw[0::2].astype(np.float32)
             + 1j * raw[1::2].astype(np.float32)) / 32768.0
        return x.astype(np.complex128, copy=False)
    x = np.fromfile(path, dtype=dtype)
    return x.astype(np.complex128, copy=False)


def estimate_carrier_offset(x: np.ndarray, fs: float,
                            min_offset: float = 10e3) -> float:
    """Estimate the strongest narrow-band carrier offset.

    This is a convenience for wideband captures.  It finds the strongest
    spectral peak outside a small DC region and returns its frequency.  For
    a capture that is already centred on the GSM channel, the result is
    close to zero and harmless.
    """
    x = np.asarray(x)
    n = min(len(x), 1 << 18)
    if n < 1024:
        return 0.0
    seg = x[:n]
    win = np.hanning(n)
    spec = np.fft.fftshift(np.fft.fft(seg * win))
    freqs = np.fft.fftshift(np.fft.fftfreq(n, 1.0 / fs))
    power = np.abs(spec) ** 2
    # smooth to avoid locking onto a single noise spike
    k = max(1, n // 4096)
    power = np.convolve(power, np.ones(k) / k, mode="same")
    mask = np.abs(freqs) >= min_offset
    if not np.any(mask):
        return 0.0
    peak = freqs[int(np.argmax(np.where(mask, power, 0.0)))]
    # refine with a power centroid in a +/-150 kHz window
    band = np.abs(freqs - peak) < 150e3
    if not np.any(band):
        return float(peak)
    p = power[band]
    return float(np.sum(freqs[band] * p) / (np.sum(p) + 1e-30))


def channelize(x: np.ndarray, fs: float, offset: float = 0.0,
               sps: int = C.DEFAULT_SPS, cutoff: float = 150e3,
               filter_taps: int = 129) -> np.ndarray:
    """Mix, low-pass filter and resample IQ to ``sps`` samples/symbol."""
    x = np.asarray(x, dtype=np.complex128)
    if offset:
        n = np.arange(len(x), dtype=np.float64)
        x = x * np.exp(-2j * np.pi * offset / fs * n)
    if cutoff and cutoff < fs / 2:
        taps = signal.firwin(filter_taps, cutoff, fs=fs, window="hamming")
        # A symmetric FIR convolved in "same" mode has no net group delay;
        # a causal lfilter would shift every burst by ~(len(taps)-1)/2
        # samples and break absolute slot/frame timing.
        if len(x) >= len(taps):
            x = signal.fftconvolve(x, taps, mode="same")
        else:
            x = np.convolve(x, taps, mode="same")
    ratio = Fraction(sps * C.GSM_SYMBOL_RATE / fs).limit_denominator(10000)
    if ratio.numerator == ratio.denominator:
        return x
    return signal.resample_poly(x, ratio.numerator, ratio.denominator)


# ---------------------------------------------------------------------------
# Differential front end
# ---------------------------------------------------------------------------
def differential_streams(x: np.ndarray, sps: int = C.DEFAULT_SPS):
    """Return ``(z, soft, amp)`` arrays for each symbol-timing phase.

    ``z[p][s]`` is the complex one-symbol differential metric for symbol
    ``s`` at timing phase ``p``.  ``soft[p][s] = imag(z)`` (positive means
    bit 0) and ``amp[p][s] = abs(z)``.
    """
    x = np.asarray(x, dtype=np.complex128)
    y = x[sps:] * np.conj(x[:-sps])
    zs, softs, amps = [], [], []
    for p in range(sps):
        n = (len(y) - p) // sps
        if n <= 0:
            z = np.zeros(0, dtype=np.complex128)
        else:
            z = y[p:p + n * sps].reshape(n, sps).sum(axis=1)
        zs.append(z)
        softs.append(np.imag(z))
        amps.append(np.abs(z))
    return zs, softs, amps


def _run_cumsum(a: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(a)])


def _window_sum(a: np.ndarray, n: int) -> np.ndarray:
    c = _run_cumsum(a)
    return c[n:] - c[:-n]


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------
@dataclass
class _Hit:
    corr: float
    phase: int
    index: int
    tsc: Optional[int]
    kind: str = "normal"


def _nms(hits: List[_Hit], min_dist: int = 400) -> List[_Hit]:
    hits = sorted(hits, key=lambda h: h.corr, reverse=True)
    kept: List[_Hit] = []
    for h in hits:
        if all(abs(h.index - k.index) >= min_dist for k in kept):
            kept.append(h)
    kept.sort(key=lambda h: h.index)
    return kept


def find_normal_bursts(softs, amps, threshold: float = 0.55,
                       min_dist: int = 400,
                       tsc_filter: Optional[Iterable[int]] = None) -> List[_Hit]:
    """Correlate all training sequences against all timing phases."""
    hits: List[_Hit] = []
    allowed = list(range(9)) if tsc_filter is None else list(tsc_filter)
    ones = None
    for p, (soft, amp) in enumerate(zip(softs, amps)):
        if len(soft) < 30:
            continue
        if ones is None:
            ones = np.ones(25)
        for t in allowed:
            tmpl = C.TSC_DIFF_TEMPLATES[t]
            num = np.correlate(soft, tmpl, mode="valid")
            # Cosine-like normalisation: robust to the amplitude ripple
            # produced by GMSK's inter-symbol interference.
            energy = np.convolve(soft * soft, np.ones(len(tmpl)),
                                 mode="valid")
            corr = num / (np.sqrt(np.maximum(energy, 0.0) * len(tmpl)) + 1e-12)
            idx = np.flatnonzero(corr >= threshold)
            if len(idx) == 0:
                continue
            # local maxima only, to keep the candidate list small
            local = idx[(idx > 0) & (idx < len(corr) - 1)]
            local = local[(corr[local] >= corr[local - 1]) &
                          (corr[local] >= corr[local + 1])]
            for i in local:
                hits.append(_Hit(float(corr[i]), p, int(i), t))
    return _nms(hits, min_dist=min_dist)


def find_sch_bursts(softs, amps, threshold: float = 0.45,
                    min_dist: int = 400) -> List[_Hit]:
    """Correlate the 64-bit SCH sync word."""
    hits: List[_Hit] = []
    tmpl = C.SCH_SYNC_DIFF
    for p, (soft, amp) in enumerate(zip(softs, amps)):
        if len(soft) < len(tmpl) + 2:
            continue
        num = np.correlate(soft, tmpl, mode="valid")
        energy = np.convolve(soft * soft, np.ones(len(tmpl)), mode="valid")
        corr = num / (np.sqrt(np.maximum(energy, 0.0) * len(tmpl)) + 1e-12)
        idx = np.flatnonzero(corr >= threshold)
        local = idx[(idx > 0) & (idx < len(corr) - 1)]
        local = local[(corr[local] >= corr[local - 1]) &
                      (corr[local] >= corr[local + 1])]
        for i in local:
            hits.append(_Hit(float(corr[i]), p, int(i), None, "sch"))
    return _nms(hits, min_dist=min_dist)


def find_access_bursts(softs, amps, threshold: float = 0.45,
                       min_dist: int = 400) -> List[_Hit]:
    """Correlate the 41-bit RACH sync word."""
    hits: List[_Hit] = []
    tmpl = C.RACH_SYNC_DIFF
    for p, (soft, amp) in enumerate(zip(softs, amps)):
        if len(soft) < len(tmpl) + 2:
            continue
        num = np.correlate(soft, tmpl, mode="valid")
        energy = np.convolve(soft * soft, np.ones(len(tmpl)), mode="valid")
        corr = num / (np.sqrt(np.maximum(energy, 0.0) * len(tmpl)) + 1e-12)
        idx = np.flatnonzero(corr >= threshold)
        local = idx[(idx > 0) & (idx < len(corr) - 1)]
        local = local[(corr[local] >= corr[local - 1]) &
                      (corr[local] >= corr[local + 1])]
        for i in local:
            hits.append(_Hit(float(corr[i]), p, int(i), None, "access"))
    return _nms(hits, min_dist=min_dist)


def find_fcch_bursts(zs, amps, threshold: float = 0.88,
                     min_dist: int = 400) -> List[_Hit]:
    """Find frequency-correction bursts by their constant differential phase."""
    hits: List[_Hit] = []
    n = 140
    for p, (z, amp) in enumerate(zip(zs, amps)):
        if len(z) < n + 2:
            continue
        sum_z = _window_sum(z, n)
        sum_a = _window_sum(amp, n)
        coh = np.abs(sum_z) / (sum_a + 1e-12)
        idx = np.flatnonzero(coh >= threshold)
        if len(idx) == 0:
            continue
        local = idx[(idx > 0) & (idx < len(coh) - 1)]
        local = local[(coh[local] >= coh[local - 1]) &
                      (coh[local] >= coh[local + 1])]
        for i in local:
            hits.append(_Hit(float(coh[i]), p, int(i), None, "fcch"))
    return _nms(hits, min_dist=min_dist)


# ---------------------------------------------------------------------------
# Burst extraction
# ---------------------------------------------------------------------------
def _bits_from_differential(soft148: np.ndarray) -> np.ndarray:
    """Convert one-symbol differential metrics to absolute burst bits."""
    soft148 = np.asarray(soft148, dtype=np.float64)
    flips = (soft148[1:] < 0).astype(np.int8)
    bits = np.zeros(len(soft148), dtype=np.int8)
    np.bitwise_xor.accumulate(flips, out=bits[1:])
    return bits


def absolute_soft(diff_soft148: np.ndarray) -> np.ndarray:
    """Convert one-symbol differential metrics to absolute-bit soft values.

    The demodulator produces a metric per symbol *transition* (positive =
    the bit is unchanged, negative = the bit flipped).  The channel codecs,
    however, expect soft values for the absolute coded bits.  GSM bursts
    start with tail bits that are zero, so the absolute bit sequence is the
    cumulative XOR of the transition signs.  The reliability of an absolute
    bit is limited by the weakest transition leading to it, which is
    approximated here by a running minimum of the transition magnitude.
    """
    diff = np.asarray(diff_soft148, dtype=np.float64).ravel()
    if len(diff) == 0:
        return diff.copy()
    # sign of the absolute bit: bit 0 is a zero tail bit, so start at +1
    signs = np.where(diff[1:] >= 0, 1.0, -1.0)
    absolute_sign = np.concatenate([[1.0], np.cumprod(signs)])
    magnitude = np.sqrt(np.abs(diff))
    # A weak transition makes the following bits less reliable, so carry a
    # decaying confidence forward.
    reliability = np.empty_like(magnitude)
    confidence = magnitude[0]
    for k in range(len(magnitude)):
        if k == 0:
            confidence = magnitude[k]
        elif signs[k - 1] < 0:
            # a flip resets the accumulated sign chain
            confidence = magnitude[k]
        else:
            confidence = min(confidence, magnitude[k])
        reliability[k] = confidence
    return absolute_sign * reliability


def _tsc_errors(bits, tsc: int) -> int:
    if tsc is None:
        return 999
    return int(np.sum(bits[C.NORMAL_TSC] != C.TRAINING_SEQUENCES[tsc]))


def _polarity_correct(soft148: np.ndarray, tsc: Optional[int] = None,
                      sync: Optional[str] = None):
    """Return ``(soft, bits, inverted)`` choosing the best polarity."""
    # Differential encoding means that simply complementing the decoded
    # bits is *not* equivalent to negating the soft metrics: negating flips
    # every transition, which changes the cumulative-XOR result in an
    # alternating pattern.  Recover the bits afresh for each hypothesis.
    candidates = []
    for sign, inverted in ((1.0, False), (-1.0, True)):
        soft = sign * soft148
        bits = _bits_from_differential(soft)
        candidates.append((bits, soft, inverted))
    if tsc is not None:
        best = min(candidates, key=lambda c: _tsc_errors(c[0], tsc))
    elif sync == "sch":
        best = min(candidates, key=lambda c: int(np.sum(
            c[0][C.SCH_SYNC] != C.SCH_SYNC_BITS)))
    elif sync == "access":
        best = min(candidates, key=lambda c: int(np.sum(
            c[0][C.ACCESS_SYNC] != C.RACH_SYNC_BITS)))
    else:
        best = candidates[0]
    return best[1], best[0], best[2]


def _residual_phase(soft_complex: np.ndarray, template: np.ndarray) -> float:
    """Estimate residual carrier phase per symbol from a known template."""
    n = min(len(soft_complex), len(template))
    if n < 5:
        return 0.0
    v = np.mean(soft_complex[:n] * template[:n])
    if abs(v) < 1e-12:
        return 0.0
    theta = np.angle(v) - np.pi / 2.0
    # keep only small corrections
    while theta > np.pi:
        theta -= 2 * np.pi
    while theta < -np.pi:
        theta += 2 * np.pi
    return float(theta) if abs(theta) < 0.7 else 0.0


def extract_burst(z_stream: np.ndarray, start: int, phase: int,
                  tsc: Optional[int] = None, sync: Optional[str] = None,
                  freq_refine: bool = True,
                  sps: int = C.DEFAULT_SPS) -> Optional[Burst]:
    """Extract and refine a single burst."""
    start = int(start)
    if start < 0 or start + C.BURST_BITS > len(z_stream):
        return None
    z = z_stream[start:start + C.BURST_BITS].copy()

    # Residual frequency correction using the known midamble.
    if freq_refine:
        if tsc is not None and tsc < len(C.TRAINING_SEQUENCES):
            # TSC differential bits start at burst bit 62.
            theta = _residual_phase(z[62:87], C.TSC_DIFF_TEMPLATES[tsc])
            if theta:
                z = z * np.exp(-1j * theta)
        elif sync == "sch":
            theta = _residual_phase(z[43:106], C.SCH_SYNC_DIFF)
            if theta:
                z = z * np.exp(-1j * theta)
        elif sync == "access":
            theta = _residual_phase(z[9:49], C.RACH_SYNC_DIFF)
            if theta:
                z = z * np.exp(-1j * theta)

    soft = np.imag(z)
    soft, bits, inverted = _polarity_correct(soft, tsc=tsc, sync=sync)
    kind, best_tsc, best_err, extra = classify_burst(bits)
    if inverted:
        extra["inverted"] = True
    return Burst(
        start=start,
        bits=bits,
        soft=absolute_soft(soft),
        diff_soft=soft,
        tsc=best_tsc,
        tsc_errors=best_err,
        kind=kind,
        correlation=0.0,
        amplitude=float(np.mean(np.abs(soft))),
        extra=extra,
        phase=int(phase),
        sample_start=float(start * sps + phase),
    )


def _refine_and_extract(z_streams, hit: _Hit,
                        sps: int = C.DEFAULT_SPS) -> Optional[Burst]:
    """Search a small neighbourhood of a detection for the cleanest burst."""
    best: Optional[Burst] = None
    best_key = None
    # The correlation index points at differential element 1 of the known
    # sequence.  Convert that to a burst start and try neighbouring phases
    # and sample offsets.
    if hit.kind == "normal":
        base = hit.index - 62
        tsc = hit.tsc
        sync = None
    elif hit.kind == "sch":
        base = hit.index - 43
        tsc = None
        sync = "sch"
    elif hit.kind == "access":
        base = hit.index - 9
        tsc = None
        sync = "access"
    else:
        base = hit.index - 3
        tsc = None
        sync = None

    for p in range(len(z_streams)):
        zs = z_streams[p]
        for delta in (-2, -1, 0, 1, 2):
            b = extract_burst(zs, base + delta, p, tsc=tsc, sync=sync, sps=sps)
            if b is None:
                continue
            if hit.kind == "normal":
                key = (b.tsc_errors, -abs(hit.corr))
            elif hit.kind == "sch":
                key = (int(np.sum(b.bits[C.SCH_SYNC] != C.SCH_SYNC_BITS)),
                       -abs(hit.corr))
            elif hit.kind == "access":
                key = (int(np.sum(b.bits[C.ACCESS_SYNC] != C.RACH_SYNC_BITS)),
                       -abs(hit.corr))
            else:
                key = (0, -abs(hit.corr))
            if best_key is None or key < best_key:
                best_key = key
                best = b
    if best is not None:
        best.correlation = hit.corr
    return best


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
@dataclass
class DemodResult:
    bursts: List[Burst]
    offset: float
    fs: float
    sps: int
    samples: np.ndarray  #: channelised baseband (4 sps by default)


def demodulate(iq: np.ndarray, fs: float, offset: Optional[float] = None,
               sps: int = C.DEFAULT_SPS, cutoff: float = 150e3,
               tsc_filter: Optional[Sequence[int]] = None,
               threshold: float = 0.55,
               verbose: bool = False) -> DemodResult:
    """Demodulate and detect all bursts in an IQ vector."""
    if offset is None:
        offset = estimate_carrier_offset(iq, fs)
    if verbose:
        print(f"[demod] fs={fs:.0f} offset={offset:.0f} Hz sps={sps}")
    x = channelize(iq, fs, offset=offset, sps=sps, cutoff=cutoff)
    zs, softs, amps = differential_streams(x, sps=sps)

    hits: List[_Hit] = []
    # Run non-maximum suppression per burst type.  A global NMS lets a
    # spurious SCH/access hit displace a genuine normal-burst detection at
    # the same position; verification below then discards it.
    hits.extend(find_normal_bursts(softs, amps, threshold=threshold,
                                   tsc_filter=tsc_filter))
    hits.extend(find_sch_bursts(softs, amps, threshold=max(0.45, threshold)))
    hits.extend(find_access_bursts(softs, amps, threshold=max(0.45, threshold)))
    hits.extend(find_fcch_bursts(zs, amps))
    if verbose:
        counts = {}
        for h in hits:
            counts[h.kind] = counts.get(h.kind, 0) + 1
        print(f"[demod] detections: {counts}")

    bursts: List[Burst] = []
    for h in hits:
        b = _refine_and_extract(zs, h, sps=sps)
        if b is None:
            continue
        # Verify the hit against the sync word that produced it.  With a
        # low detection threshold the SCH/access correlators also fire on
        # ordinary normal bursts; accepting those would inject bursts at
        # the wrong slot offsets.
        if h.kind == "normal":
            if b.kind == "dummy":
                pass
            elif b.kind == "normal" and b.tsc_errors <= 3:
                pass
            elif b.kind == "sch" and int(np.sum(
                    b.bits[C.SCH_SYNC] != C.SCH_SYNC_BITS)) <= 8:
                pass
            else:
                continue
        elif h.kind == "sch":
            if int(np.sum(b.bits[C.SCH_SYNC] != C.SCH_SYNC_BITS)) > 8:
                continue
        elif h.kind == "access":
            if int(np.sum(b.bits[C.ACCESS_SYNC] != C.RACH_SYNC_BITS)) > 6:
                continue
        # FCCH has no data payload; keep it for frequency information.
        if h.kind == "fcch" and b.kind not in ("fcch", "unknown"):
            b.kind = "fcch"
        bursts.append(b)

    # Deduplicate bursts extracted from overlapping detections.  Prefer a
    # validated normal burst over an SCH/access/FCCH hypothesis derived
    # from the same physical burst.
    priority = {"normal": 0, "dummy": 0, "sch": 1, "access": 2,
                "fcch": 3, "unknown": 4}
    bursts.sort(key=lambda b: b.start)
    dedup: List[Burst] = []
    for b in bursts:
        if dedup and abs(b.start - dedup[-1].start) < 40:
            old = dedup[-1]
            if (priority.get(b.kind, 4), -b.correlation) < \
                    (priority.get(old.kind, 4), -old.correlation):
                dedup[-1] = b
        else:
            dedup.append(b)
    return DemodResult(bursts=dedup, offset=float(offset), fs=fs,
                       sps=sps, samples=x)

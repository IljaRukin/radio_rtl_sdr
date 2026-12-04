"""Command-line interface for the GSM decoder.

Examples
--------
Decode a raw complex64 capture that is already centred on the channel::

    python -m gsm.gsmdec.cli --file capture.iq --sample-rate 2048000

Decode an interleaved int16 capture and emit JSON::

    python -m gsm.gsmdec.cli --file capture.iq --dtype int16 --json

Capture two seconds from the RTL-SDR and decode them::

    python -m gsm.gsmdec.cli --live --center-freq 944e6 --gain 28
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional, Sequence

import numpy as np

from . import constants as C
from .demod import estimate_carrier_offset, load_iq
from .receiver import decode_iq


def _int_list(value: str) -> List[int]:
    out: List[int] = []
    for part in value.replace(",", " ").split():
        out.append(int(part, 0))
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m gsm.gsmdec.cli",
        description="Decode GSM bursts, xCCH/SCH/RACH/TCH-F and LAPDm/RR "
                    "messages from raw IQ.",
    )
    src = ap.add_argument_group("input")
    src.add_argument("--file", help="raw IQ file")
    src.add_argument("--dtype", default="complex64",
                     choices=["complex64", "complex128", "int16"],
                     help="raw sample format (int16 = interleaved I/Q)")
    src.add_argument("--live", action="store_true",
                     help="capture from an RTL-SDR instead of --file")
    src.add_argument("--center-freq", type=float, default=944.0e6,
                     help="RTL-SDR centre frequency in Hz (default 944e6)")
    src.add_argument("--gain", default="28",
                     help="RTL-SDR gain in dB or 'auto' (default 28)")
    src.add_argument("--ppm", type=float, default=None,
                     help="RTL-SDR frequency correction in ppm")
    src.add_argument("--seconds", type=float, default=2.0,
                     help="live capture length in seconds (default 2)")

    dec = ap.add_argument_group("decoding")
    dec.add_argument("--sample-rate", type=float, default=2.0e6,
                     help="sample rate in Hz (default 2e6)")
    dec.add_argument("--offset", type=float, default=None,
                     help="carrier offset in Hz; default 0 for centred "
                          "captures (use --auto-offset to estimate)")
    dec.add_argument("--auto-offset", action="store_true",
                     help="estimate the carrier offset with a spectral peak")
    dec.add_argument("--tsc", type=_int_list, default=None,
                     help="restrict to training-sequence codes, e.g. 3,7")
    dec.add_argument("--slot", type=int, default=None,
                     help="only print messages from this slot index")
    dec.add_argument("--sps", type=int, default=C.DEFAULT_SPS,
                     help="decoder samples per symbol (default 4)")
    dec.add_argument("--cutoff", type=float, default=150e3,
                     help="channel filter cut-off in Hz (default 150e3)")
    dec.add_argument("--threshold", type=float, default=0.55,
                     help="burst detection threshold (default 0.55)")
    dec.add_argument("--bsic", type=int, default=None,
                     help="known BSIC (0..63) for RACH decoding")
    dec.add_argument("--no-tch", action="store_true",
                     help="do not attempt TCH/F decoding")
    dec.add_argument("--verbose", action="store_true",
                     help="print demodulator progress on stderr")

    out = ap.add_argument_group("output")
    out.add_argument("--json", action="store_true",
                     help="emit JSON on stdout instead of text")
    out.add_argument("--max-messages", type=int, default=None,
                     help="stop after this many printed messages")
    return ap


def _capture_live(args) -> np.ndarray:
    try:
        from rtlsdr.rtlsdr import RtlSdr
    except Exception as exc:  # pragma: no cover - depends on optional driver
        raise SystemExit(f"RTL-SDR support is unavailable: {exc}")

    sdr = RtlSdr()
    try:
        sdr.sample_rate = float(args.sample_rate)
        sdr.center_freq = float(args.center_freq)
        if args.ppm is not None:
            sdr.freq_correction = int(args.ppm)
        if str(args.gain).lower() == "auto":
            sdr.gain = "auto"
        else:
            sdr.gain = float(args.gain)
        n = int(round(float(args.sample_rate) * float(args.seconds)))
        if args.verbose:
            print(f"[live] {n} samples at {args.center_freq/1e6:.4f} MHz",
                  file=sys.stderr)
        x = sdr.read_samples(n)
    finally:
        try:
            sdr.close()
        except Exception:
            pass
    return np.asarray(x, dtype=np.complex64).astype(np.complex128)


def _filter_messages(messages, slot: Optional[int], tsc: Optional[Sequence[int]]):
    out = list(messages)
    if slot is not None:
        out = [m for m in out if m.slot == slot]
    if tsc:
        allowed = set(tsc)
        out = [m for m in out if m.tsc in allowed]
    return out


def _result_dict(result, messages) -> dict:
    return {
        "offset_hz": result.offset,
        "sample_rate": result.fs,
        "sps": result.sps,
        "bsic": result.bsic,
        "frame_offset": result.frame_offset,
        "stats": result.stats,
        "messages": [m.as_dict() for m in messages],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if not args.live and not args.file:
        print("error: --file is required unless --live is used",
              file=sys.stderr)
        return 2

    if args.live:
        iq = _capture_live(args)
        fs = float(args.sample_rate)
        offset = 0.0 if args.offset is None else float(args.offset)
    else:
        try:
            iq = load_iq(args.file, args.dtype)
        except OSError as exc:
            print(f"error: cannot read {args.file}: {exc}", file=sys.stderr)
            return 1
        fs = float(args.sample_rate)
        if args.offset is not None:
            offset = float(args.offset)
        elif args.auto_offset:
            offset = float(estimate_carrier_offset(iq, fs))
        else:
            offset = 0.0

    result = decode_iq(
        iq, fs=fs, offset=offset, sps=args.sps, cutoff=args.cutoff,
        tsc_filter=args.tsc, threshold=args.threshold, bsic=args.bsic,
        decode_tch=not args.no_tch, verbose=args.verbose,
    )

    messages = _filter_messages(result.messages, args.slot, args.tsc)
    if args.max_messages is not None:
        messages = messages[:args.max_messages]

    if args.json:
        print(json.dumps(_result_dict(result, messages), indent=2))
        return 0

    print(f"offset {result.offset/1e3:.3f} kHz  fs {result.fs/1e6:.3f} Msps  "
          f"sps {result.sps}")
    print(f"BSIC {result.bsic}  frame_offset {result.frame_offset}")
    st = result.stats
    print("bursts {bursts}  normal {normal}  dummy {dummy}  sch {sch}  "
          "fcch {fcch}  access {access}".format(
              bursts=st.get("bursts", 0),
              normal=st.get("burst_kinds", {}).get("normal", 0),
              dummy=st.get("burst_kinds", {}).get("dummy", 0),
              sch=st.get("burst_kinds", {}).get("sch", 0),
              fcch=st.get("burst_kinds", {}).get("fcch", 0),
              access=st.get("burst_kinds", {}).get("access", 0)))
    print(f"SCH {st.get('sch_decoded', 0)}/{st.get('sch_candidates', 0)}  "
          f"RACH {st.get('rach_decoded', 0)}/{st.get('rach_candidates', 0)}  "
          f"xCCH {st.get('xcch_blocks', 0)} "
          f"(erasure {st.get('xcch_erasure_blocks', 0)}, "
          f"CRC fail {st.get('xcch_crc_failures', 0)})  "
          f"TCH/F {st.get('tch_blocks', 0)}")
    print()
    for m in messages:
        print(m.description)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

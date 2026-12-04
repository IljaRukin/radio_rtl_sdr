"""Continuous live GSM decoder for an RTL-SDR.

This is the streaming counterpart of ``radio/radio.py``: the dongle is opened
once and read with a single ``sdr.stream()`` session in a background thread,
while the main thread decodes the most recent chunk of IQ and prints new
messages.

Decoding one GSM window is slower than real time on a typical laptop
(roughly 2-3x), so the decoder samples the live stream rather than processing
every sample.  Capture never stops, so what you see is always current;
``--window`` controls how much signal each update covers.  A one second
window decodes much more reliably than half a second, at the cost of slower
updates.

Examples
--------
Run from the repository root::

    python gsm/live_gsm.py

    # only the BCCH timeslot, 20 seconds then exit
    python gsm/live_gsm.py --slot 0 --duration 20

    # shorter windows: more frequent, less reliable updates
    python gsm/live_gsm.py --window 0.5

    # lock the training sequence explicitly (faster updates)
    python gsm/live_gsm.py --tsc 7

Press Ctrl+C to stop.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import threading
import time
from collections import Counter, OrderedDict, deque
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

# Allow running as ``python gsm/live_gsm.py`` from the repository root.
# The script's own directory contains the legacy ``gsm/gsm.py`` module, which
# would shadow the ``gsm`` package, so remove it before importing the decoder.
HERE = str(Path(__file__).resolve().parent)
ROOT = str(Path(__file__).resolve().parents[1])
if HERE != ROOT and HERE in sys.path:
    sys.path.remove(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gsm.gsmdec import constants as C  # noqa: E402
from gsm.gsmdec.demod import estimate_carrier_offset  # noqa: E402
from gsm.gsmdec.receiver import DecodedMessage, decode_iq  # noqa: E402


# ---------------------------------------------------------------------------
# Background capture
# ---------------------------------------------------------------------------
class LiveCapture:
    """Stream the RTL-SDR continuously into a small rolling buffer.

    This uses a single ``sdr.stream()`` session, exactly like
    ``radio/radio.py``.  Calling ``read_samples()`` in a loop instead would
    let the tuner run dry between calls and silently drop time, which shows
    up in the decoder as bursts that move from one timeslot to another.
    """

    def __init__(self, sdr, fs: float, chunk_seconds: float = 0.0625,
                 keep_seconds: float = 4.0):
        self.sdr = sdr
        self.fs = float(fs)
        # librtlsdr is happiest with buffer sizes that are a multiple of
        # 256 samples (512 bytes).
        chunk = int(round(self.fs * chunk_seconds / 256.0)) * 256
        self.chunk = max(4096, chunk)
        self.chunks: deque = deque(maxlen=max(
            8, int(keep_seconds / max(chunk_seconds, 0.01)) + 2))
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.samples = 0
        self.started_at = time.time()
        self.error: Optional[BaseException] = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def start(self) -> None:
        self.started_at = time.time()
        self.thread.start()

    # -- capture thread ---------------------------------------------------
    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._stream())
        except Exception as exc:  # pragma: no cover - hardware dependent
            self.error = exc
            self.stop_event.set()
        finally:
            try:
                loop.run_until_complete(loop.shutdown_asyncgens())
            except Exception:
                pass
            loop.close()
            self._loop = None

    async def _stream(self) -> None:
        mark = getattr(self.sdr, "mark_streamed", None)
        if mark is not None:
            mark()
        stream = self.sdr.stream(num_samples_or_bytes=self.chunk,
                                 format="samples", loop=self._loop)
        try:
            while not self.stop_event.is_set():
                try:
                    samples = await asyncio.wait_for(stream.__anext__(),
                                                     timeout=0.25)
                except asyncio.TimeoutError:
                    continue
                except StopAsyncIteration:
                    break
                if self.stop_event.is_set():
                    break
                x = np.asarray(samples, dtype=np.complex64)
                if x.size == 0:
                    continue
                with self.lock:
                    self.chunks.append(x)
                    self.samples += x.size
        finally:
            # Stop the librtlsdr read.  Calling ``sdr.stop()`` here can spin
            # forever when the callback queue is still full, so cancel the
            # read directly and reap the reader task ourselves.
            future = getattr(stream, "executor_task", None)
            try:
                self.sdr.cancel_read_async()
            except Exception:
                pass
            stopped = future is None
            if future is not None:
                try:
                    await asyncio.wait_for(asyncio.shield(future), 2.0)
                    stopped = True
                except asyncio.TimeoutError:
                    stopped = False
                except Exception:
                    # A cancelled async read ends with LibUSBError; that is
                    # the expected way for the reader loop to finish.
                    stopped = True
            if not stopped:  # pragma: no cover - very unusual
                self.error = RuntimeError("RTL-SDR reader did not stop")

    def available(self) -> int:
        with self.lock:
            return sum(len(c) for c in self.chunks)

    def rate(self) -> float:
        """Average sample rate received since :meth:`start`, in samples/s."""
        elapsed = time.time() - self.started_at
        if elapsed <= 0:
            return 0.0
        with self.lock:
            return self.samples / elapsed

    def wait_for(self, n: int, timeout: float = 5.0) -> bool:
        deadline = time.time() + timeout
        while self.available() < n:
            if self.stop_event.is_set() or self.error is not None:
                return False
            if time.time() >= deadline:
                return False
            time.sleep(0.02)
        return True

    def snapshot(self, n: int) -> Optional[np.ndarray]:
        with self.lock:
            parts = list(self.chunks)
        if not parts:
            return None
        x = np.concatenate(parts)
        if len(x) < n:
            return None
        return x[-n:]

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=3.0)


# ---------------------------------------------------------------------------
# Message de-duplication
# ---------------------------------------------------------------------------
def _timeslot(msg: DecodedMessage) -> int:
    """Physical timeslot (0 = BCCH) of a decoded message.

    The receiver numbers timeslots from the start of the decoded window, so
    the same physical timeslot can appear under a different number in the
    next window.  For xCCH blocks the receiver also records the offset from
    the BCCH carrier timeslot, which is stable across windows.
    """
    ts = msg.flags.get("timeslot")
    if ts is not None and msg.channel == "xCCH":
        return int(ts)
    if msg.channel == "SCH":
        return 0
    return int(msg.slot)


# ---------------------------------------------------------------------------
# Fixed-width output table
# ---------------------------------------------------------------------------
#: ``(heading, width, alignment)`` for every column of the live table.
TABLE_COLUMNS = (
    ("slot", 4, "right"),
    ("fn", 9, "right"),
    ("tsc", 3, "right"),
    ("chan", 5, "left"),
    ("block", 7, "left"),
    ("message", 28, "left"),
    ("info", 46, "left"),
)

TABLE_GAP = "  "


def _fit(value, width: int, align: str) -> str:
    """Pad or truncate one cell so every row keeps the same column width."""
    text = "" if value is None else str(value)
    if len(text) > width:
        text = text[:max(0, width - 3)] + "..." if width > 3 else text[:width]
    return text.rjust(width) if align == "right" else text.ljust(width)


def table_header() -> str:
    return TABLE_GAP.join(_fit(name, width, align)
                          for name, width, align in TABLE_COLUMNS)


def table_batch(rows: Sequence[str], header_pending: bool) -> List[str]:
    """Lines for one batch of rows, repeating the heading when it scrolled away.

    Any stderr diagnostic printed since the previous batch pushes the heading
    out of view, so the heading is printed again above the next rows.
    """
    if not rows:
        return []
    return ([table_header()] if header_pending else []) + list(rows)


def _lapdm_info(msg: DecodedMessage) -> str:
    lap = msg.lapdm
    if lap is None:
        return ""
    parts: List[str] = []
    if lap.format:
        parts.append(lap.format)
    if lap.sapi is not None:
        parts.append(f"SAPI={lap.sapi}")
    if lap.format == "SACCH":
        parts.append(f"power={lap.l1_power} TA={lap.l1_timing_advance}")
    if "mcc" in lap.fields:
        parts.append(f"MCC={lap.fields['mcc']} MNC={lap.fields['mnc']} "
                     f"LAC={int(lap.fields['lac']):#06x}")
    if "cell_id" in lap.fields:
        parts.append(f"CID={int(lap.fields['cell_id']):#06x}")
    for ident in lap.fields.get("identities", []):
        if "tmsi_hex" in ident:
            parts.append(f"TMSI={ident['tmsi_hex']}")
        elif "imsi" in ident:
            parts.append(f"IMSI={ident['imsi']}")
        elif ident.get("type"):
            parts.append(str(ident["type"]))
    if lap.warning:
        parts.append(f"[{lap.warning}]")
    if lap.payload:
        parts.append(lap.payload.hex())
    return " ".join(parts)


def table_row(msg: DecodedMessage) -> str:
    """One table row; fields the message does not carry stay empty."""
    cells = {
        "slot": _timeslot(msg),
        "fn": "" if msg.frame_number is None else msg.frame_number,
        "tsc": "" if msg.tsc is None else msg.tsc,
        "chan": msg.channel,
        "block": "",
        "message": "",
        "info": "",
    }

    if msg.channel == "SCH" and msg.sch is not None:
        sch = msg.sch
        cells["message"] = "SCH"
        cells["info"] = (f"BSIC={sch.bsic} NCC={sch.ncc} BCC={sch.bcc} "
                         f"T1={sch.t1} T2={sch.t2} T3={sch.t3}")
    elif msg.channel == "RACH" and msg.rach is not None:
        rach = msg.rach
        cells["message"] = "RACH"
        cells["info"] = (f"RA={rach.ra:#04x} BSIC={rach.bsic} "
                         f"q={msg.quality:.2f}")
    elif msg.channel == "TCH/F":
        cells["message"] = "TCH/F"
        parts = [f"crc={'ok' if msg.crc_ok else 'bad'}",
                 f"q={msg.quality:.2f}"]
        if msg.tch is not None:
            parts.append(f"speech={msg.tch.speech_bits.tobytes().hex()}")
        cells["info"] = " ".join(parts)
    else:
        cells["block"] = str(msg.flags.get("block_kind", "") or "")
        lap = msg.lapdm
        if lap is not None:
            if lap.message_name:
                cells["message"] = lap.message_name
            elif lap.idle:
                cells["message"] = (f"{lap.format} idle"
                                    if lap.format else "idle")
        cells["info"] = _lapdm_info(msg)

    return TABLE_GAP.join(_fit(cells.get(name, ""), width, align)
                          for name, width, align in TABLE_COLUMNS)


def _message_key(msg: DecodedMessage):
    if msg.channel == "SCH":
        return ("SCH", msg.frame_number)
    if msg.channel == "RACH":
        return ("RACH", msg.frame_number,
                None if msg.rach is None else msg.rach.ra)
    if msg.channel == "TCH/F":
        payload = b""
        if msg.tch is not None:
            payload = msg.tch.speech_bits.tobytes()
        return ("TCH/F", _timeslot(msg), msg.frame_number, payload)
    raw = b""
    if msg.lapdm is not None:
        raw = msg.lapdm.raw
    return ("xCCH", _timeslot(msg), msg.frame_number, raw)


def _new_messages(messages: Sequence[DecodedMessage],
                  seen: "OrderedDict[tuple, None]",
                  show_sch: bool,
                  max_seen: int = 4000) -> List[DecodedMessage]:
    out: List[DecodedMessage] = []
    for msg in messages:
        if msg.channel == "SCH" and not show_sch:
            continue
        key = _message_key(msg)
        if key in seen:
            continue
        seen[key] = None
        out.append(msg)
    while len(seen) > max_seen:
        seen.popitem(last=False)
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python gsm/live_gsm.py",
        description="Continuously decode GSM from an RTL-SDR.",
    )
    ap.add_argument("--center-freq", type=float, default=944.0e6,
                    help="centre frequency in Hz (default 944e6, ARFCN 45)")
    ap.add_argument("--sample-rate", type=float, default=2.048e6,
                    help="RTL-SDR sample rate in Hz (default 2.048e6)")
    ap.add_argument("--gain", default="28",
                    help="RTL-SDR gain in dB or 'auto' (default 28)")
    ap.add_argument("--ppm", type=float, default=None,
                    help="RTL-SDR frequency correction in ppm")
    ap.add_argument("--bandwidth", type=float, default=None,
                    help="optional RTL-SDR tuner bandwidth in Hz")
    ap.add_argument("--offset", type=float, default=0.0,
                    help="receiver carrier offset in Hz (default 0)")
    ap.add_argument("--auto-offset", action="store_true",
                    help="estimate the carrier offset from the first window")
    ap.add_argument("--window", type=float, default=1.0,
                    help="seconds of IQ decoded per update (default 1.0; "
                         "0.5 updates sooner but decodes less reliably)")
    ap.add_argument("--duration", type=float, default=0.0,
                    help="stop after N seconds (0 = run until Ctrl+C)")
    ap.add_argument("--tsc", default=None,
                    help="training sequences, e.g. 7 or 3,7; default auto-lock")
    ap.add_argument("--slot", type=int, default=None,
                    help="only print messages from this timeslot (0 = BCCH)")
    ap.add_argument("--cutoff", type=float, default=150e3,
                    help="channel filter cut-off in Hz (default 150e3)")
    ap.add_argument("--threshold", type=float, default=0.55,
                    help="burst detection threshold (default 0.55)")
    ap.add_argument("--no-tch", action="store_true",
                    help="do not attempt TCH/F decoding")
    ap.add_argument("--show-sch", action="store_true",
                    help="also print every decoded SCH burst")
    ap.add_argument("--quiet", action="store_true",
                    help="only print decoded messages, not per-window status")
    return ap


def _parse_tsc(value: Optional[str]) -> Optional[List[int]]:
    if value is None or str(value).lower() in ("", "auto"):
        return None
    return [int(part, 0) for part in str(value).replace(",", " ").split()]


def _open_sdr(args):
    try:
        from rtlsdr import RtlSdr  # asyncio-capable class, like radio/radio.py
    except Exception as exc:  # pragma: no cover - optional dependency
        raise SystemExit(f"RTL-SDR support is unavailable: {exc}")

    class StreamRtlSdr(RtlSdr):
        """RTL-SDR whose ``close`` is safe while an async read is running.

        pyrtlsdr closes the device from the reader thread when the async read
        is cancelled.  With the librtlsdr bundled in pyrtlsdrlib 0.0.7 that
        ``rtlsdr_close`` call crashes inside libusb and leaves the process
        stuck at exit, so defer closing until the reader has finished.
        """

        def __init__(self):
            # Set before opening the device: if open() fails, __del__ still
            # runs close() and must find the attribute.
            self._streamed = False
            super().__init__()

        def mark_streamed(self):
            self._streamed = True

        def close(self):
            # Never close the device once async streaming has started: the
            # USB handle is released when the process exits, which is safe,
            # while closing here crashes or hangs with pyrtlsdrlib 0.0.7.
            if self._streamed:
                return
            super().close()

    # The RTL-SDR can stay claimed for a moment after a previous process
    # exits, so retry instead of dying on a transient LIBUSB_ERROR_ACCESS.
    sdr = None
    last_error: Optional[BaseException] = None
    for _attempt in range(10):
        try:
            sdr = StreamRtlSdr()
            break
        except Exception as exc:  # pragma: no cover - hardware dependent
            last_error = exc
            time.sleep(0.5)
    if sdr is None:
        raise SystemExit(f"could not open the RTL-SDR: {last_error}")
    # More librtlsdr buffers keep the stream alive while the (single-threaded,
    # GIL-bound) decoder is busy.  The default of 15 buffers is under one
    # second at 2.048 Msps, which is not enough to ride out a 1 s decode.
    sdr.DEFAULT_ASYNC_BUF_NUMBER = 64
    sdr.sample_rate = float(args.sample_rate)
    sdr.center_freq = float(args.center_freq)
    if str(args.gain).lower() == "auto":
        sdr.gain = "auto"
    else:
        sdr.gain = float(args.gain)
    if args.ppm is not None:
        sdr.freq_correction = int(args.ppm)
    if args.bandwidth:
        sdr.bandwidth = float(args.bandwidth)
    time.sleep(0.3)
    return sdr


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.window <= 0:
        print("error: --window must be positive", file=sys.stderr)
        return 2

    # The first line of output is the table heading: everything below it is
    # data.  It is printed before the device is opened so that even a startup
    # error still appears under the labels.
    print(table_header(), flush=True)
    header_pending = False

    def note(text: str) -> None:
        """Diagnostics go to stderr; the next data block reprints the heading."""
        nonlocal header_pending
        header_pending = True
        print(text, file=sys.stderr)
        sys.stderr.flush()

    window_samples = int(round(args.sample_rate * args.window))
    tsc_filter = _parse_tsc(args.tsc)

    sdr = _open_sdr(args)
    capture = LiveCapture(sdr, args.sample_rate)
    capture.start()

    offset = float(args.offset)
    offset_estimated = not args.auto_offset
    seen: "OrderedDict[tuple, None]" = OrderedDict()
    started = time.time()
    updates = 0
    total_new = 0

    note(f"[live] {args.center_freq/1e6:.4f} MHz  fs {args.sample_rate/1e6:.3f} "
         f"Msps  gain {args.gain}  window {args.window:.2f}s")
    if tsc_filter is None:
        note("[live] auto-detecting the training sequence "
             "(first update is slower)")
    else:
        note(f"[live] TSC filter {tsc_filter}")

    try:
        if not capture.wait_for(window_samples):
            print("error: no samples received from the RTL-SDR", file=sys.stderr)
            return 1

        while True:
            if args.duration and time.time() - started >= args.duration:
                break
            if not capture.wait_for(window_samples):
                if capture.error is not None:
                    print(f"error: RTL-SDR read failed: {capture.error}",
                          file=sys.stderr)
                    return 1
                print("error: capture stalled", file=sys.stderr)
                return 1

            iq = capture.snapshot(window_samples)
            if iq is None:
                continue
            if not offset_estimated:
                offset = float(estimate_carrier_offset(iq, args.sample_rate))
                offset_estimated = True
                note(f"[live] offset estimate {offset/1e3:.1f} kHz")

            t0 = time.time()
            result = decode_iq(
                iq, fs=args.sample_rate, offset=offset,
                sps=C.DEFAULT_SPS, cutoff=args.cutoff,
                tsc_filter=tsc_filter, threshold=args.threshold,
                decode_tch=not args.no_tch,
            )
            decode_time = time.time() - t0

            # After the first pass, lock onto the strongest normal TSC.
            if tsc_filter is None:
                counts = Counter(b.tsc for b in result.bursts
                                 if b.kind == "normal" and b.tsc is not None)
                if counts:
                    tsc_filter = [counts.most_common(1)[0][0]]
                    note(f"[live] locked to TSC {tsc_filter[0]}; "
                         "use --tsc to override")

            messages = list(result.messages)
            if args.slot is not None:
                messages = [m for m in messages if _timeslot(m) == args.slot]
            new = _new_messages(messages, seen, show_sch=args.show_sch)

            updates += 1
            total_new += len(new)

            if new:
                # Repeat the heading above a batch whenever stderr output has
                # appeared since the previous one, so the labels stay in view.
                lines = table_batch([table_row(msg) for msg in new],
                                    header_pending)
                header_pending = False
                print("\n".join(lines))
                sys.stdout.flush()

            st = result.stats
            if not args.quiet:
                kinds = Counter(m.channel for m in new)
                added = " ".join(f"+{v} {k}" for k, v in sorted(kinds.items()))
                note(f"[live] #{updates} {args.window:.2f}s window: "
                     f"{st.get('bursts', 0)} bursts, "
                     f"BSIC {result.bsic}, "
                     f"SCH {st.get('sch_decoded', 0)}/{st.get('sch_candidates', 0)}, "
                     f"xCCH {st.get('xcch_blocks', 0)} "
                     f"(erasure {st.get('xcch_erasure_blocks', 0)}), "
                     f"RACH {st.get('rach_decoded', 0)}, "
                     f"TCH/F {st.get('tch_blocks', 0)}, "
                     f"rx {capture.rate()/1e6:.2f} Msps, "
                     f"decode {decode_time:.1f}s"
                     + (f" | new: {added}" if added else ""))

    except KeyboardInterrupt:
        print("\n[live] stopping", file=sys.stderr)
    finally:
        capture.stop()
        # A no-op once streaming has started (see StreamRtlSdr.close): the
        # USB handle is released when the process exits, which is the only
        # safe way to stop on this pyrtlsdr/librtlsdr combination.
        try:
            sdr.close()
        except Exception:
            pass

    print(f"[live] {updates} updates, {total_new} new messages, "
          f"{capture.samples/args.sample_rate:.1f}s captured", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

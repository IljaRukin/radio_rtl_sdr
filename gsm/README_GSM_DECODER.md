# GSM decoder

A compact GSM 900 downlink receiver written in Python with numpy and scipy.
It takes raw IQ (from an RTL-SDR or a file), finds the bursts on the air,
decodes the physical channels and parses the LAPDm/RR signalling.

The package lives in `gsm/gsmdec/`; the one-shot command-line entry point is
`python -m gsm.gsmdec.cli`, and `python gsm/live_gsm.py` streams
continuously from an RTL-SDR. Everything can also be used as a library.

```
IQ -> demod.py -> bursts.py -> receiver.py -> sch/rach/tch_f/coding -> lapdm.py
```

## Requirements

- Python 3.10+ (developed on 3.14)
- numpy, scipy
- pytest (for the tests only)
- pyrtlsdr + a working RTL-SDR driver bundle (live capture only;
  import is optional and lazy)

Run all commands from the repository root so that `gsm.gsmdec` is
importable, or set `PYTHONPATH`:

```powershell
$env:PYTHONPATH=(Get-Location).Path
```

## Quick start

### Decode a file

```powershell
# complex64 float I/Q, already centred on the GSM channel
python -m gsm.gsmdec.cli --file capture.iq --sample-rate 2048000

# interleaved int16 I/Q (rtl_sdr output), keep only the BCCH timeslot
python -m gsm.gsmdec.cli --file capture.iq --dtype int16 --slot 7

# JSON for scripting
python -m gsm.gsmdec.cli --file capture.iq --json > messages.json
```

If the capture is centred exactly on the ARFCN, leave the offset at the
default of 0 Hz. Use `--auto-offset` only for wideband captures where the
GSM channel is not at DC (the spectral-peak estimate can lock onto a
strong neighbouring carrier).

### Capture and decode live

```powershell
# 944.0 MHz is ARFCN 45 (GSM 900 downlink), 2 s is a good first capture
python -m gsm.gsmdec.cli --live --center-freq 944e6 --gain 28 --seconds 2
```

Typical settings for the RTL-SDR:

| Setting | Value | Why |
| --- | --- | --- |
| Sample rate | 2.048 Msps | covers the whole GSM channel with margin, decodes at 4 samples/symbol |
| Gain | 28 dB (or `auto`) | enough for the BCCH carrier without overload |
| Capture length | 1-2 s | longer USB reads overrun the RTL-SDR buffer and lose bursts |
| Centre frequency | ARFCN centre | `arfcn_to_freq()` in `constants.py` converts |
| PPM | usually 0 | the scheduler tolerates a small residual offset |

Long captures are *not* automatically better with a stock RTL-SDR: a 10 s
read in one `read_samples()` call lost most SCH bursts in testing. Capture
2 s at a time and repeat instead — or use the continuous decoder below,
which streams properly.

### Continuous live streaming

`gsm/live_gsm.py` is the streaming counterpart of `radio/radio.py`. It opens
the dongle once, reads it with a single `sdr.stream()` session in a
background thread, and decodes the most recent window over and over until
you press Ctrl+C:

```powershell
# from the repository root; 1 s windows decode best
python gsm/live_gsm.py

# only BCCH/CCCH and no TCH attempts, 30 seconds then exit
python gsm/live_gsm.py --slot 0 --no-tch --duration 30

# shorter windows update sooner but decode less reliably
python gsm/live_gsm.py --window 0.5

# only the decoded messages, no per-window status line
python gsm/live_gsm.py --quiet
```

Useful options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--window` | 1.0 s | IQ decoded per update; 0.5 s is faster, 1.0 s is more reliable |
| `--slot` | all | only print this physical timeslot (`0` = BCCH carrier timeslot) |
| `--tsc` | auto | lock the training sequence (`7`) instead of auto-detecting it |
| `--duration` | forever | stop after N seconds |
| `--show-sch` | off | also print every SCH burst |
| `--quiet` | off | only print decoded messages, no per-window status |
| `--no-tch` | off | skip TCH/F decoding (faster) |
| `--gain`, `--ppm`, `--bandwidth`, `--center-freq`, `--sample-rate` | as above | RTL-SDR settings |

Why one `sdr.stream()` instead of a loop of `read_samples()`: each separate
read starts and stops the USB transfer, and the tuner runs dry in between.
The lost time is invisible in the sample count but destroys the TDMA grid —
in testing, bursts drifted across several timeslots and
`frame_number - frame_index` moved by four frames inside a one second
window. With a continuous stream every burst stays on one timeslot and the
frame numbering stays consistent.

Two implementation notes that matter if you edit the script:

- Decoding is still slower than real time (roughly 2-3x), so the loop
  decodes the newest window and skips the rest. Capture never stops, so the
  output stays current.
- pyrtlsdr 0.5.1 closes the device from the reader thread when the async
  read is cancelled, and with the bundled `pyrtlsdrlib` 0.0.7 that close
  crashes inside libusb and leaves the process hanging at exit. The script
  therefore suppresses that close and lets the USB handle go away when the
  process ends. Do not "fix" this by calling `sdr.close()` after streaming.

`--slot` refers to the physical timeslot relative to the BCCH carrier, so
`--slot 0` is always the BCCH/CCCH timeslot even though the receiver's own
slot numbering depends on where each window starts.

The output is a fixed-width table. The first line is the heading, every row
has the same cell widths, and columns that do not apply to a message are
left empty:

```
slot         fn  tsc  chan   block    message                       info
   0    1839419    7  xCCH   BCCH     SYSTEM INFORMATION TYPE 4     Bbis SAPI=0 MCC=262 MNC=02 LAC=0x01b3 061c6...
   0    1839433    7  xCCH   CCCH     PAGING REQUEST TYPE 1         Bbis SAPI=0 no identity 06210001f0
   0    2234402       SCH             SCH                           BSIC=47 NCC=5 BCC=7 T1=1685 T2=14 T3=41
```

The heading is printed above every new batch of rows, so the labels stay in
view next to the data even while per-window diagnostics scroll past.

The table goes to stdout, so `python gsm/live_gsm.py --slot 0 > bcch.txt`
captures exactly one row per message; per-window diagnostics go to stderr
and are suppressed with `--quiet`.

### Python API

```python
import numpy as np
from gsm.gsmdec.demod import load_iq
from gsm.gsmdec.receiver import decode_iq

iq = load_iq("capture.iq", "complex64")     # or "int16"
res = decode_iq(iq, fs=2.048e6, offset=0.0)

print(res.bsic, res.frame_offset)
for msg in res.messages:
    print(msg.description)
```

`decode_iq()` returns a `ReceiverResult` with `messages`, `bursts`,
`stats`, `bsic`, `frame_offset` and convenience properties such as
`xcch_messages` and `sch_messages`. Each `DecodedMessage` exposes
`channel`, `slot`, `frame_number`, `quality`, `flags` and the decoded
payload (`sch`, `rach`, `tch`, `lapdm`).

## What is decoded

| Channel | Burst | Coding | Output |
| --- | --- | --- | --- |
| FCCH | frequency correction | none | carrier offset (via SCH timing) |
| SCH | synchronisation | CRC-10 + K=5 conv. | frame number, BSIC, NCC/BCC |
| RACH | access | CRC-6 masked with BSIC | random-access value |
| xCCH (BCCH/CCCH/SDCCH/SACCH) | normal | FIRE CRC-40 + K=5, 4-burst interleave | 184-bit LAPDm frame + RR message |
| TCH/F | normal | CRC-3 + K=5, 8-burst interleave | 260 speech bits (class 1 validated) |

LAPDm framing is format-aware:

- **Bbis** on BCCH/CCCH: octet 0 is `(length << 2) | EL`, then the L3
  message, then `0x2b` fill. A zero-length block is an idle block.
- **B** on SDCCH/FACCH: address, control, length, then the L3 message.
- **SACCH**: a two-octet L1 header (MS power level, timing advance)
  followed by format B. An idle SACCH is the header plus fill.

The BCCH/CCCH block schedule (TS 45.002 table 3) is implemented in
`constants.CCCH_BLOCK_TABLE` / `block_kind()`: BCCH occupies frames
2-5 of the 51-frame multiframe, CCCH blocks B0-B8 the rest, with FCCH/SCH
at 0/1, 10/11, 20/21, 30/31, 40/41 and an idle frame at 50.

RR messages currently parsed in detail: SI1, SI2, SI3, SI4, SI13, paging
types 1/2/3/4 (TMSI/IMSI identities), immediate assignment, and the raw
octets of everything else. Unknown or damaged frames are still reported
with their raw bytes and a warning rather than silently dropped.

## Real-capture example

A 2 s capture at 944.0 MHz (ARFCN 45) with gain 28 decoded as:

```
BSIC 47  frame_offset 2234397
bursts 1010  normal 528  dummy 398  sch 42  fcch 38  access 0
SCH 42/42  RACH 0/0  xCCH 51 (erasure 37, CRC fail 122)  TCH/F 0
```

Notable results:

- 42/42 SCH blocks passed their CRC; `frame_number % 51` was exactly
  `{1, 11, 21, 31, 41}`, confirming frame calibration.
- BCCH/CCCH: SI1, SI2, SI3, SI4 and SI13, paging requests (TMSI), and
  immediate assignments.
- Network identity from SI3/SI4: **MCC 262, MNC 02, LAC 435 (0x01b3),
  CID 0x7186**.
- The traffic timeslots carried idle SACCH blocks (power/TA header only).
- 37 of the 51 xCCH blocks were recovered with one missing burst treated
  as an erasure. The rate-1/2 code plus CRC-40 makes this reliable.

## Limitations

- No speech codec: TCH/F stops at the 260 validated speech bits. A real
  call would also be ciphered, which this decoder does not attempt.
- No ciphering/decryption and no A5 key handling.
- TCH/F CRC-3 is weak, so a block is reported only when the CRC passes
  *and* the soft-bit fit exceeds `tch_quality_threshold` (default 0.5).
- xCCH windows are tried over the whole capture; the CRC-40 and, on the
  BCCH timeslot, the 51-frame block grid keep false positives negligible,
  but erasure decoding can occasionally invent a CRC-valid block from
  noise. Use `bursts_present` and `quality` in the message flags to judge.
- Only one BCCH carrier is processed per run; there is no multi-cell scan.
- Live decoding is slower than real time (roughly 2-3x), so `live_gsm.py`
  decodes the newest window and skips the rest rather than processing every
  sample. Nothing on air is missed between windows for the signalling that
  repeats every multiframe, but a single one-off message can be missed.
- Slot numbering is the receiver's own (derived from capture timing). The
  `timeslot` flag re-bases it to the BCCH carrier, so BCCH is timeslot 0.

## Synthetic signals and tests

`synthetic.py` contains a GMSK transmitter and builders for xCCH, SCH,
RACH and TCH/F transmissions. They are useful for experiments without a
radio:

```python
import numpy as np
from gsm.gsmdec.synthetic import xcch_transmission
from gsm.gsmdec.receiver import decode_iq

info = np.random.default_rng(1).integers(0, 2, 184).astype(np.int8)
tx = xcch_transmission(info, tsc=3, slot=2, offset=40e3, snr_db=40)
res = decode_iq(tx.iq, fs=tx.fs, offset=tx.offset)
assert np.array_equal(res.xcch_messages[0].info_bits, info)
```

Run the test suite:

```powershell
python -m pytest gsm/tests -q
```

130 tests cover coding/CRC/interleaving, SCH, RACH, TCH/F, LAPDm
(Bbis/B/SACCH/scan/paging/SI3/SI4), the block schedule, slot assignment,
erasure decoding, the live output table and full synthetic end-to-end
chains.

## Diagnostics

The CLI is the main diagnostic: `--verbose` prints demodulator progress,
`--slot` narrows the output, and `--json` includes the decoder `stats`,
per-message `flags` (`t3`, `block_kind`, `timeslot`, `bursts_present`,
`logical_hint`) and the raw LAPDm octets. That is usually enough to tell a
weak capture (few bursts) from a framing/parse problem (CRC-ok blocks with
unexpected payloads).

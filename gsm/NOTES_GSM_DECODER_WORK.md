# GSM decoder — work notes and implementation handoff

Status: **finalized**.  The decoder works end-to-end on synthetic signals
and on a live RTL-SDR capture.  User-facing documentation is in
`gsm/README_GSM_DECODER.md`; this file records the state, the non-obvious
findings, and the constraints worth preserving.

Package root: `gsm/gsmdec/`
Temporary diagnostic scripts and captures: `C:\Users\toxin\AppData\Local\Temp\gsm_caps\`

> Do not delete or reorganize the old root-level notebooks/scripts.  Git
> currently shows them as deleted because the user moved files into
> `gsm/` and `radio/`; that reorg is user work, not ours.

---

## 1. What is finished

Channel coding, demultiplexing and message parsing:

- `coding.py` — convolutional encode/Viterbi decode, CRC-40/10/6/3, FIRE,
  xCCH interleave/burst map, `bits_to_bytes(msb_first=False)` for LSB-first
  LAPDm octets, `soft_quality`.
- `sch.py` — SCH encode/decode, T1/T2/T3/BSIC parsing.
- `rach.py` — RACH encode/decode with BSIC parity masking (known or blind).
- `tch_f.py` — TCH/F 8-burst interleave/map, speech-bit reorder, CRC-3.
- `lapdm.py` — format Bbis/B/SACCH, RR table, SI1/2/3/4/13 and paging
  fields, scan fallback, describe/JSON helpers.
- `bursts.py` — burst construction, extraction and classification.
- `demod.py` — channelizer (150 kHz default), differential front end,
  burst detection, `load_iq()` for complex64/complex128/interleaved int16.
- `receiver.py` — slot/frame grouping, SCH/RACH/xCCH/TCH-F orchestration,
  erasure decoding, BCCH block-grid handling, LAPDm hints.
- `synthetic.py` — GMSK transmitter and synthetic TDMA builders.
- `cli.py` — file/live input, text/JSON output, filters.
- `gsm/tests/` — 122 pytest tests, all passing.

## 2. Demodulator fixes (do not revert)

1. **Differential encoding in the synthetic TX**
   `build_iq()` and `gmsk_modulate_bits()` map bit transitions
   (`b[k] ^ b[k-1]`, reference 0 at burst start) to ±π/2.
   Equal bits → +π/2, change → −π/2.

2. **Amplitude gating between synthetic bursts**
   `build_iq()` applies a raised-cosine envelope to each burst and leaves
   idle slots at zero amplitude.  Without this, constant-phase silence was
   detected as FCCH everywhere and displaced real bursts.

3. **Zero-delay channel filter**
   `channelize()` uses `signal.fftconvolve(x, taps, mode="same")`, not
   causal `signal.lfilter`.  A causal filter shifted every burst by ~8.7
   symbols and broke extraction and slot assignment.

4. **Correct polarity inversion**
   `_polarity_correct()` recomputes bits from `-soft` via
   `_bits_from_differential(-soft)`.  Complementing hard bits is wrong
   under differential encoding.

5. **Per-kind NMS + verified hits**
   Normal/SCH/access/FCCH NMS runs per burst type.  Extracted hits are
   verified (normal `tsc_errors <= 3` or valid dummy/SCH; SCH sync errors
   `<= 8`; access `<= 6`), and final dedup prefers validated normal/dummy
   bursts.

6. **Per-burst polarity**
   Inversion is corrected per burst, not per capture, because the
   differential sign can flip between bursts.

7. **Decode absolute bits, not differential metrics**
   All channel codecs consume the absolute soft bits recovered by the
   cumulative-XOR detector.

8. **Channel filter width**
   150 kHz is the default.  110 kHz was tested and destroys the GMSK
   signal (CRC failures).

9. **Carrier offset**
   On a capture centred on the ARFCN the offset is 0 Hz.  Do not use
   `estimate_carrier_offset()` by default: on live captures it locked onto
   a neighbouring peak.  The CLI keeps it behind `--auto-offset`.

## 3. Framing and schedule findings

These are the non-obvious results that made real decoding work:

- **BCCH/CCCH use LAPDm format Bbis**: octet 0 is
  `(length << 2) | EL`, L3 starts at octet 1, the rest is `0x2b` fill.
  This matches libosmocore (`LAPDm_LEN(len) = (len << 2) | 1`) and
  Wireshark's `packet-gsm_um.c`.  There is no address/control field.
- **A zero-length Bbis block is idle**, and an all-fill block on
  BCCH/CCCH is an idle block (not a SACCH header).
- **SDCCH/FACCH use format B** (address, control, length).
- **SACCH prepends a two-octet L1 header** (MS power level, timing
  advance) before format B.  An idle SACCH is a valid header followed
  only by `0x2b` fill.
- **BCCH/CCCH block schedule** is TS 45.002 table 3, captured in
  `constants.CCCH_BLOCK_TABLE` and `block_kind()`.  BCCH is only frames
  2-5 of the 51-frame multiframe; every other block in 6..49 is CCCH
  B0-B8; frame 50 is idle; FCCH/SCH are 0/1, 10/11, 20/21, 30/31, 40/41.
  Without this table the decoder tried xCCH windows on FCCH/SCH frames and
  wasted most of its CRC budget.
- **CCCH hints must reject system-information messages** during the scan
  fallback; SI messages never belong on CCCH.
- **Scan fallback** is only for damaged headers.  It finds a known RR
  type with a zero skip indicator and trims trailing fill.  It is what
  recovers the local SI13 block, whose damaged header declares length 0.
- **Paging Type 2** contains two bare 4-octet TMSIs with no length/type
  octets; Type 1/3/4 use a length octet plus a type-tagged identity.

## 4. Erasure decoding and the BCCH grid

Live captures lose bursts, so requiring four consecutive xCCH bursts
wasted most blocks (14 decoded from the 2 s capture).  The receiver now:

- groups normal bursts by `(slot, tsc)`;
- for the BCCH timeslot, only tries windows whose four frames all lie in
  one BCCH or CCCH block (per the 51-frame table);
- for every other slot, tries any window with at least 3 of 4 bursts;
- replaces a missing burst with neutral soft bits (zeros) and relies on
  the rate-1/2 code plus CRC-40.

Result on the 2 s live capture: **51 xCCH blocks, 37 of them erasure
decoded**, up from 14 hard blocks.  The CRC gates false positives.  Each
message carries `bursts_present` and `quality` in its flags.

Note: the erasure path applies to traffic slots with 3-burst windows,
which is the right trade-off for weak captures.  If a future user sees
suspicious messages, check `bursts_present == 3` and `quality < ~0.85`.

## 5. Live capture result

Working capture: `C:\Users\toxin\AppData\Local\Temp\gsm_caps\live_944.iq`
(2 s, 2.048 Msps, complex64, centre 944.0 MHz = GSM900 downlink ARFCN 45,
gain 28).

```
BSIC 47 (NCC=5, BCC=7)  frame_offset 2234397
bursts 1010  normal 528  dummy 398  sch 42  fcch 38  access 0
SCH 42/42  RACH 0/0  xCCH 51 (erasure 37, CRC fail 122)  TCH/F 0
```

- SCH `frame_number % 51` is exactly `{1, 11, 21, 31, 41}`, confirming
  calibration.
- Decoded signalling: SI1, SI2, SI3, SI4, SI13, paging request types 1
  and 2 with TMSIs, immediate assignments, idle blocks, and idle SACCH on
  traffic timeslots 4/5.
- Network identity from SI3/SI4: **MCC 262, MNC 02, LAC 435 (0x01b3),
  CID 0x7186 (29062)**.
- SI3 payload example:
  `06 1b 71 86 62 f2 20 01 b3 c8 01 0a 15 65 44 b8 00 00`.
- SI4 payload example:
  `06 1c 62 f2 20 01 b3 65 44 b8 00 00 64 51 e0 2d`.
- Paging Type 1 example: `06 21 00 05 f4 d3 e8 e6 4f`
  (TMSI `d3e8e64f`).
- Paging Type 2 example: `06 22 00 cf ef a2 4f c2 cd e7 0f`
  (TMSIs `cfefa24f`, `c2cde70f`).
- The SI13 block is still recovered by the scan fallback with the warning
  `length/header inconsistent; RR message located by scan`.
- One CCCH block starting `05 06 07 64 ...` remains `unknown`; the strict
  scan correctly refuses to invent an SI message there.

### Long-capture caveat

A single 10 s `read_samples()` call on the same dongle produced only
10/77 SCH decodes: the RTL-SDR USB buffer overran.  Use 1-2 s captures.
The file `live_944_long.iq` is retained only as evidence of that failure.

### Continuous streaming decoder

`gsm/live_gsm.py` runs the dongle as an endless stream, the way
`radio/radio.py` does, and decodes the newest window in a loop:

```powershell
python gsm/live_gsm.py                                    # defaults
python gsm/live_gsm.py --slot 0 --no-tch --duration 30     # BCCH only, 30 s
python gsm/live_gsm.py --window 0.5 --tsc 7                # faster updates
```

Verified behaviour at 944.0 MHz, gain 28, `--window 1.0 --tsc 7`: BSIC 47,
`SCH 21/21`, 43 xCCH blocks in the first window, SI1/SI2/SI3/SI4, paging
with TMSI, and stable `slot 0` output.  A 4 s buffered run held 37 SCH
bursts on one physical slot with `frame_number - frame_index` constant, so
the sample timeline is intact.

Findings that shaped the implementation:

- One `sdr.stream()` session is required.  A loop of `read_samples()`
  produces the right number of samples but gaps in air time: SCH appeared
  on three different slots inside one second and
  `frame_number - frame_index` drifted by 4 frames.  That is what the first
  version of this script did; do not go back to it.
- Decoding is 2-3x slower than real time (0.5 s window ≈ 1-3 s, 1 s window
  ≈ 2.5-6 s depending on machine load), so the loop decodes the latest
  window only.  Capture keeps running in a background thread, which is why
  the output stays current.
- Give librtlsdr more buffers (`DEFAULT_ASYNC_BUF_NUMBER = 64`, ≈4 s at
  2.048 Msps).  With the stock 15 buffers the USB stream can lose samples
  while the GIL-bound decoder runs, and the loss is silent.
- pyrtlsdr 0.5.1 + pyrtlsdrlib 0.0.7: cancelling an async read makes
  `read_bytes_async()` call `self.close()` from the reader thread, which
  crashes with an access violation inside libusb and leaves the process
  hanging at exit.  `sdr.stop()` hits the same path (and can also spin
  forever when the callback queue is full).  `LiveCapture` therefore calls
  `cancel_read_async()` directly, reaps the reader task, and the
  `StreamRtlSdr` subclass makes `close()` a no-op once streaming started.
  The USB handle is released at process exit; the process exits with code 0.
- `--slot` is the physical timeslot relative to the BCCH carrier, taken
  from `flags["timeslot"]`, because the receiver's raw slot numbering
  depends on where each window starts.
- Output is a fixed-width table (`TABLE_COLUMNS` in `live_gsm.py`) whose
  first line is the heading.  Cells are padded/truncated to constant widths,
  and fields a message does not carry stay empty.  Rows go to stdout,
  per-window diagnostics to stderr, so `--quiet > file` is a clean log.
- The heading is printed before the device is even opened, and again above
  every batch of rows that follows stderr diagnostics (`table_batch`), so the
  labels are never missing from the top of the visible output.

## 6. Old captures `sequence.iq` / `5bursts.iq`

Those files are no longer present in the repository after the user's
reorganization, so they could not be re-run with the 150 kHz filter.  The
earlier conclusion stands: bursts and channels were found, but xCCH CRC-40
and TCH/F CRC-3 did not pass on enough bursts to validate the payload.
With the current framing and erasure work the likely explanation was
missing bursts, not a codec bug; if the files reappear, run:

```powershell
$env:PYTHONPATH=(Get-Location).Path
python -m gsm.gsmdec.cli --file sequence.iq --sample-rate 2000000 --offset 403700 --verbose
python -m gsm.gsmdec.cli --file 5bursts.iq  --sample-rate 2000000 --offset 401000 --verbose
```

and compare `SCH decoded` and `xCCH blocks` against the live result.

## 7. Tests

`gsm/tests/` (130 tests):

- `test_coding.py` — convolutional round-trip, CRC-40/10/6, FIRE,
  interleave inverse, clean and erasure xCCH decode, LSB/MSB packing,
  soft quality.
- `test_sch.py` — valid frame numbers and BSICs, info layout, CRC
  rejection, burst placement.
- `test_rach.py` — known and blind BSIC, wrong-BSIC rejection, burst
  extraction.
- `test_tch_f.py` — direct and 8-burst round-trip, map/inverse,
  rejection of noise, size errors.
- `test_lapdm.py` — Bbis paging/SI3/SI4/idle, format B, SACCH header and
  idle, scan fallback and CCCH SI rejection, describe output.
- `test_receiver.py` — block schedule, slot/frame assignment, xCCH
  grouping, missing-burst erasure, garbage rejection, BCCH slot detection,
  CCCH hints.
- `test_synthetic.py` — end-to-end xCCH, SCH, RACH (known and blind
  BSIC), TCH/F, and a non-zero carrier offset.
- `test_live_table.py` — live table header, constant row width, empty cells
  for fields a message does not carry, cell truncation, and the heading being
  repeated above later batches but not the first one.

Run:

```powershell
$env:PYTHONPATH=(Get-Location).Path
python -m pytest gsm/tests -q
```

## 8. Constraints and conventions to preserve

- Python + numpy/scipy only; pytest is the only test dependency.
- Soft-bit convention: positive = bit 0; hard bits via `1 - 2*bit`.
- GSM differential encoding: equal adjacent bits → +π/2, change → −π/2;
  absolute bits recovered by cumulative XOR of sign flips.
- `Burst.start` is a symbol index in the differential stream;
  `sample_start = start*sps + phase`.
- `assign_frame_slot()` uses
  `slot_abs = round(sample_start / (156.25*sps))`,
  `slot = slot_abs % 8`, `frame_index = slot_abs // 8`.
- Do not reintroduce a global NMS across burst kinds.
- Keep real-capture handling conservative: only report TCH/F when CRC-3
  passes and the soft fit is good.
- `decode_bursts()` has a boolean parameter named `decode_rach`; the RACH
  decoder function is imported as `_decode_rach_bits` to avoid shadowing.
  Keep that alias (or rename the parameter) if you touch the imports.

## 9. Useful commands

```powershell
$env:PYTHONPATH=(Get-Location).Path

# tests
python -m pytest gsm/tests -q

# live capture and decode (2 s)
python -m gsm.gsmdec.cli --live --center-freq 944e6 --gain 28 --seconds 2

# continuous live streaming decoder (Ctrl+C to stop)
python gsm/live_gsm.py --slot 0 --window 1.0

# decode the saved live capture, BCCH timeslot only
python -m gsm.gsmdec.cli --file C:\Users\toxin\AppData\Local\Temp\gsm_caps\live_944.iq `
  --sample-rate 2048000 --slot 7

# module checks / synthetic end-to-end (temporary diagnostics)
python C:\Users\toxin\AppData\Local\Temp\gsm_caps\check_modules.py
python C:\Users\toxin\AppData\Local\Temp\gsm_caps\check_synth.py
```

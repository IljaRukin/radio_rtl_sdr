# radio_rtl_sdr
experiments with radio signal modulation and decoding

## radio/radio.py
real time FM / AM / raw player for an RTL-SDR stick with a dark mode PyQt6 GUI.

- controls on the left, a live ±1 MHz spectrum on the right
- the amber line marks the selected frequency, the gray band shows the
  channel bandwidth (a digital channel filter, so it also works away from
  the panadapter center)
- click the spectrum to tune; drag the gray band edges to change bandwidth;
  double-click to re-center the panadapter
- switch between demodulation modes while playing: FM (frequency
  discriminator), AM (envelope detector) and Raw (I channel, no demodulation)
- select the frequency with the spectrum, the frequency field or the round
  arrow buttons next to the field (0.2 MHz steps, hold to repeat)
- switch the processing steps on and off: adaptive sound (automatic volume)
  and low pass filter with cutoff
- adjust volume, gain, PPM correction and bandwidth
- frequency, gain, PPM, bandwidth, demodulation mode and audio options change
  while playing; sample rate and device index are applied on start
- all settings (frequency, volume, gain, options, window size) are remembered
  between sessions

run it with:
```
python radio/radio.py
```
requires `pyrtlsdr`, `numpy`, `scipy`, `sounddevice` and `PyQt6`.

## gsm.py
is a script to gecode gsm and print bursts, if they contain a specific sequence.
unfortunately the calculation is quite slow, hence the script is not suitable for real time application.

## modulation.ipynb
describes the most important modulation types (amplitude,phase,frequency,qam) and has simple implementations to decode them

## decode_radio.ipynb
has step by step visualizations of how the fm radio decoding is done

## decode_gsm.ipynb
overview and first steps to decode gsm mobile signals including a simulation.

## gsm_stream_decode.ipynb
more visualizations and decoding of separate bursts from start to finish.

## folder: gr_gsm_experiments
experiments done with gnuradio and gr_gsm using dragonOS (by cemaxecuter) to capture and decode some data.

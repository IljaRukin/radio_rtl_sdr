"""
FM / AM / raw radio player for RTL-SDR sticks with a PyQt6 dark mode GUI.

Features
  * dark theme with all controls on the left
  * live spectrum / panadapter on the right, showing +/- 1 MHz
  * click the spectrum to tune, the amber line marks the selected frequency
  * the gray band around the line is the channel bandwidth, drag its edges
  * FM discriminator, AM envelope detector and raw I channel output
  * audio low pass filter and volume handling can be toggled
  * frequency, gain, PPM, bandwidth, mode and audio options apply while playing
  * settings are remembered between sessions (QSettings)

Run with:
    python radio.py

Requirements:
    pip install pyrtlsdr numpy scipy sounddevice PyQt6
"""

from __future__ import annotations

import asyncio
import queue
import sys
import threading

import numpy as np
import sounddevice as sd
from PyQt6.QtCore import (
	QLocale,
	QPointF,
	QRectF,
	QSettings,
	Qt,
	QTimer,
	pyqtSignal,
)
from PyQt6.QtGui import (
	QColor,
	QFont,
	QFontMetrics,
	QLinearGradient,
	QPainter,
	QPainterPath,
	QPalette,
	QPen,
	QPolygonF,
)
from PyQt6.QtWidgets import (
	QApplication,
	QCheckBox,
	QComboBox,
	QDoubleSpinBox,
	QFormLayout,
	QFrame,
	QGroupBox,
	QHBoxLayout,
	QLabel,
	QMainWindow,
	QMessageBox,
	QProgressBar,
	QPushButton,
	QScrollArea,
	QSlider,
	QSpinBox,
	QVBoxLayout,
	QWidget,
)
from rtlsdr import RtlSdr
from scipy.signal import butter, decimate, sosfilt

# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

SPAN_HZ = 1_000_000.0  # spectrum shows +/- 1 MHz
SPEC_BINS = 1024
AUDIO_RATE = 48000

DEFAULTS = {
	"device_index": 0,
	"frequency_mhz": 89.8,
	"sample_rate": 2400000,
	"bandwidth_hz": 200e3,
	"ppm": 60,
	"demod": "fm",  # fm | am | raw
	"gain": 2.0,
	"volume": 50,
	"adaptive_sound": False,
	"lowpass": True,
	"lowpass_cutoff_hz": 45e3,
}

SAMPLE_RATES = [
	("285 kHz", 285000),
	("1.024 MHz", 1024000),
	("1.14 MHz", 1140000),
	("1.536 MHz", 1536000),
	("2.048 MHz", 2048000),
	("2.4 MHz", 2400000),
	("2.56 MHz", 2560000),
	("3.2 MHz", 3200000),
]

MESSAGES_LEVEL = "level"
MESSAGES_SPECTRUM = "spectrum"
MESSAGES_STATUS = "status"
MESSAGES_ERROR = "error"
MESSAGES_STOPPED = "stopped"

ACCENT = "#4ec9e0"
AMBER = "#f5c542"
BAND_COLOR = "#aab4c4"


def phase_diff(samples: np.ndarray) -> np.ndarray:
	"""FM demodulation: the phase difference between consecutive samples."""
	return (np.diff(np.imag(samples)) * np.real(samples)[1:]
		- np.diff(np.real(samples)) * np.imag(samples)[1:])


def demodulate(samples: np.ndarray, mode: str) -> np.ndarray:
	"""Select the detector: FM discriminator, AM envelope or raw I channel."""
	if mode == "am":
		return np.abs(samples)
	if mode == "raw":
		return np.real(samples)
	return phase_diff(samples)


class RadioWorker(threading.Thread):
	"""Streams IQ from the RTL-SDR in a thread with its own asyncio loop.

	The hardware is tuned to a panadapter center frequency.  The selected
	station may sit up to +/- 1 MHz away from it; the IQ is mixed down by that
	offset before demodulation, so the marker can be moved inside the visible
	spectrum without retuning the dongle.
	"""

	def __init__(self, config: dict, messages: queue.Queue):
		super().__init__(daemon=True, name="radio-stream")
		self._config = dict(config)
		self._lock = threading.Lock()
		self._stop_event = threading.Event()
		self._messages = messages
		self._agc_gain = 1.0
		self._mix_phase = 0.0
		self._spectrum_db: np.ndarray | None = None
		self._window: np.ndarray | None = None

	# -- thread safe settings ------------------------------------------------

	def update(self, config: dict) -> None:
		with self._lock:
			self._config.update(config)

	def snapshot(self) -> dict:
		with self._lock:
			return dict(self._config)

	def stop(self) -> None:
		self._stop_event.set()

	# -- thread --------------------------------------------------------------

	def run(self) -> None:
		loop = asyncio.new_event_loop()
		asyncio.set_event_loop(loop)
		try:
			loop.run_until_complete(self._stream())
		except Exception as exc:  # surfaced in the GUI
			self._messages.put((MESSAGES_ERROR, f"{type(exc).__name__}: {exc}"))
		finally:
			try:
				loop.run_until_complete(loop.shutdown_asyncgens())
			except Exception:
				pass
			loop.close()
			self._messages.put((MESSAGES_STOPPED, None))

	async def _stream(self) -> None:
		cfg = self.snapshot()
		sample_rate = int(cfg["sample_rate"])
		if sample_rate < 225000:
			raise ValueError("Sample rate must be at least 225000 Hz")

		sdr = None
		audio = None
		try:
			self._messages.put((MESSAGES_STATUS, "Opening RTL-SDR..."))
			sdr = RtlSdr(device_index=int(cfg["device_index"]))

			selected = float(cfg["frequency_mhz"]) * 1e6
			center = float(
				cfg.get("center_frequency_mhz", cfg["frequency_mhz"])
			) * 1e6
			sdr.sample_rate = sample_rate
			sdr.center_freq = center
			# leave the tuner bandwidth on auto: it has to pass the whole
			# panadapter span, the channel bandwidth is filtered digitally
			sdr.freq_correction = int(cfg["ppm"])
			sdr.gain = float(cfg["gain"])

			applied_center = center
			applied_gain = float(cfg["gain"])
			applied_ppm = int(cfg["ppm"])

			# audio output
			decimation = max(1, int(round(sample_rate / AUDIO_RATE)))
			audio_rate = sample_rate / decimation
			audio = sd.OutputStream(
				channels=1, samplerate=audio_rate, dtype="float32"
			)
			audio.start()

			# audio low pass filter setup
			cutoff = float(cfg["lowpass_cutoff_hz"])
			sos = self._make_filter(cutoff, sample_rate)
			zi = np.zeros((sos.shape[0], 2))
			lp_active = False

			# digital channel filter (the gray bandwidth outline)
			channel_bw = float(cfg["bandwidth_hz"])
			channel_sos = self._make_channel_filter(channel_bw / 2.0, sample_rate)
			channel_zi = np.zeros(
				(channel_sos.shape[0], 2), dtype=np.complex128
			)
			self._agc_gain = 1.0
			self._mix_phase = 0.0
			self._spectrum_db = None
			self._window = None

			gain_text = f"{float(cfg['gain']):g}"
			self._messages.put((
				MESSAGES_STATUS,
				f"{selected / 1e6:.3f} MHz  |  center {center / 1e6:.3f} MHz  |  "
				f"mode {cfg['demod'].upper()}  |  audio {audio_rate:.0f} Hz  |  "
				f"span +/-1 MHz  |  gain {gain_text}",
			))

			async for samples in sdr.stream():
				if self._stop_event.is_set():
					break

				cfg = self.snapshot()
				selected = float(cfg["frequency_mhz"]) * 1e6
				center = float(
					cfg.get("center_frequency_mhz", cfg["frequency_mhz"])
				) * 1e6

				# live panadapter center
				if abs(center - applied_center) >= 1.0:
					try:
						sdr.center_freq = center
						applied_center = center
					except Exception:
						pass

				# live PPM correction (retune so it takes effect)
				want_ppm = int(cfg["ppm"])
				if want_ppm != applied_ppm:
					try:
						sdr.freq_correction = want_ppm
						sdr.center_freq = applied_center
						applied_ppm = want_ppm
					except Exception:
						pass

				# live gain
				want_gain = float(cfg["gain"])
				if abs(want_gain - applied_gain) >= 0.05:
					try:
						sdr.gain = want_gain
						applied_gain = want_gain
					except Exception:
						pass

				# live channel bandwidth (digital filter, gray outline)
				want_bw = float(cfg["bandwidth_hz"])
				if abs(want_bw - channel_bw) >= 1.0:
					channel_bw = want_bw
					channel_sos = self._make_channel_filter(
						channel_bw / 2.0, sample_rate
					)
					channel_zi = np.zeros(
						(channel_sos.shape[0], 2), dtype=np.complex128
					)

				# live low pass cutoff / enable
				want_cutoff = float(cfg["lowpass_cutoff_hz"])
				if want_cutoff != cutoff:
					cutoff = want_cutoff
					sos = self._make_filter(cutoff, sample_rate)
					zi = np.zeros((sos.shape[0], 2))
					lp_active = False

				# spectrum of the raw IQ around the hardware center
				self._update_spectrum(samples, sample_rate)

				# digital down conversion of the selected station
				offset = selected - center
				limit = sample_rate / 2 - 10e3
				offset = min(max(offset, -limit), limit)
				if abs(offset) > 1.0:
					n = np.arange(samples.size)
					phase = self._mix_phase + 2.0 * np.pi * offset / sample_rate * n
					samples = samples * np.exp(-1j * phase)
					self._mix_phase = (
						self._mix_phase
						+ 2.0 * np.pi * offset / sample_rate * samples.size
					) % (2.0 * np.pi)

				# channel filter: passes the selected bandwidth only
				samples, channel_zi = sosfilt(
					channel_sos, samples, zi=channel_zi
				)

				# demodulate (FM / AM / raw I)
				sound = demodulate(samples, cfg["demod"])

				# low pass
				if cfg["lowpass"]:
					if not lp_active:
						zi = np.zeros((sos.shape[0], 2))
						lp_active = True
					sound, zi = sosfilt(sos, sound, zi=zi)
				else:
					lp_active = False

				# reduce sample count to audio rate
				if decimation > 1:
					sound = decimate(sound, decimation)

				# volume / adaptive sound
				volume = float(cfg["volume"])
				if cfg["adaptive_sound"]:
					sound = self._agc(sound, volume)
				else:
					self._agc_gain = 1.0
					if cfg["demod"] == "fm":
						multiplier = volume
					else:
						# envelope / raw I are much louder than the FM
						# discriminator, use 50 as unity gain for them
						multiplier = volume / 50.0
					sound = sound * multiplier

				sound = np.clip(sound, -1.0, 1.0).astype(np.float32)
				audio.write(sound)

				rms = float(np.sqrt(np.mean(np.square(sound.astype(np.float64)))))
				self._messages.put((MESSAGES_LEVEL, rms))

		finally:
			if audio is not None:
				try:
					audio.stop()
				except Exception:
					pass
				try:
					audio.close()
				except Exception:
					pass
			if sdr is not None:
				try:
					await sdr.stop()
				except Exception:
					pass
				try:
					sdr.close()
				except Exception:
					pass

	# -- helpers -------------------------------------------------------------

	@staticmethod
	def _make_filter(cutoff: float, sample_rate: int) -> np.ndarray:
		cutoff = min(max(cutoff, 1000.0), sample_rate / 2 - 1)
		return butter(8, cutoff, "low", fs=sample_rate, output="sos")

	@staticmethod
	def _make_channel_filter(cutoff: float, sample_rate: int) -> np.ndarray:
		cutoff = min(max(cutoff, 5000.0), sample_rate / 2 - 1000)
		return butter(6, cutoff, "low", fs=sample_rate, output="sos")

	def _agc(self, sound: np.ndarray, volume: float) -> np.ndarray:
		"""Adaptive sound: smooth RMS based automatic gain control."""
		rms = float(np.sqrt(np.mean(np.square(sound))))
		target = max(1e-3, 0.1 * (volume / 200.0))
		if rms > 1e-9:
			desired = min(max(target / rms, 1e-3), 200.0)
			self._agc_gain += 0.05 * (desired - self._agc_gain)
			self._agc_gain = min(max(self._agc_gain, 1e-3), 200.0)
		return sound * self._agc_gain

	def _update_spectrum(self, samples: np.ndarray, sample_rate: int) -> None:
		n = samples.size
		if n < 1024:
			return
		if n > 262144:
			samples = samples[-262144:]
			n = samples.size

		if self._window is None or self._window.size != n:
			self._window = np.hanning(n)

		window = self._window
		spectrum = np.fft.fftshift(np.fft.fft(samples * window))
		power = spectrum.real ** 2 + spectrum.imag ** 2
		freqs = np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / sample_rate))

		available = min(SPAN_HZ, sample_rate / 2)
		center_bins = int(round(SPEC_BINS * available / SPAN_HZ))
		center_bins = max(1, min(SPEC_BINS, center_bins))

		band = power[np.abs(freqs) <= available]
		if band.size == 0:
			return
		if band.size >= center_bins:
			m = (band.size // center_bins) * center_bins
			band = band[:m].reshape(center_bins, -1).mean(axis=1)
		else:
			band = np.interp(
				np.linspace(0, band.size - 1, center_bins),
				np.arange(band.size),
				band,
			)

		db = 10.0 * np.log10(band + 1e-20)
		frame = np.full(SPEC_BINS, float(db.min()), dtype=np.float32)
		start = (SPEC_BINS - center_bins) // 2
		frame[start:start + center_bins] = db

		if self._spectrum_db is None:
			self._spectrum_db = frame
		else:
			self._spectrum_db = 0.55 * self._spectrum_db + 0.45 * frame

		self._messages.put((
			MESSAGES_SPECTRUM, self._spectrum_db.astype(np.float32, copy=True)
		))


class SpectrumWidget(QWidget):
	"""Dark panadapter: spectrum, tuner line and draggable bandwidth band."""

	frequencyClicked = pyqtSignal(float)      # absolute frequency in Hz
	bandwidthChanged = pyqtSignal(float)      # total bandwidth in Hz
	recenterRequested = pyqtSignal()

	SPAN_HZ = SPAN_HZ
	MIN_BW = 20_000.0
	MAX_BW = 2_000_000.0

	def __init__(self, parent=None):
		super().__init__(parent)
		self.setMinimumSize(520, 340)
		self.setMouseTracking(True)

		self._db: np.ndarray | None = None
		self._center_hz = DEFAULTS["frequency_mhz"] * 1e6
		self._selected_hz = self._center_hz
		self._bandwidth_hz = DEFAULTS["bandwidth_hz"]
		self._available_half = SPAN_HZ
		self._peak_db: float | None = None
		self._floor_db: float | None = None
		self._drag: str | None = None

	# -- public API ----------------------------------------------------------

	def set_spectrum(self, db: np.ndarray | None) -> None:
		self._db = db
		self.update()

	def reset(self) -> None:
		"""Clear the trace and the automatic dB range."""
		self._db = None
		self._peak_db = None
		self._floor_db = None
		self.update()

	def set_view(self, center_hz: float, selected_hz: float,
		bandwidth_hz: float) -> None:
		self._center_hz = center_hz
		self._selected_hz = selected_hz
		self._bandwidth_hz = bandwidth_hz
		self.update()

	def set_bandwidth(self, bandwidth_hz: float) -> None:
		if abs(bandwidth_hz - self._bandwidth_hz) < 1.0:
			return
		self._bandwidth_hz = bandwidth_hz
		self.update()

	def set_available_half_span(self, half_span_hz: float) -> None:
		self._available_half = max(1.0, min(self.SPAN_HZ, half_span_hz))
		self.update()

	# -- geometry ------------------------------------------------------------

	def _plot_rect(self) -> QRectF:
		left, top, right, bottom = 58.0, 22.0, 16.0, 34.0
		return QRectF(
			left,
			top,
			max(10.0, self.width() - left - right),
			max(10.0, self.height() - top - bottom),
		)

	def _x_at_offset(self, offset_hz: float) -> float:
		r = self._plot_rect()
		return r.left() + (offset_hz + self.SPAN_HZ) / (2.0 * self.SPAN_HZ) * r.width()

	def _offset_at_x(self, x: float) -> float:
		r = self._plot_rect()
		return (x - r.left()) / r.width() * 2.0 * self.SPAN_HZ - self.SPAN_HZ

	def _tune_limit(self) -> float:
		return min(self.SPAN_HZ, self._available_half)

	def _emit_tune(self, x: float) -> None:
		offset = self._offset_at_x(x)
		limit = self._tune_limit()
		offset = min(max(offset, -limit), limit)
		self._selected_hz = self._center_hz + offset
		self.update()
		self.frequencyClicked.emit(self._selected_hz)

	def _edge_positions(self) -> tuple[float, float, float]:
		selected_offset = self._selected_hz - self._center_hz
		half = self._bandwidth_hz / 2.0
		return (
			self._x_at_offset(selected_offset - half),
			self._x_at_offset(selected_offset + half),
			self._x_at_offset(selected_offset),
		)

	# -- painting ------------------------------------------------------------

	def paintEvent(self, event) -> None:  # noqa: N802 (Qt naming)
		painter = QPainter(self)
		painter.setRenderHint(QPainter.RenderHint.Antialiasing)
		painter.fillRect(self.rect(), QColor("#0f1319"))

		r = self._plot_rect()
		painter.fillRect(r, QColor("#10141b"))

		self._draw_grid(painter, r)

		if self._db is None or self._db.size == 0:
			self._draw_empty(painter, r)
			return

		db = self._db.astype(np.float64, copy=False)
		peak = float(np.nanmax(db))
		floor = float(np.nanmin(db))
		if self._peak_db is None:
			self._peak_db = peak
		else:
			# fast attack, slow decay so the display does not jump around
			self._peak_db = max(peak, self._peak_db - 0.8)
		if self._floor_db is None:
			self._floor_db = floor
		elif floor < self._floor_db:
			# adopt a lower floor immediately so nothing is cut off
			self._floor_db = floor
		else:
			self._floor_db += 0.25

		top = self._peak_db + 6.0
		# always include the lowest bin, but keep at least a 30 dB window
		bottom = min(self._floor_db - 4.0, top - 30.0)
		span = top - bottom

		def y_for(value: float) -> float:
			value = min(max(value, bottom), top)
			return r.bottom() - (value - bottom) / span * r.height()

		painter.save()
		painter.setClipRect(r)
		self._draw_spectrum(painter, r, db, y_for)
		self._draw_unavailable(painter, r)
		self._draw_band(painter, r)
		self._draw_tuner(painter, r)
		painter.restore()

		self._draw_axes(painter, r, bottom, top)
		self._draw_labels(painter, r)

	def _draw_grid(self, painter: QPainter, r: QRectF) -> None:
		painter.setPen(QPen(QColor("#222a35"), 1))
		for i in range(-4, 5):
			x = self._x_at_offset(i * 0.25 * 1e6)
			painter.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
		for i in range(5):
			y = r.top() + r.height() * i / 4.0
			painter.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))

		painter.setPen(QPen(QColor("#2d3745"), 1))
		painter.drawRect(r)

	def _draw_empty(self, painter: QPainter, r: QRectF) -> None:
		painter.setPen(QColor("#6f7d90"))
		font = QFont("Segoe UI", 11)
		painter.setFont(font)
		painter.drawText(
			r, int(Qt.AlignmentFlag.AlignCenter),
			"Start the radio to see the spectrum",
		)

	def _draw_spectrum(self, painter: QPainter, r: QRectF,
		db: np.ndarray, y_for) -> None:
		n = db.size
		path = QPainterPath()
		for i in range(n):
			x = r.left() + i / (n - 1) * r.width()
			y = y_for(float(db[i]))
			if i == 0:
				path.moveTo(x, y)
			else:
				path.lineTo(x, y)

		fill = QPainterPath(path)
		fill.lineTo(r.right(), r.bottom())
		fill.lineTo(r.left(), r.bottom())
		fill.closeSubpath()

		gradient = QLinearGradient(r.topLeft(), r.bottomLeft())
		gradient.setColorAt(0.0, QColor(78, 201, 224, 95))
		gradient.setColorAt(1.0, QColor(78, 201, 224, 0))
		painter.setPen(Qt.PenStyle.NoPen)
		painter.fillPath(fill, gradient)
		painter.setPen(QPen(QColor(ACCENT), 1.2))
		painter.drawPath(path)

	def _draw_unavailable(self, painter: QPainter, r: QRectF) -> None:
		if self._available_half >= self.SPAN_HZ - 1:
			return
		half_width = (1.0 - self._available_half / self.SPAN_HZ) / 2.0 * r.width()
		painter.fillRect(
			QRectF(r.left(), r.top(), half_width, r.height()),
			QColor(5, 7, 10, 150),
		)
		painter.fillRect(
			QRectF(r.right() - half_width, r.top(), half_width, r.height()),
			QColor(5, 7, 10, 150),
		)

	def _draw_band(self, painter: QPainter, r: QRectF) -> None:
		left_x, right_x, _ = self._edge_positions()
		band = QRectF(
			min(left_x, right_x), r.top(),
			max(1.0, abs(right_x - left_x)), r.height(),
		)
		painter.fillRect(band, QColor(170, 180, 196, 28))

		painter.setPen(QPen(QColor(BAND_COLOR), 1.3))
		painter.drawLine(QPointF(left_x, r.top()), QPointF(left_x, r.bottom()))
		painter.drawLine(QPointF(right_x, r.top()), QPointF(right_x, r.bottom()))

		painter.setPen(Qt.PenStyle.NoPen)
		painter.setBrush(QColor(BAND_COLOR))
		for x in (left_x, right_x):
			painter.drawRoundedRect(QRectF(x - 2.5, r.top(), 5, 9), 2, 2)
			painter.drawRoundedRect(QRectF(x - 2.5, r.bottom() - 9, 5, 9), 2, 2)

		# bandwidth label, kept beside the tuner line instead of on top of it
		text = f"{self._bandwidth_hz / 1e3:.0f} kHz"
		font = QFont("Segoe UI", 8)
		painter.setFont(font)
		metrics = QFontMetrics(font)
		width = metrics.horizontalAdvance(text) + 10
		band_left = min(left_x, right_x)
		band_right = max(left_x, right_x)
		if band_right - band_left > width + 16:
			x = band_left + 6
		else:
			x = band_right + 6
		x = min(max(x, r.left() + 2), r.right() - width - 2)
		painter.setPen(Qt.PenStyle.NoPen)
		painter.setBrush(QColor(16, 20, 27, 205))
		painter.drawRoundedRect(QRectF(x, r.top() + 6, width, 15), 3, 3)
		painter.setPen(QColor(BAND_COLOR))
		painter.drawText(QPointF(x + 5, r.top() + 17), text)

	def _draw_tuner(self, painter: QPainter, r: QRectF) -> None:
		_, _, x = self._edge_positions()
		painter.setPen(QPen(QColor(AMBER), 2.0))
		painter.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))

		painter.setPen(Qt.PenStyle.NoPen)
		painter.setBrush(QColor(AMBER))
		painter.drawPolygon(QPolygonF([
			QPointF(x - 6, r.top()),
			QPointF(x + 6, r.top()),
			QPointF(x, r.top() + 9),
		]))

	def _draw_axes(self, painter: QPainter, r: QRectF,
		bottom: float, top: float) -> None:
		font = QFont("Segoe UI", 8)
		painter.setFont(font)
		metrics = QFontMetrics(font)
		painter.setPen(QColor("#7e8a9c"))

		# y axis
		for i in range(5):
			value = bottom + (top - bottom) * i / 4.0
			y = r.bottom() - r.height() * i / 4.0
			text = f"{value:.0f}"
			painter.drawText(
				QPointF(r.left() - metrics.horizontalAdvance(text) - 8, y + 3),
				text,
			)
		painter.drawText(QPointF(8, r.top() - 7), "dB")

		# x axis, absolute frequencies
		for offset in (-1e6, -0.5e6, 0.0, 0.5e6, 1e6):
			x = self._x_at_offset(offset)
			text = f"{(self._center_hz + offset) / 1e6:.3f}"
			width = metrics.horizontalAdvance(text)
			x = min(max(x - width / 2, r.left()), r.right() - width)
			painter.drawText(QPointF(x, r.bottom() + 16), text)
			painter.setPen(QColor("#3a4656"))
			painter.drawLine(
				QPointF(self._x_at_offset(offset), r.bottom()),
				QPointF(self._x_at_offset(offset), r.bottom() + 4),
			)
			painter.setPen(QColor("#7e8a9c"))

		painter.drawText(QPointF(r.left(), r.bottom() + 30), "MHz")

	def _draw_labels(self, painter: QPainter, r: QRectF) -> None:
		_, _, x = self._edge_positions()
		text = f"{self._selected_hz / 1e6:.3f} MHz"
		font = QFont("Segoe UI", 8)
		font.setBold(True)
		painter.setFont(font)
		metrics = QFontMetrics(font)
		width = metrics.horizontalAdvance(text) + 12
		left = min(max(x - width / 2, r.left()), r.right() - width)
		painter.setPen(Qt.PenStyle.NoPen)
		painter.setBrush(QColor(38, 32, 14, 220))
		painter.drawRoundedRect(QRectF(left, 2, width, 16), 3, 3)
		painter.setPen(QColor(AMBER))
		painter.drawText(QPointF(left + 6, 14), text)

	# -- interaction ---------------------------------------------------------

	def mousePressEvent(self, event) -> None:  # noqa: N802
		if event.button() != Qt.MouseButton.LeftButton:
			return
		pos = event.position()
		r = self._plot_rect()
		if not r.contains(pos):
			return
		left_x, right_x, line_x = self._edge_positions()
		if abs(pos.x() - left_x) <= 8:
			self._drag = "left"
		elif abs(pos.x() - right_x) <= 8:
			self._drag = "right"
		elif abs(pos.x() - line_x) <= 6:
			self._drag = "line"
		else:
			self._drag = None
			self._emit_tune(pos.x())
		self.update()

	def mouseMoveEvent(self, event) -> None:  # noqa: N802
		pos = event.position()
		if self._drag in ("left", "right"):
			selected_offset = self._selected_hz - self._center_hz
			offset = self._offset_at_x(pos.x())
			half = abs(offset - selected_offset)
			bandwidth = min(max(2.0 * half, self.MIN_BW), self.MAX_BW)
			if abs(bandwidth - self._bandwidth_hz) >= 10.0:
				self._bandwidth_hz = bandwidth
				self.update()
				self.bandwidthChanged.emit(bandwidth)
			return

		if self._drag == "line":
			self._emit_tune(pos.x())
			return

		left_x, right_x, line_x = self._edge_positions()
		near = (
			abs(pos.x() - left_x) <= 8
			or abs(pos.x() - right_x) <= 8
			or abs(pos.x() - line_x) <= 6
		)
		self.setCursor(
			Qt.CursorShape.SizeHorCursor if near else Qt.CursorShape.CrossCursor
		)

	def mouseReleaseEvent(self, event) -> None:  # noqa: N802
		self._drag = None
		self.update()

	def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
		if event.button() != Qt.MouseButton.LeftButton:
			return
		if self._plot_rect().contains(event.position()):
			self.recenterRequested.emit()


class RadioWindow(QMainWindow):
	def __init__(self):
		super().__init__()
		self.messages: queue.Queue = queue.Queue()
		self.worker: RadioWorker | None = None
		self.settings = QSettings("radio_rtl_sdr", "radio")
		self._migrate_settings()
		self._updating = False
		self._running = False

		self.selected_hz = DEFAULTS["frequency_mhz"] * 1e6
		self.center_hz = self.selected_hz
		self.bandwidth_hz = DEFAULTS["bandwidth_hz"]

		self.setWindowTitle("RTL-SDR FM / AM Radio")
		self.resize(1280, 850)
		self.setMinimumSize(1020, 660)

		self._build_ui()
		self._load_settings()

		self._save_timer = QTimer(self)
		self._save_timer.setSingleShot(True)
		self._save_timer.setInterval(800)
		self._save_timer.timeout.connect(self._save_settings)

		self._connect_signals()
		self._sync_lowpass()
		self._sync_limits()
		self._update_info()

		self.timer = QTimer(self)
		self.timer.setInterval(50)
		self.timer.timeout.connect(self._poll)
		self.timer.start()

	# -- UI construction -----------------------------------------------------

	def _build_ui(self) -> None:
		central = QWidget()
		self.setCentralWidget(central)
		root = QHBoxLayout(central)
		root.setContentsMargins(14, 14, 14, 14)
		root.setSpacing(14)

		left = QWidget()
		left.setFixedWidth(392)
		left_layout = QVBoxLayout(left)
		left_layout.setContentsMargins(2, 2, 8, 2)
		left_layout.setSpacing(10)
		root.addWidget(left)

		title = QLabel("RTL-SDR Radio")
		title.setObjectName("appTitle")
		left_layout.addWidget(title)
		subtitle = QLabel("real time FM / AM demodulation")
		subtitle.setObjectName("appSubtitle")
		left_layout.addWidget(subtitle)

		# only the option groups scroll; Start/Stop stay visible
		scroll = QScrollArea()
		scroll.setWidgetResizable(True)
		scroll.setFrameShape(QFrame.Shape.NoFrame)
		scroll.setHorizontalScrollBarPolicy(
			Qt.ScrollBarPolicy.ScrollBarAlwaysOff
		)
		left_layout.addWidget(scroll, 1)

		content = QWidget()
		content_layout = QVBoxLayout(content)
		content_layout.setContentsMargins(0, 0, 4, 0)
		content_layout.setSpacing(12)
		content_layout.addWidget(self._build_receiver_group())
		content_layout.addWidget(self._build_audio_group())
		content_layout.addStretch(1)
		scroll.setWidget(content)

		left_layout.addWidget(self._build_controls())

		right = QWidget()
		right_layout = QVBoxLayout(right)
		right_layout.setContentsMargins(0, 0, 0, 0)
		right_layout.setSpacing(8)

		header = QHBoxLayout()
		spectrum_title = QLabel("Spectrum")
		spectrum_title.setObjectName("sectionTitle")
		header.addWidget(spectrum_title)
		span_label = QLabel("± 1 MHz panadapter")
		span_label.setObjectName("muted")
		header.addWidget(span_label)
		header.addStretch(1)
		self.tune_label = QLabel("")
		self.tune_label.setObjectName("tuneInfo")
		header.addWidget(self.tune_label)
		right_layout.addLayout(header)

		self.spectrum = SpectrumWidget()
		self.spectrum.set_view(self.center_hz, self.selected_hz, self.bandwidth_hz)
		self.spectrum.set_bandwidth(self.bandwidth_hz)
		right_layout.addWidget(self.spectrum, 1)

		root.addWidget(right, 1)

		# use a dot as decimal separator, matching the spectrum axis labels
		for spin in (
			self.device_spin, self.freq_spin, self.bandwidth_spin,
			self.gain_spin, self.ppm_spin, self.cutoff_spin,
		):
			spin.setLocale(QLocale.c())

	# -- persistent settings -------------------------------------------------

	def _migrate_settings(self) -> None:
		"""Copy settings saved by the old radio_gui.py program once."""
		if self.settings.contains("receiver/frequency_mhz"):
			return
		old = QSettings("radio_rtl_sdr", "radio_gui")
		if not old.contains("receiver/frequency_mhz"):
			return
		for key in old.allKeys():
			self.settings.setValue(key, old.value(key))
		self.settings.sync()

	def _load_settings(self) -> None:
		s = self.settings

		def as_int(key: str, default: int) -> int:
			try:
				return int(s.value(key, default))
			except (TypeError, ValueError):
				return default

		def as_float(key: str, default: float) -> float:
			try:
				return float(s.value(key, default))
			except (TypeError, ValueError):
				return default

		def as_bool(key: str, default: bool) -> bool:
			value = s.value(key, default)
			if isinstance(value, bool):
				return value
			if isinstance(value, str):
				return value.strip().lower() in ("1", "true", "yes", "on")
			return bool(value)

		def clamp(value: float, low: float, high: float) -> float:
			return min(max(value, low), high)

		device = int(clamp(
			as_int("receiver/device", DEFAULTS["device_index"]), 0, 7
		))
		freq = clamp(
			as_float("receiver/frequency_mhz", DEFAULTS["frequency_mhz"]),
			24.0, 1766.0,
		)
		center = clamp(
			as_float("receiver/center_mhz", freq), 24.0, 1766.0
		)
		sample_rate = as_int(
			"receiver/sample_rate", DEFAULTS["sample_rate"]
		)
		sample_index = self.sample_combo.findData(sample_rate)
		if sample_index < 0:
			sample_index = self.sample_combo.findData(DEFAULTS["sample_rate"])
		if sample_index < 0:
			sample_index = 0
		bandwidth = clamp(
			as_float(
				"receiver/bandwidth_khz", DEFAULTS["bandwidth_hz"] / 1e3
			),
			20.0, 2000.0,
		)
		gain = clamp(
			as_float("receiver/gain", DEFAULTS["gain"]), 0.0, 50.0
		)
		ppm = int(clamp(
			as_int("receiver/ppm", DEFAULTS["ppm"]), -200, 200
		))
		volume = int(clamp(
			as_int("audio/volume", DEFAULTS["volume"]), 0, 500
		))
		adaptive = as_bool(
			"audio/adaptive", DEFAULTS["adaptive_sound"]
		)
		lowpass = as_bool("audio/lowpass", DEFAULTS["lowpass"])
		cutoff = clamp(
			as_float(
				"audio/cutoff_khz", DEFAULTS["lowpass_cutoff_hz"] / 1e3
			),
			5.0, 200.0,
		)
		demod = str(s.value("receiver/demod", DEFAULTS["demod"]))
		if demod not in ("fm", "am", "raw"):
			demod = DEFAULTS["demod"]

		self.selected_hz = freq * 1e6
		self.center_hz = center * 1e6
		self.bandwidth_hz = bandwidth * 1e3

		self.device_spin.setValue(device)
		self.sample_combo.setCurrentIndex(sample_index)
		self.freq_spin.setValue(freq)
		self.bandwidth_spin.setValue(bandwidth)
		self.gain_spin.setValue(gain)
		self.ppm_spin.setValue(ppm)
		self.volume_slider.setValue(volume)
		self.volume_label.setText(str(volume))
		self.adaptive_check.setChecked(adaptive)
		self.lowpass_check.setChecked(lowpass)
		self.cutoff_spin.setValue(cutoff)
		self.demod_combo.setCurrentIndex(
			max(0, self.demod_combo.findData(demod))
		)
		self.spectrum.set_view(
			self.center_hz, self.selected_hz, self.bandwidth_hz
		)
		self.spectrum.set_bandwidth(self.bandwidth_hz)

		geometry = s.value("window/geometry")
		if geometry is not None:
			self.restoreGeometry(geometry)

	def _save_settings(self) -> None:
		s = self.settings
		s.setValue("receiver/device", self.device_spin.value())
		s.setValue("receiver/frequency_mhz", self.selected_hz / 1e6)
		s.setValue("receiver/center_mhz", self.center_hz / 1e6)
		s.setValue(
			"receiver/sample_rate", int(self.sample_combo.currentData())
		)
		s.setValue("receiver/bandwidth_khz", self.bandwidth_hz / 1e3)
		s.setValue("receiver/gain", self.gain_spin.value())
		s.setValue("receiver/ppm", self.ppm_spin.value())
		s.setValue("receiver/demod", self.demod_combo.currentData())
		s.setValue("audio/volume", self.volume_slider.value())
		s.setValue("audio/adaptive", self.adaptive_check.isChecked())
		s.setValue("audio/lowpass", self.lowpass_check.isChecked())
		s.setValue("audio/cutoff_khz", self.cutoff_spin.value())
		s.setValue("window/geometry", self.saveGeometry())
		s.sync()

	def _schedule_save(self) -> None:
		timer = getattr(self, "_save_timer", None)
		if timer is not None:
			timer.start()

	@staticmethod
	def _form(group: QGroupBox) -> QFormLayout:
		form = QFormLayout(group)
		form.setContentsMargins(12, 20, 12, 12)
		form.setHorizontalSpacing(12)
		form.setVerticalSpacing(8)
		form.setLabelAlignment(
			Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
		)
		return form

	@staticmethod
	def _step_button(glyph: str, tip: str) -> QPushButton:
		button = QPushButton(glyph)
		button.setObjectName("stepButton")
		button.setToolTip(tip)
		button.setFixedSize(34, 30)
		button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
		button.setCursor(Qt.CursorShape.PointingHandCursor)
		button.setAutoRepeat(True)
		button.setAutoRepeatDelay(400)
		button.setAutoRepeatInterval(110)
		return button

	def _build_receiver_group(self) -> QGroupBox:
		group = QGroupBox("Receiver")
		form = self._form(group)

		self.device_spin = QSpinBox()
		self.device_spin.setRange(0, 7)
		self.device_spin.setValue(DEFAULTS["device_index"])
		form.addRow("Device", self.device_spin)

		self.freq_spin = QDoubleSpinBox()
		self.freq_spin.setRange(24.0, 1766.0)
		self.freq_spin.setDecimals(3)
		self.freq_spin.setSingleStep(0.2)
		self.freq_spin.setSuffix(" MHz")
		self.freq_spin.setKeyboardTracking(False)
		self.freq_spin.setValue(DEFAULTS["frequency_mhz"])

		self.down_button = self._step_button(
			"❮", "Tune 0.2 MHz down (hold to repeat)"
		)
		self.up_button = self._step_button(
			"❯", "Tune 0.2 MHz up (hold to repeat)"
		)
		freq_row = QWidget()
		freq_layout = QHBoxLayout(freq_row)
		freq_layout.setContentsMargins(0, 0, 0, 0)
		freq_layout.setSpacing(6)
		freq_layout.addWidget(self.down_button)
		freq_layout.addWidget(self.freq_spin, 1)
		freq_layout.addWidget(self.up_button)
		form.addRow("Frequency", freq_row)

		self.center_button = QPushButton("Center")
		form.addRow("", self.center_button)

		self.demod_combo = QComboBox()
		for label, key, tip in (
			("FM", "fm", "Frequency discriminator (broadcast FM)"),
			("AM", "am", "Envelope detector (amplitude modulation)"),
			("Raw (I)", "raw", "No demodulation - raw I channel"),
		):
			self.demod_combo.addItem(label, key)
			self.demod_combo.setItemData(
				self.demod_combo.count() - 1,
				tip,
				Qt.ItemDataRole.ToolTipRole,
			)
		self.demod_combo.setCurrentIndex(
			max(0, self.demod_combo.findData(DEFAULTS["demod"]))
		)
		form.addRow("Mode", self.demod_combo)

		self.sample_combo = QComboBox()
		for label, rate in SAMPLE_RATES:
			self.sample_combo.addItem(label, rate)
		index = self.sample_combo.findData(DEFAULTS["sample_rate"])
		self.sample_combo.setCurrentIndex(max(0, index))
		form.addRow("Sample rate", self.sample_combo)

		self.bandwidth_spin = QDoubleSpinBox()
		self.bandwidth_spin.setRange(20.0, 2000.0)
		self.bandwidth_spin.setDecimals(0)
		self.bandwidth_spin.setSingleStep(10.0)
		self.bandwidth_spin.setSuffix(" kHz")
		self.bandwidth_spin.setKeyboardTracking(False)
		self.bandwidth_spin.setValue(DEFAULTS["bandwidth_hz"] / 1e3)
		form.addRow("Bandwidth", self.bandwidth_spin)

		self.gain_spin = QDoubleSpinBox()
		self.gain_spin.setRange(0.0, 50.0)
		self.gain_spin.setDecimals(1)
		self.gain_spin.setSingleStep(0.5)
		self.gain_spin.setValue(DEFAULTS["gain"])
		self.gain_spin.setMinimumWidth(70)
		form.addRow("Gain", self.gain_spin)

		self.ppm_spin = QSpinBox()
		self.ppm_spin.setRange(-200, 200)
		self.ppm_spin.setValue(DEFAULTS["ppm"])
		form.addRow("PPM", self.ppm_spin)

		return group

	def _build_audio_group(self) -> QGroupBox:
		group = QGroupBox("Audio processing")
		form = self._form(group)

		self.volume_slider = QSlider(Qt.Orientation.Horizontal)
		self.volume_slider.setRange(0, 500)
		self.volume_slider.setValue(DEFAULTS["volume"])
		self.volume_slider.setToolTip(
			"FM: gain multiplier   •   AM / Raw: 50 = unity gain"
		)
		self.volume_label = QLabel(str(DEFAULTS["volume"]))
		self.volume_label.setObjectName("valueLabel")
		self.volume_label.setMinimumWidth(36)
		self.volume_label.setAlignment(
			Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
		)
		volume_row = QWidget()
		volume_layout = QHBoxLayout(volume_row)
		volume_layout.setContentsMargins(0, 0, 0, 0)
		volume_layout.setSpacing(8)
		volume_layout.addWidget(self.volume_slider, 1)
		volume_layout.addWidget(self.volume_label)
		form.addRow("Volume", volume_row)

		self.adaptive_check = QCheckBox("Adaptive sound (automatic volume)")
		self.adaptive_check.setChecked(DEFAULTS["adaptive_sound"])
		form.addRow(self.adaptive_check)

		self.lowpass_check = QCheckBox("Low pass filter")
		self.lowpass_check.setChecked(DEFAULTS["lowpass"])
		form.addRow(self.lowpass_check)

		self.cutoff_spin = QDoubleSpinBox()
		self.cutoff_spin.setRange(5.0, 200.0)
		self.cutoff_spin.setDecimals(0)
		self.cutoff_spin.setSingleStep(5.0)
		self.cutoff_spin.setSuffix(" kHz")
		self.cutoff_spin.setKeyboardTracking(False)
		self.cutoff_spin.setValue(DEFAULTS["lowpass_cutoff_hz"] / 1e3)
		form.addRow("Cutoff", self.cutoff_spin)

		return group

	def _build_controls(self) -> QWidget:
		widget = QWidget()
		layout = QVBoxLayout(widget)
		layout.setContentsMargins(0, 0, 0, 0)
		layout.setSpacing(8)

		button_row = QHBoxLayout()
		self.start_button = QPushButton("Start")
		self.start_button.setObjectName("startButton")
		self.stop_button = QPushButton("Stop")
		self.stop_button.setObjectName("stopButton")
		self.stop_button.setEnabled(False)
		button_row.addWidget(self.start_button)
		button_row.addWidget(self.stop_button)
		layout.addLayout(button_row)

		self.level_bar = QProgressBar()
		self.level_bar.setRange(0, 1000)
		self.level_bar.setValue(0)
		self.level_bar.setTextVisible(False)
		self.level_bar.setFixedHeight(7)
		layout.addWidget(self.level_bar)

		self.status_label = QLabel("Stopped")
		self.status_label.setObjectName("status")
		self.status_label.setWordWrap(True)
		self.status_label.setMinimumHeight(34)
		self.status_label.setAlignment(
			Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
		)
		layout.addWidget(self.status_label)
		return widget


	# -- signals -------------------------------------------------------------

	def _connect_signals(self) -> None:
		self.start_button.clicked.connect(self._on_start)
		self.stop_button.clicked.connect(self._on_stop)

		self.device_spin.valueChanged.connect(self._push)
		self.freq_spin.valueChanged.connect(self._on_freq_spin)
		self.down_button.clicked.connect(lambda: self._nudge(-0.2))
		self.up_button.clicked.connect(lambda: self._nudge(0.2))
		self.center_button.clicked.connect(self._recenter)
		self.demod_combo.currentIndexChanged.connect(self._on_demod)
		self.sample_combo.currentIndexChanged.connect(self._on_sample_rate)
		self.bandwidth_spin.valueChanged.connect(self._on_bandwidth_spin)

		self.gain_spin.valueChanged.connect(self._push)
		self.ppm_spin.valueChanged.connect(self._push)

		self.volume_slider.valueChanged.connect(self._on_volume)
		self.adaptive_check.toggled.connect(self._push)
		self.lowpass_check.toggled.connect(self._on_lowpass)
		self.cutoff_spin.valueChanged.connect(self._push)

		self.spectrum.frequencyClicked.connect(self._on_spectrum_tune)
		self.spectrum.bandwidthChanged.connect(self._on_bandwidth_drag)
		self.spectrum.recenterRequested.connect(self._recenter)

	# -- tuning --------------------------------------------------------------

	def _max_offset(self) -> float:
		sample_rate = int(self.sample_combo.currentData())
		return min(SPAN_HZ, max(50e3, sample_rate / 2.0 - 30e3))

	def _set_selected(self, hz: float, force_center: bool = False) -> None:
		hz = min(max(hz, 24e6), 1766e6)
		if force_center or abs(hz - self.center_hz) > self._max_offset():
			self.center_hz = hz
		self.selected_hz = hz
		self._refresh_view()
		self._push()

	def _refresh_view(self) -> None:
		self._updating = True
		try:
			self.freq_spin.setValue(self.selected_hz / 1e6)
			self.bandwidth_spin.setValue(self.bandwidth_hz / 1e3)
		finally:
			self._updating = False
		self.spectrum.set_view(
			self.center_hz, self.selected_hz, self.bandwidth_hz
		)
		self.spectrum.set_bandwidth(self.bandwidth_hz)
		self._update_info()

	def _update_info(self) -> None:
		mode = self.demod_combo.currentData() or "fm"
		self.tune_label.setText(
			f"Selected {self.selected_hz / 1e6:.3f} MHz"
			f"   •   Center {self.center_hz / 1e6:.3f} MHz"
			f"   •   {self.bandwidth_hz / 1e3:.0f} kHz"
			f"   •   {mode.upper()}"
		)

	def _on_freq_spin(self, value: float) -> None:
		if self._updating:
			return
		self._set_selected(value * 1e6, force_center=True)

	def _nudge(self, delta_mhz: float) -> None:
		self._set_selected(self.selected_hz + delta_mhz * 1e6)

	def _on_spectrum_tune(self, hz: float) -> None:
		# the widget already clamps to the usable part of the spectrum
		self._set_selected(hz)

	def _recenter(self) -> None:
		self.center_hz = self.selected_hz
		self._refresh_view()
		self._push()

	def _on_sample_rate(self, index: int) -> None:
		if index < 0:
			return
		self._sync_limits()
		self._push()

	def _on_demod(self, index: int) -> None:
		self._update_info()
		self._push()

	def _sync_limits(self) -> None:
		sample_rate = int(self.sample_combo.currentData())
		half = min(SPAN_HZ, max(50e3, sample_rate / 2.0 - 30e3))
		self.spectrum.set_available_half_span(half)
		if abs(self.selected_hz - self.center_hz) > half:
			self.center_hz = self.selected_hz
			self._refresh_view()

	# -- bandwidth -----------------------------------------------------------

	def _on_bandwidth_spin(self, value: float) -> None:
		if self._updating:
			return
		self.bandwidth_hz = value * 1e3
		self.spectrum.set_bandwidth(self.bandwidth_hz)
		self._update_info()
		self._push()

	def _on_bandwidth_drag(self, bandwidth_hz: float) -> None:
		self.bandwidth_hz = min(max(bandwidth_hz, 20e3), 2e6)
		self._updating = True
		try:
			self.bandwidth_spin.setValue(self.bandwidth_hz / 1e3)
		finally:
			self._updating = False
		self._update_info()
		self._push()

	# -- options -------------------------------------------------------------

	def _on_volume(self, value: int) -> None:
		self.volume_label.setText(str(value))
		self._push()

	def _sync_lowpass(self) -> None:
		self.cutoff_spin.setEnabled(self.lowpass_check.isChecked())

	def _on_lowpass(self, checked: bool) -> None:
		self.cutoff_spin.setEnabled(checked)
		self._push()

	def _config(self) -> dict:
		return {
			"device_index": self.device_spin.value(),
			"frequency_mhz": self.selected_hz / 1e6,
			"center_frequency_mhz": self.center_hz / 1e6,
			"sample_rate": int(self.sample_combo.currentData()),
			"bandwidth_hz": self.bandwidth_hz,
			"demod": self.demod_combo.currentData() or "fm",
			"ppm": self.ppm_spin.value(),
			"gain": self.gain_spin.value(),
			"volume": float(self.volume_slider.value()),
			"adaptive_sound": self.adaptive_check.isChecked(),
			"lowpass": self.lowpass_check.isChecked(),
			"lowpass_cutoff_hz": self.cutoff_spin.value() * 1e3,
		}

	def _push(self, *args) -> None:
		self._schedule_save()
		if self.worker is not None:
			self.worker.update(self._config())

	# -- streaming -----------------------------------------------------------

	def _on_start(self) -> None:
		if self.worker is not None:
			return
		self._sync_limits()
		self.spectrum.reset()
		self._save_settings()
		self.worker = RadioWorker(self._config(), self.messages)
		self._running = True
		self.start_button.setEnabled(False)
		self.stop_button.setEnabled(True)
		self.device_spin.setEnabled(False)
		self.sample_combo.setEnabled(False)
		self.status_label.setText("Starting...")
		self.worker.start()

	def _on_stop(self) -> None:
		if self.worker is None:
			return
		self.stop_button.setEnabled(False)
		self.status_label.setText("Stopping...")
		self.worker.stop()

	def _poll(self) -> None:
		spectrum = None
		try:
			while True:
				kind, payload = self.messages.get_nowait()
				if kind == MESSAGES_LEVEL:
					value = min(1.0, float(payload) * 3.0)
					self.level_bar.setValue(int(value * 1000))
				elif kind == MESSAGES_SPECTRUM:
					spectrum = payload
				elif kind == MESSAGES_STATUS:
					self.status_label.setText(str(payload))
				elif kind == MESSAGES_ERROR:
					self.status_label.setText("Error")
					QMessageBox.critical(self, "Radio error", str(payload))
				elif kind == MESSAGES_STOPPED:
					self.worker = None
					self._running = False
					self.start_button.setEnabled(True)
					self.stop_button.setEnabled(False)
					self.device_spin.setEnabled(True)
					self.sample_combo.setEnabled(True)
					self.status_label.setText("Stopped")
					self.level_bar.setValue(0)
		except queue.Empty:
			pass

		if spectrum is not None:
			self.spectrum.set_spectrum(spectrum)

	def closeEvent(self, event) -> None:  # noqa: N802
		self.timer.stop()
		self._save_timer.stop()
		self._save_settings()
		if self.worker is not None:
			self.worker.stop()
			self.worker.join(timeout=3.0)
		event.accept()


# ---------------------------------------------------------------------------
# dark theme
# ---------------------------------------------------------------------------

STYLESHEET = """
QWidget {
	background-color: #12151b;
	color: #c9d3e0;
	font-family: "Segoe UI";
	font-size: 9pt;
}
QMainWindow { background: #12151b; }
QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: #12151b; width: 10px; margin: 0; }
QScrollBar::handle:vertical { background: #2b3442; min-height: 24px; border-radius: 5px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QGroupBox {
	background-color: #171c24;
	border: 1px solid #28313d;
	border-radius: 9px;
	margin-top: 12px;
	padding-top: 6px;
}
QGroupBox::title {
	subcontrol-origin: margin;
	left: 12px;
	padding: 0 4px;
	color: #8fa1b8;
	font-weight: 600;
}
QLabel#appTitle { font-size: 16pt; font-weight: 600; color: #e8eef6; }
QLabel#appSubtitle { color: #6f7d90; }
QLabel#sectionTitle { font-size: 12pt; font-weight: 600; color: #e8eef6; }
QLabel#muted { color: #6f7d90; }
QLabel#note { color: #6f7d90; font-size: 8pt; }
QLabel#status { color: #8fa1b8; }
QLabel#tuneInfo { color: #9fb0c4; }
QLabel#valueLabel { color: #9fb0c4; }
QPushButton {
	background-color: #242b36;
	border: 1px solid #303a48;
	border-radius: 6px;
	padding: 6px 10px;
	color: #c9d3e0;
}
QPushButton:hover { background-color: #2c3644; }
QPushButton:pressed { background-color: #1d242e; }
QPushButton:disabled { color: #5d6878; background-color: #1a1f27; border-color: #232b36; }
QPushButton#stepButton {
	background-color: #202833;
	border: 1px solid #33404f;
	border-radius: 8px;
	padding: 0px 0px 1px 0px;
	font-size: 12pt;
	color: #7fd8e8;
}
QPushButton#stepButton:hover {
	background-color: #2a3a49;
	border-color: #4ec9e0;
	color: #a9ecf7;
}
QPushButton#stepButton:pressed {
	background-color: #17303a;
	border-color: #4ec9e0;
	color: #ffffff;
}
QPushButton#startButton {
	background-color: #1d6b58;
	border-color: #2b8f78;
	color: #e9fff9;
	font-weight: 600;
}
QPushButton#startButton:hover { background-color: #237d67; }
QPushButton#startButton:disabled { background-color: #1a2b27; color: #5d7a72; border-color: #27443c; }
QPushButton#stopButton {
	background-color: #3a2730;
	border-color: #5a3444;
	color: #f0dbe3;
}
QPushButton#stopButton:hover { background-color: #4a2f3b; }
QPushButton#stopButton:disabled { background-color: #241d22; color: #6d5a63; border-color: #33272e; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
	background-color: #1b212a;
	border: 1px solid #303a48;
	border-radius: 5px;
	padding: 4px 7px;
	color: #d7e0ea;
	selection-background-color: #2b6f86;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
	border-color: #4ec9e0;
}
QComboBox::drop-down { border: none; width: 18px; }
QComboBox QAbstractItemView {
	background-color: #1b212a;
	border: 1px solid #303a48;
	selection-background-color: #2b6f86;
	selection-color: #ffffff;
	outline: none;
}
QCheckBox { spacing: 8px; }
QCheckBox::indicator {
	width: 14px;
	height: 14px;
	border: 1px solid #3a4656;
	border-radius: 3px;
	background-color: #1b212a;
}
QCheckBox::indicator:hover { border-color: #4ec9e0; }
QCheckBox::indicator:checked { background-color: #4ec9e0; border-color: #4ec9e0; }
QCheckBox::indicator:checked:disabled { background-color: #2c4b54; border-color: #2c4b54; }
QSlider::groove:horizontal { height: 4px; background: #2b3442; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #4ec9e0; border-radius: 2px; }
QSlider::handle:horizontal {
	background: #d8eef4;
	width: 14px;
	margin: -6px 0;
	border-radius: 7px;
}
QProgressBar { background-color: #1b212a; border: 1px solid #28313d; border-radius: 3px; }
QProgressBar::chunk { background-color: #4ec9e0; border-radius: 2px; }
"""


def _dark_palette() -> QPalette:
	palette = QPalette()
	roles = {
		QPalette.ColorRole.Window: "#12151b",
		QPalette.ColorRole.WindowText: "#c9d3e0",
		QPalette.ColorRole.Base: "#1b212a",
		QPalette.ColorRole.AlternateBase: "#202632",
		QPalette.ColorRole.ToolTipBase: "#1f2630",
		QPalette.ColorRole.ToolTipText: "#d7e0ea",
		QPalette.ColorRole.Text: "#d7e0ea",
		QPalette.ColorRole.Button: "#242b36",
		QPalette.ColorRole.ButtonText: "#c9d3e0",
		QPalette.ColorRole.BrightText: "#ffffff",
		QPalette.ColorRole.Link: "#4ec9e0",
		QPalette.ColorRole.Highlight: "#2b6f86",
		QPalette.ColorRole.HighlightedText: "#ffffff",
		QPalette.ColorRole.PlaceholderText: "#6b7688",
	}
	for role, color in roles.items():
		palette.setColor(role, QColor(color))
	for role in (
		QPalette.ColorRole.WindowText,
		QPalette.ColorRole.Text,
		QPalette.ColorRole.ButtonText,
	):
		palette.setColor(QPalette.ColorGroup.Disabled, role, QColor("#5d6878"))
	return palette


def main() -> None:
	app = QApplication(sys.argv)
	app.setStyle("Fusion")
	app.setPalette(_dark_palette())
	app.setStyleSheet(STYLESHEET)
	window = RadioWindow()
	window.show()
	sys.exit(app.exec())


if __name__ == "__main__":
	main()

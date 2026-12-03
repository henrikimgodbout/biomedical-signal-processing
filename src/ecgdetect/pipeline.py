"""Heartbeat detection by template matching, and evaluation against expert annotations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

from .xcorr import _window_norms, ncc_fft

# Annotation symbols that mark a heartbeat in the MIT-BIH databases (rhythm and
# signal-quality labels such as '+' or '~' are not beats).
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")


def load_record(path: str | Path, channel: int = 0):
    """Read a WFDB record and its beat annotations.

    Returns (signal_mV, fs_hz, beat_samples).
    """
    import wfdb

    path = str(path)
    record = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, "atr")
    beats = np.array([s for s, sym in zip(ann.sample, ann.symbol) if sym in BEAT_SYMBOLS])
    return record.p_signal[:, channel], float(record.fs), beats


def bandpass(signal, fs, low_hz=5.0, high_hz=15.0, order=2):
    """Zero-phase Butterworth band-pass that keeps the QRS complex and removes
    baseline wander and high-frequency noise."""
    b, a = butter(order, [low_hz / (fs / 2), high_hz / (fs / 2)], btype="band")
    return filtfilt(b, a, signal)


def build_template(filtered, fs, calibration_s=10.0, half_width_s=0.06):
    """Average QRS shape from the first `calibration_s` seconds.

    R peaks in the calibration segment are found with a simple amplitude
    threshold (no annotations are used), then windows around them are averaged.
    Returns (template, offset) where offset is the R-peak position inside the template.
    """
    seg = filtered[: int(calibration_s * fs)]
    peaks, _ = find_peaks(seg, height=0.5 * seg.max(), distance=int(0.3 * fs))
    half = int(half_width_s * fs)
    peaks = peaks[(peaks >= half) & (peaks + half < seg.size)]
    windows = np.stack([seg[p - half:p + half + 1] for p in peaks])
    return windows.mean(axis=0), half


def relative_amplitude(filtered, template):
    """Size of each signal window relative to the template (1 = same size)."""
    m = len(template)
    t = np.asarray(template, dtype=float)
    return _window_norms(np.asarray(filtered, dtype=float), m, np) / np.linalg.norm(t - t.mean())


def detect_beats(filtered, template, offset, fs, threshold=0.7, min_amplitude=0.3,
                 refractory_s=0.25, correlate=ncc_fft):
    """Locate beats where the correlation exceeds `threshold`.

    Normalized correlation ignores amplitude, so small waves with a QRS-like
    shape (for example parts of T waves) can also score highly. Windows smaller
    than `min_amplitude` times the template are therefore ignored. Peaks closer
    than `refractory_s` are merged, since a heart cannot beat faster than about
    240 bpm.

    Returns (beat_samples, correlation).
    """
    corr = correlate(filtered, template)
    gated = np.where(relative_amplitude(filtered, template) >= min_amplitude, corr, 0.0)
    starts, _ = find_peaks(gated, height=threshold, distance=int(refractory_s * fs))
    return starts + offset, corr


@dataclass
class Score:
    true_positives: int
    false_positives: int
    false_negatives: int

    @property
    def sensitivity(self):
        return self.true_positives / (self.true_positives + self.false_negatives)

    @property
    def ppv(self):
        return self.true_positives / (self.true_positives + self.false_positives)


def compare(detected, reference, fs, tolerance_s=0.15) -> Score:
    """Match detections to reference beats one-to-one within +/- tolerance (150 ms,
    as in the ANSI/AAMI EC57 standard for beat detectors)."""
    tol = int(round(tolerance_s * fs))
    detected = np.sort(np.asarray(detected))
    used = np.zeros(detected.size, dtype=bool)
    tp = 0
    for r in np.sort(reference):
        lo, hi = np.searchsorted(detected, [r - tol, r + tol + 1])
        candidates = [k for k in range(lo, hi) if not used[k]]
        if candidates:
            k = min(candidates, key=lambda k: abs(detected[k] - r))
            used[k] = True
            tp += 1
    return Score(tp, int((~used).sum()), int(reference.size - tp))

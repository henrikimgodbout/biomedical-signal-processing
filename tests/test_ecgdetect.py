import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecgdetect import (bandpass, build_template, compare, detect_beats,  # noqa: E402
                       load_record, ncc_fft, ncc_loop, ncc_matrix)


@pytest.fixture(scope="module")
def record():
    signal, fs, beats = load_record(ROOT / "data" / "mitdb" / "100")
    return signal, fs, beats


def test_three_correlation_methods_agree():
    rng = np.random.default_rng(1)
    x = rng.normal(size=3000)
    t = rng.normal(size=40)
    ref = ncc_loop(x, t)
    assert np.allclose(ncc_matrix(x, t), ref, atol=1e-9)
    assert np.allclose(ncc_fft(x, t), ref, atol=1e-9)


def test_correlation_is_one_at_an_exact_copy():
    rng = np.random.default_rng(2)
    t = rng.normal(size=30)
    x = np.r_[rng.normal(size=100), 3.0 * t + 5.0, rng.normal(size=100)]  # scaled and shifted copy
    corr = ncc_fft(x, t)
    assert np.argmax(corr) == 100
    assert corr[100] == pytest.approx(1.0, abs=1e-9)


def test_compare_counts_matches_within_tolerance():
    ref = np.array([100, 500, 900])
    det = np.array([110, 480, 2000])  # two hits within 150 ms at 360 Hz, one false alarm
    s = compare(det, ref, fs=360)
    assert (s.true_positives, s.false_positives, s.false_negatives) == (2, 1, 1)


def test_detection_on_record_100(record):
    signal, fs, beats = record
    filtered = bandpass(signal, fs)
    template, offset = build_template(filtered, fs)
    detected, _ = detect_beats(filtered, template, offset, fs)
    cal = int(10 * fs)
    s = compare(detected[detected >= cal], beats[beats >= cal], fs)
    assert s.sensitivity > 0.99
    assert s.ppv > 0.99

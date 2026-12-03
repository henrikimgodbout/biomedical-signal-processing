"""Detect heartbeats in MIT-BIH record 100, score them against the expert annotations
and make the figures used in the README.

    python run_detection.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ecgdetect import bandpass, build_template, compare, detect_beats, load_record  # noqa: E402
from ecgdetect.pipeline import relative_amplitude  # noqa: E402

FIG = ROOT / "figures"
CALIBRATION_S = 10.0  # first 10 s are used to build the template and excluded from scoring


def evaluate(signal, fs, beats, **kwargs):
    filtered = bandpass(signal, fs)
    template, offset = build_template(filtered, fs, calibration_s=CALIBRATION_S)
    detected, corr = detect_beats(filtered, template, offset, fs, **kwargs)
    cal = int(CALIBRATION_S * fs)
    score = compare(detected[detected >= cal], beats[beats >= cal], fs)
    return score, filtered, template, offset, detected, corr


def main() -> None:
    FIG.mkdir(exist_ok=True)
    signal, fs, beats = load_record(ROOT / "data" / "mitdb" / "100")
    score, filtered, template, offset, detected, corr = evaluate(signal, fs, beats)
    print(f"Record 100: {signal.size / fs / 60:.1f} min at {fs:.0f} Hz, {beats.size} annotated beats")
    print(f"Scored beats (after the {CALIBRATION_S:.0f} s calibration segment): "
          f"{score.true_positives + score.false_negatives}")
    print(f"True positives {score.true_positives}, false positives {score.false_positives}, "
          f"false negatives {score.false_negatives}")
    print(f"Sensitivity {score.sensitivity:.4f}, positive predictive value {score.ppv:.4f}")

    # Figure 1: the processing steps on a 6-second excerpt
    t0, t1 = int(20 * fs), int(26 * fs)
    t = np.arange(t0, t1) / fs
    fig, ax = plt.subplots(3, 1, figsize=(9, 6), sharex=True)
    ax[0].plot(t, signal[t0:t1], color="#1f4e79", lw=1)
    ax[0].set_ylabel("Raw ECG (mV)")
    ax[1].plot(t, filtered[t0:t1], color="#1f4e79", lw=1)
    ax[1].set_ylabel("Band-pass\n5–15 Hz")
    c = corr[t0 - offset:t1 - offset]
    big = relative_amplitude(filtered, template)[t0 - offset:t1 - offset] >= 0.3
    ax[2].plot(t, c, color="#9aa5b1", lw=0.8, label="all windows")
    ax[2].plot(t, np.where(big, c, np.nan), color="#2a9d8f", lw=1.6,
               label="windows at least 30% of template size")
    ax[2].axhline(0.7, color="#c0392b", ls="--", lw=1, label="threshold 0.7")
    ax[2].set_ylabel("Correlation\nwith template")
    ax[2].set_xlabel("Time (s)")
    for k, (src, color, marker, label) in enumerate([
            (beats, "#e76f51", "v", "cardiologist annotation"),
            (detected, "#264653", "o", "detected")]):
        sel = src[(src >= t0) & (src < t1)]
        ax[0].plot(sel / fs, signal[sel] + 0.25 + 0.15 * k, marker, color=color, ms=6, ls="none", label=label)
    ax[0].legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax[2].legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.tight_layout()
    fig.savefig(FIG / "pipeline_steps.png", dpi=150)
    plt.close(fig)

    # Figure 2: the template
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot((np.arange(template.size) - offset) / fs * 1000, template, color="#1f4e79", lw=2)
    ax.set_xlabel("Time from R peak (ms)")
    ax.set_ylabel("Filtered amplitude (mV)")
    ax.set_title("Template: mean QRS from first 10 s")
    fig.tight_layout()
    fig.savefig(FIG / "template.png", dpi=150)
    plt.close(fig)

    # Figure 3: robustness to added white noise
    rng = np.random.default_rng(0)
    snrs = [20, 10, 5, 2, 0]
    se, ppv = [], []
    power = np.mean(signal ** 2)
    for snr in snrs:
        noise = rng.normal(0, np.sqrt(power / 10 ** (snr / 10)), signal.size)
        s = evaluate(signal + noise, fs, beats)[0]
        se.append(100 * s.sensitivity)
        ppv.append(100 * s.ppv)
        print(f"SNR {snr:>2} dB: sensitivity {s.sensitivity:.3f}, PPV {s.ppv:.3f}")
    fig, ax = plt.subplots(figsize=(5.5, 3.3))
    ax.plot(snrs, se, "o-", color="#1f4e79", label="Sensitivity")
    ax.plot(snrs, ppv, "s--", color="#e76f51", label="Positive predictive value")
    ax.set_xlabel("Signal-to-noise ratio (dB)")
    ax.set_ylabel("%")
    ax.invert_xaxis()
    ax.set_title("Performance as white noise is added")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "noise_robustness.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

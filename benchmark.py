"""Runtime of the three cross-correlation implementations as the signal gets longer.

    python benchmark.py

All three return the same correlation (checked here and in tests/). Times are
the best of three runs on whatever machine runs the script.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ecgdetect import bandpass, build_template, load_record, ncc_fft, ncc_loop, ncc_matrix  # noqa: E402

DURATIONS_MIN = [0.5, 2, 5, 15, 30]
LOOP_MAX_MIN = 30


def best_of(fn, *args, repeats=3):
    best = np.inf
    for _ in range(repeats):
        t = time.perf_counter()
        out = fn(*args)
        best = min(best, time.perf_counter() - t)
    return best, out


def main() -> None:
    signal, fs, _ = load_record(ROOT / "data" / "mitdb" / "100")
    filtered = bandpass(signal, fs)
    template, _ = build_template(filtered, fs)
    rows = []
    for minutes in DURATIONS_MIN:
        x = filtered[: int(minutes * 60 * fs)]
        t_mat, r_mat = best_of(ncc_matrix, x, template)
        t_fft, r_fft = best_of(ncc_fft, x, template)
        if minutes <= LOOP_MAX_MIN:
            t_loop, r_loop = best_of(ncc_loop, x, template, repeats=1)
            assert np.allclose(r_loop, r_fft, atol=1e-8)
        else:
            t_loop = np.nan
        assert np.allclose(r_mat, r_fft, atol=1e-8)
        rows.append((minutes, x.size, t_loop, t_mat, t_fft))
        print(f"{minutes:5.1f} min ({x.size:>7} samples): loop {t_loop:7.3f} s | "
              f"matrix {t_mat:7.4f} s | FFT {t_fft:7.4f} s")

    rows = np.array(rows)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for col, label, style in [(2, "Python loop", "o-"), (3, "Matrix (vectorized)", "s-"), (4, "FFT", "^-")]:
        ax.plot(rows[:, 0], rows[:, col], style, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("ECG length (minutes at 360 Hz)")
    ax.set_ylabel("Runtime (s)")
    ax.set_title("Same correlation, three implementations (CPU)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "cpu_benchmark.png", dpi=150)
    plt.close(fig)
    speedup = rows[-1, 2] / rows[-1, 3]
    print(f"Matrix method is {speedup:.0f}x faster than the loop on the full record.")


if __name__ == "__main__":
    main()

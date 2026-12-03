"""Normalized cross-correlation between an ECG signal and a heartbeat template.

For every position i, the template (length m) is compared with the signal
window x[i : i + m]:

    ncc[i] = sum((x_w - mean(x_w)) * (t - mean(t))) / (m * std(x_w) * std(t))

ncc is 1 where the window has exactly the template's shape, regardless of
amplitude or baseline offset, which makes thresholding easier than with a raw
dot product.

Three implementations give the same answer:

* ``ncc_loop``   - one window at a time in a Python loop (the starting point
                   of the original course assignment).
* ``ncc_matrix`` - all windows at once: the signal is viewed as an
                   (n - m + 1) x m matrix of windows and multiplied by the
                   template vector.
* ``ncc_fft``    - the correlation computed with the FFT, O(n log n).

``ncc_matrix`` and ``ncc_fft`` take an array module ``xp`` so the same code
runs on a GPU with CuPy (``xp=cupy``) as well as on the CPU with NumPy.
"""

from __future__ import annotations

import numpy as np


def _prepare_template(template, xp):
    t = xp.asarray(template, dtype=xp.float64)
    t = t - t.mean()
    return t / xp.sqrt(xp.sum(t * t))  # zero mean, unit norm


def _window_norms(x, m, xp):
    """Centred L2 norm of every length-m window, from cumulative sums."""
    c1 = xp.concatenate([xp.zeros(1, dtype=x.dtype), xp.cumsum(x)])
    c2 = xp.concatenate([xp.zeros(1, dtype=x.dtype), xp.cumsum(x * x)])
    s1 = c1[m:] - c1[:-m]
    s2 = c2[m:] - c2[:-m]
    var_m = s2 - s1 * s1 / m  # sum of squared deviations
    return xp.sqrt(xp.clip(var_m, 1e-12, None))


def ncc_loop(signal, template) -> np.ndarray:
    """Reference implementation: explicit loop over every window (NumPy only)."""
    x = np.asarray(signal, dtype=np.float64)
    t = _prepare_template(template, np)
    m = t.size
    out = np.empty(x.size - m + 1)
    for i in range(out.size):
        w = x[i:i + m]
        w = w - w.mean()
        norm = np.sqrt(np.dot(w, w))
        out[i] = np.dot(w, t) / norm if norm > 1e-6 else 0.0
    return out


def ncc_matrix(signal, template, xp=np):
    """All windows at once as a matrix-vector product."""
    x = xp.asarray(signal, dtype=xp.float64)
    t = _prepare_template(template, xp)
    m = t.size
    if xp is np:
        windows = np.lib.stride_tricks.sliding_window_view(x, m)
    else:  # CuPy
        windows = xp.lib.stride_tricks.sliding_window_view(x, m)
    # Because t has zero mean, sum(w * t) == sum((w - mean(w)) * t).
    num = windows @ t
    return num / _window_norms(x, m, xp)


def ncc_fft(signal, template, xp=np):
    """Correlation via the FFT: O(n log n) instead of O(n * m)."""
    x = xp.asarray(signal, dtype=xp.float64)
    t = _prepare_template(template, xp)
    m, n = t.size, x.size
    size = 1 << int(np.ceil(np.log2(n + m - 1)))
    spec = xp.fft.rfft(x, size) * xp.conj(xp.fft.rfft(t, size))
    num = xp.fft.irfft(spec, size)[: n - m + 1]
    return num / _window_norms(x, m, xp)

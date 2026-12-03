"""Template-matching heartbeat detection for ECG signals."""

from .xcorr import ncc_fft, ncc_loop, ncc_matrix
from .pipeline import bandpass, build_template, compare, detect_beats, load_record

__all__ = ["ncc_loop", "ncc_matrix", "ncc_fft", "bandpass", "build_template",
           "detect_beats", "compare", "load_record"]

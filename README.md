# Biomedical Signal Processing: ECG Heartbeat Detection

Finds every heartbeat in a 30-minute ECG by matching it against a template of one heartbeat, then checks the result against a cardiologist's annotations.

<img src="figures/pipeline_steps.png" width="720" alt="Raw ECG, band-pass filtered ECG and template correlation with detected beats">

**Result on MIT-BIH record 100:** all 2,260 scored beats found, with 1 false detection (**sensitivity 100%, positive predictive value 99.96%**).

```bash
pip install -r requirements.txt
python -m pytest           # 4 tests
python run_detection.py    # detection, scoring and figures
python benchmark.py        # runtime of the three implementations
```

## Background

An ECG records the heart's electrical activity, and each heartbeat produces a sharp spike called the QRS complex. Finding those spikes reliably is the first step for heart-rate monitoring, arrhythmia analysis and most wearable heart monitors.

This project rebuilds a BMEG 257 (UBC) assignment on template matching. The original course data isn't public, so this version uses an openly licensed, expert-annotated recording: **record 100 of the MIT-BIH Arrhythmia Database** (PhysioNet). That makes the results checkable against cardiologist labels.

## Method

1. **Band-pass filter (5–15 Hz).** A zero-phase Butterworth filter removes baseline drift and high-frequency noise and keeps the QRS complex.
2. **Template.** In the first 10 s, R peaks are found with a simple amplitude threshold, and the windows around them are averaged into a 120 ms QRS template. No annotations are used to build it.

   <img src="figures/template.png" width="300" alt="Average QRS template">
3. **Normalized cross-correlation.** The template slides along the signal. At every position, the score from −1 to 1 measures how closely the window's shape matches the template, regardless of amplitude.
4. **Detection.** Beats are correlation peaks above 0.7, in windows at least 30% the template's size, at least 250 ms apart. The size check is needed because normalized correlation ignores amplitude, so small QRS-shaped ripples in T waves would otherwise score highly.
5. **Evaluation.** Detections are matched one-to-one to the cardiologist annotations within ±150 ms (the tolerance used in the ANSI/AAMI EC57 standard). The first 10 s are left out because they were used to build the template.

## Results

| | Beats | True positives | False positives | Missed | Sensitivity | PPV |
|---|---|---|---|---|---|---|
| Record 100 (after first 10 s) | 2,260 | 2,260 | 1 | 0 | **100.0%** | **99.96%** |

**Noise robustness.** White noise was added at decreasing signal-to-noise ratios. Sensitivity stays high, and false detections rise below about 10 dB.

<img src="figures/noise_robustness.png" width="480" alt="Sensitivity and PPV versus signal-to-noise ratio">

## Three implementations, one answer

The cross-correlation is written three ways in [`src/ecgdetect/xcorr.py`](src/ecgdetect/xcorr.py), mirroring the loop and matrix versions from the original assignment:

| Implementation | Idea | Full 30-min record (CPU) |
|---|---|---|
| `ncc_loop` | Python loop, one window at a time | ~2.2 s |
| `ncc_matrix` | All windows as a matrix × template vector | ~0.025 s (**~90x faster**) |
| `ncc_fft` | Correlation via the FFT, O(n log n) | ~0.05 s |

All three agree to within 10⁻⁹ ([`tests/`](tests/test_ecgdetect.py)). Times are from a standard cloud CPU and vary by machine.

<img src="figures/cpu_benchmark.png" width="480" alt="Runtime versus signal length for the three implementations">

## GPU acceleration (in progress)

`ncc_matrix` and `ncc_fft` take an array-module argument, so the same code runs on an NVIDIA GPU through CuPy (`xp=cupy`). [`notebooks/gpu_benchmark_colab.ipynb`](notebooks/gpu_benchmark_colab.ipynb) checks that the GPU and CPU results match and times both on signals up to 50 hours long. It runs on a free Colab GPU. **GPU results will be added here once the benchmark has been run.**

## The original assignment

The BMEG 257 version used a 34-second, 1 kHz recording with heavy noise and an instructor-provided template covering a whole heartbeat (0.72 s). It also used a fixed threshold on the raw dot product. My loop and matrix versions gave identical results and found 50 beats. That recording has no expert annotations, so its accuracy couldn't be measured. That is why this rebuild uses an annotated public database instead.

Running this repository's detector on the course recording showed a real trade-off. A short QRS-only template works well on clean signals, but on very noisy ones it produces false detections. A full-beat template integrates more of the signal and holds up better. Choosing the template length based on noise level is a next step.

## Limitations

- One record, from one patient with mostly normal beats. Record 100 is one of the easier MIT-BIH recordings. Testing on all 48 records, including ones with frequent abnormal beats, is the next step.
- A single fixed template can miss beats whose shape differs a lot from it, such as ventricular beats.
- This is a teaching-level detector, not a validated medical device.

## Repository layout

```
src/ecgdetect/     xcorr.py (3 correlation methods), pipeline.py (filter, template, detection, scoring)
data/mitdb/        MIT-BIH record 100 (signal, header, annotations)
notebooks/         CPU vs GPU benchmark for Google Colab
figures/           figures produced by the scripts
tests/             pytest checks
```

## Tools

Python · NumPy · SciPy · Matplotlib · WFDB · pytest · CuPy (GPU notebook). Developed with help from an AI assistant (Claude) for code review, testing and documentation. All results were rerun and checked.

## Data and references

- Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database.* IEEE Eng Med Biol 20(3):45–50 (2001).
- Goldberger AL et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 101(23):e215–e220 (2000).
- MIT-BIH Arrhythmia Database, PhysioNet, Open Data Commons Attribution License v1.0. See [`data/README.md`](data/README.md).
- ANSI/AAMI EC57: *Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms.*

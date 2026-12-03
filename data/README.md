# Data

`mitdb/100.dat`, `100.hea` and `100.atr` are record 100 of the **MIT-BIH Arrhythmia Database**:
30 minutes of two-lead ambulatory ECG (lead MLII is used here) sampled at 360 Hz, with beat-by-beat
annotations made independently by two cardiologists.

- Source: https://physionet.org/content/mitdb/1.0.0/ (copy taken from the WFDB Python package's sample data)
- License: Open Data Commons Attribution License v1.0
- Please cite Moody & Mark (2001) and Goldberger et al. (2000), listed in the main README.

To download the other 47 records:

```python
import wfdb
wfdb.dl_database("mitdb", "data/mitdb")
```

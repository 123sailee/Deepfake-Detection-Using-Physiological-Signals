# Deepfake Detection Using Physiological Signals (pilot)

Minimal experimental pipeline for a conference pilot. This repository provides
simple, reproducible code to extract rPPG-like signals from face ROIs and
train a small classifier to discriminate real vs fake videos.

Usage (create a virtualenv and install requirements):

```
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Prepare dataset with structure:

```
data/real/*.mp4
data/fake/*.mp4
```

Run training (example):

```
python -m src.train --data_dir data --max_per_class 10 --max_frames 150
```

Notes:
- The approach extracts RGB averages from forehead and cheeks per frame.
- Features: mean, variance, FFT dominant frequency and magnitude per channel.
- Logistic Regression classifier used for simplicity.

Scientific rationale (brief):
Real faces exhibit subtle pulse-driven color modulation that is spatially
and temporally consistent across facial regions. Many synthesis methods do
not reproduce these micro-variations accurately. Measuring inconsistencies
in these physiological signals provides a complementary signal for
deepfake detection.

This code is for pilot experiments; not production-ready.
# Deepfake-Detection-Using-Physiological-Signals
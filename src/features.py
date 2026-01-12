"""
Feature computation from ROI RGB time-series.

Features per region/channel: mean, variance, FFT peak freq, FFT peak magnitude.
"""
import numpy as np
from .signal_utils import detrend_signal, compute_fft_peak


def features_from_region(ts_rgb: np.ndarray, fps: float = 30.0) -> np.ndarray:
    """Compute features for one region's RGB time-series.

    ts_rgb: shape (n_frames, 3)
    Returns 1D feature vector.
    """
    if ts_rgb.shape[0] == 0:
        # return zeros for absent data
        return np.zeros(3 * 4)

    feats = []
    # process each channel
    for c in range(3):
        sig = ts_rgb[:, c]
        sig = detrend_signal(sig)
        mean = float(np.mean(sig))
        var = float(np.var(sig))
        peak_freq, peak_mag = compute_fft_peak(sig, fps=fps)
        feats.extend([mean, var, peak_freq, peak_mag])

    return np.array(feats, dtype=float)


def features_from_video(regions: dict, fps: float = 30.0) -> np.ndarray:
    """Aggregate features from multiple regions into a single vector.

    regions: dict mapping region name -> ts_rgb (n_frames, 3)
    Order: forehead, left_cheek, right_cheek
    """
    vecs = []
    for r in ["forehead", "left_cheek", "right_cheek"]:
        ts = regions.get(r)
        if ts is None:
            vecs.append(np.zeros(12))
        else:
            vecs.append(features_from_region(ts, fps=fps))

    return np.concatenate(vecs)

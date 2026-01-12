"""
Signal processing utilities for rPPG-like signals.

Includes simple detrending and FFT-based feature helpers.
"""
import numpy as np
from scipy import signal


def detrend_signal(sig: np.ndarray) -> np.ndarray:
    """Simple detrend using SciPy's detrend along time axis.

    sig: shape (n_frames, ) or (n_frames, channels)
    Returns same shape.
    """
    return signal.detrend(sig, axis=0, type='linear')


def compute_fft_peak(sig: np.ndarray, fps: float = 30.0) -> tuple:
    """Compute dominant FFT peak frequency and its magnitude for 1D signal.

    Returns (peak_freq, peak_mag). If signal too short, returns (0,0).
    """
    n = len(sig)
    if n < 4:
        return 0.0, 0.0

    # window and rFFT
    win = np.hanning(n)
    yf = np.fft.rfft(sig * win)
    yf_mag = np.abs(yf)
    xf = np.fft.rfftfreq(n, d=1.0 / fps)

    # ignore DC component
    if len(yf_mag) <= 1:
        return 0.0, 0.0
    idx = np.argmax(yf_mag[1:]) + 1
    return float(xf[idx]), float(yf_mag[idx])

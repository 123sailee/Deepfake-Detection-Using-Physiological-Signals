"""
Visualize rPPG-like signals for one real and one fake video.

This script uses existing ROI extraction (`src.face_utils.extract_rgb_averages_from_video`)
and optional detrending (`src.signal_utils.detrend_signal`). It draws a simple
overlay plot using OpenCV (no new dependencies) and saves `fig_signal_comparison.png`.

Caption (saved into the image): Temporal consistency across regions indicates
physiological plausibility in real videos; deepfakes often show irregular,
incoherent or inconsistent signals.
"""
import os
import glob
import argparse
import numpy as np
import cv2
import sys

# ensure repo root is on path so `from src...` works when running the script
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.face_utils import extract_rgb_averages_from_video
from src.signal_utils import detrend_signal


def pick_video(data_dir: str, cls: str):
    paths = sorted(glob.glob(os.path.join(data_dir, cls, '*.mp4')))
    return paths[0] if paths else None


def get_region_signal(regions: dict, region_name: str = 'forehead'):
    ts = regions.get(region_name)
    if ts is None or ts.shape[0] == 0:
        # fallback to average of cheeks
        lc = regions.get('left_cheek')
        rc = regions.get('right_cheek')
        candidates = [a for a in [lc, rc] if a is not None and a.shape[0] > 0]
        if not candidates:
            return np.zeros((0,))
        # mean green channel across available candidates
        stacked = np.vstack([c for c in candidates]) if len(candidates) > 1 else candidates[0]
        return stacked[:, 1]
    return ts[:, 1]


def normalize(x: np.ndarray):
    if x.size == 0:
        return x
    x = x.astype(float)
    x = (x - np.mean(x)) / (np.std(x) + 1e-9)
    return x


def draw_signals(sig_real, sig_fake, out_path: str, title: str = ''):
    # create a white canvas
    H, W = 600, 1200
    img = np.ones((H, W, 3), dtype=np.uint8) * 255

    # prepare time axis
    n = max(len(sig_real), len(sig_fake), 2)
    xs = np.linspace(50, W - 50, n).astype(int)

    def to_y(s):
        # map normalized signal to vertical coords
        s_clipped = np.clip(s, -3, 3)
        ys = ((1.0 - ((s_clipped + 3) / 6.0)) * (H - 160)) + 60
        return ys.astype(int)

    y_real = to_y(np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(sig_real)), sig_real) if len(sig_real)>1 else np.zeros(n))
    y_fake = to_y(np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(sig_fake)), sig_fake) if len(sig_fake)>1 else np.zeros(n))

    # draw axes
    cv2.rectangle(img, (40, 40), (W - 40, H - 120), (230, 230, 230), -1)
    # draw polylines
    pts_real = np.column_stack((xs, y_real))
    pts_fake = np.column_stack((xs, y_fake))
    cv2.polylines(img, [pts_real], isClosed=False, color=(0, 120, 0), thickness=2)
    cv2.polylines(img, [pts_fake], isClosed=False, color=(0, 0, 200), thickness=2)

    # labels and legend
    cv2.putText(img, 'Real (forehead green channel)', (60, H - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 120, 0), 2)
    cv2.putText(img, 'Fake (forehead green channel)', (60, H - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 200), 2)
    if title:
        cv2.putText(img, title, (60, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)

    # caption
    # write multi-line caption
    lines = [
        'Temporal consistency across regions indicates physiological plausibility;',
        'incoherent or irregular oscillations are common in many deepfakes.'
    ]
    y0 = H - 40
    for i, ln in enumerate(lines):
        cv2.putText(img, ln, (60, y0 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 1)

    cv2.imwrite(out_path, img)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--out', type=str, default='fig_signal_comparison.png')
    parser.add_argument('--max_frames', type=int, default=150)
    args = parser.parse_args()

    real_v = pick_video(args.data_dir, 'real')
    fake_v = pick_video(args.data_dir, 'fake')
    if real_v is None or fake_v is None:
        print('Need at least one real and one fake video in data/real and data/fake')
        return

    regions_real = extract_rgb_averages_from_video(real_v, max_frames=args.max_frames)
    regions_fake = extract_rgb_averages_from_video(fake_v, max_frames=args.max_frames)

    sig_r = get_region_signal(regions_real, 'forehead')
    sig_f = get_region_signal(regions_fake, 'forehead')

    # detrend for better visibility of oscillation
    sig_r = detrend_signal(sig_r) if sig_r.size else sig_r
    sig_f = detrend_signal(sig_f) if sig_f.size else sig_f

    sr = normalize(sig_r)
    sf = normalize(sig_f)

    draw_signals(sr, sf, args.out, title='rPPG-like Signal: Real vs Fake')
    print(f'Saved visualization to {args.out} (real: {os.path.basename(real_v)}, fake: {os.path.basename(fake_v)})')


if __name__ == '__main__':
    main()

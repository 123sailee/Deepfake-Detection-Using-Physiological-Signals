"""
Generate a tiny synthetic dataset of 'real' and 'fake' videos for smoke testing.

Real videos include coherent, sinusoidal color modulations across forehead and
cheeks (simulating pulse). Fake videos include either incoherent or random
modulations so physiological consistency is broken.

This script creates `data/real` and `data/fake` with a few short MP4 files.
"""
import os
import cv2
import numpy as np


def make_video(path, coherent=True, n_frames=60, fps=30, size=(240, 320)):
    h, w = size
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(path, fourcc, fps, (w, h))

    t = np.arange(n_frames) / fps
    # pulse-like sinusoid at ~1.2 Hz
    pulse = 0.02 * np.sin(2 * np.pi * 1.2 * t)

    for i in range(n_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8) + 120

        # face ellipse
        center = (w // 2, h // 2)
        axes = (int(w * 0.18), int(h * 0.28))
        cv2.ellipse(frame, center, axes, 0, 0, 360, (100, 140, 180), -1)

        # forehead rect
        fx1 = center[0] - axes[0] // 2
        fy1 = center[1] - axes[1]
        fx2 = center[0] + axes[0] // 2
        fy2 = fy1 + axes[1] // 4
        # cheeks
        lc = (center[0] - axes[0] // 2, center[1])
        rc = (center[0] + axes[0] // 2, center[1])

        # compute modulations
        if coherent:
            m = pulse[i]
            forehead_color = np.array([40, 20, -10]) + 255 * m
            left_cheek_color = np.array([30, 10, -5]) + 255 * m
            right_cheek_color = np.array([30, 10, -5]) + 255 * m
        else:
            # incoherent phases or random noise
            m1 = pulse[i]
            m2 = 0.015 * np.sin(2 * np.pi * 1.6 * t[i])
            m3 = 0.01 * np.random.randn()
            forehead_color = np.array([40, 20, -10]) + 255 * m1
            left_cheek_color = np.array([30, 10, -5]) + 255 * m2
            right_cheek_color = np.array([30, 10, -5]) + 255 * m3

        # draw regions
        cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), tuple(np.clip(forehead_color, 0, 255).astype(int).tolist()), -1)
        cv2.circle(frame, lc, axes[0] // 3, tuple(np.clip(left_cheek_color, 0, 255).astype(int).tolist()), -1)
        cv2.circle(frame, rc, axes[0] // 3, tuple(np.clip(right_cheek_color, 0, 255).astype(int).tolist()), -1)

        out.write(frame)

    out.release()


def main():
    os.makedirs('data/real', exist_ok=True)
    os.makedirs('data/fake', exist_ok=True)

    for i in range(4):
        make_video(f'data/real/real_{i:02d}.mp4', coherent=True)
    for i in range(4):
        make_video(f'data/fake/fake_{i:02d}.mp4', coherent=False)

    print('Synthetic dataset created: data/real and data/fake')


if __name__ == '__main__':
    main()

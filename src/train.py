"""
Minimal pipeline to build features from a small real/fake video dataset and
train a Logistic Regression classifier.

Assumes dataset directory structure:
  data/real/*.mp4
  data/fake/*.mp4

This is intentionally simple for a pilot experiment: feature-based classifier
using rPPG-like region RGB averages.
"""
import os
import glob
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from src.face_utils import extract_rgb_averages_from_video
from src.features import features_from_video
import pandas as pd
import json
import os


def iter_videos(data_dir: str, max_per_class: int = None):
    real_paths = sorted(glob.glob(os.path.join(data_dir, 'real', '*.mp4')))
    fake_paths = sorted(glob.glob(os.path.join(data_dir, 'fake', '*.mp4')))
    if max_per_class:
        real_paths = real_paths[:max_per_class]
        fake_paths = fake_paths[:max_per_class]
    for p in real_paths:
        yield p, 0
    for p in fake_paths:
        yield p, 1


def build_dataset(data_dir: str, max_videos_per_class: int = None, max_frames: int = 150, clip_seconds: float = None, target_fps: float = None):
    X = []
    y = []
    paths = []
    for p, label in iter_videos(data_dir, max_per_class=max_videos_per_class):
        try:
            # determine video fps and compute temporal downsampling
            import cv2
            cap = cv2.VideoCapture(p)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            cap.release()

            # If a target_fps is provided, compute frame_step to downsample temporally.
            if target_fps and target_fps > 0:
                frame_step = max(1, int(round(fps / float(target_fps))))
                # compute number of processed frames to request from extractor
                requested_max_frames = int(max(1, round((clip_seconds or (max_frames / fps)) * float(target_fps)))) if clip_seconds else max_frames
            else:
                frame_step = 1
                requested_max_frames = int(max_frames)

            regions = extract_rgb_averages_from_video(p, max_frames=requested_max_frames, downscale=1, clip_seconds=clip_seconds, frame_step=frame_step)
            feat = features_from_video(regions, fps=fps)
            X.append(feat)
            y.append(label)
            paths.append(p)
            print(f"Processed {p} -> features shape {feat.shape}")
        except Exception as e:
            print(f"Skipping {p} due to error: {e}")

    X = np.vstack(X) if len(X) > 0 else np.zeros((0, 36))
    y = np.array(y, dtype=int)
    return X, y, paths


def save_features_csv(X: np.ndarray, y: np.ndarray, paths: list, out_dir: str = 'outputs'):
    os.makedirs(out_dir, exist_ok=True)
    n_feats = X.shape[1]
    cols = [f'f{i}' for i in range(n_feats)]
    df = pd.DataFrame(X, columns=cols)
    df['label'] = y
    df['path'] = paths
    out_path = os.path.join(out_dir, 'features.csv')
    df.to_csv(out_path, index=False)
    return out_path


def run_stratified_splits(X: np.ndarray, y: np.ndarray, n_splits: int = 3, random_state: int = 42):
    """Run `n_splits` random stratified train/test splits and collect metrics.

    Returns a dict with per-split metrics and aggregated mean/std for recall_fake and roc_auc.
    """
    metrics_list = []
    rng = np.random.RandomState(random_state)
    base_seeds = rng.randint(0, 10000, size=n_splits)

    for i in range(n_splits):
        seed = int(base_seeds[i])
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        clf = RandomForestClassifier()
        clf.fit(X_train_s, y_train)

        y_pred = clf.predict(X_test_s)
        # recall for fake class (label=1)
        rec_fake = recall_score(y_test, y_pred, pos_label=1, zero_division=0)

        try:
            y_prob = clf.predict_proba(X_test_s)[:, 1]
            rocauc = float(roc_auc_score(y_test, y_prob))
        except Exception:
            rocauc = float('nan')

        metrics_list.append({'split': i, 'random_state': seed, 'recall_fake': rec_fake, 'roc_auc': rocauc})

    recalls = np.array([m['recall_fake'] for m in metrics_list], dtype=float)
    rocs = np.array([m['roc_auc'] for m in metrics_list], dtype=float)

    agg = {
        'recall_fake_mean': float(np.nanmean(recalls)),
        'recall_fake_std': float(np.nanstd(recalls, ddof=0)),
        'roc_auc_mean': float(np.nanmean(rocs)),
        'roc_auc_std': float(np.nanstd(rocs, ddof=0)),
    }

    return {'per_split': metrics_list, 'aggregated': agg}


def train_and_evaluate(X, y, random_state: int = 42):
    if X.shape[0] == 0:
        raise RuntimeError('No data to train on')

    # default single-split behavior preserved via run_stratified_splits with n_splits=1
    results = run_stratified_splits(X, y, n_splits=1, random_state=random_state)
    per = results['per_split'][0]

    # print single-split results
    print('Results (single split):')
    print(f"  Recall (fake class): {per['recall_fake']:.4f}")
    print(f"  ROC-AUC: {per['roc_auc'] if not np.isnan(per['roc_auc']) else 'n/a'}")
    return {'recall_fake': per['recall_fake'], 'roc_auc': per['roc_auc']}


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train classifier on rPPG-like features')
    parser.add_argument('--data_dir', type=str, default='data', help='Dataset root with real/ and fake/ subfolders')
    parser.add_argument('--max_per_class', type=int, default=20, help='Limit videos per class for quick experiments')
    parser.add_argument('--max_frames', type=int, default=150, help='Maximum processed frames per video (after stepping)')
    parser.add_argument('--clip_seconds', type=float, default=5.0, help='Clip videos to this many seconds from start')
    parser.add_argument('--target_fps', type=float, default=15.0, help='Downsample temporally to this FPS (approx)')
    parser.add_argument('--n_splits', type=int, default=3, help='Number of random stratified splits to run')
    parser.add_argument('--out_dir', type=str, default='outputs', help='Directory to save features and metrics')
    args = parser.parse_args()

    X, y, paths = build_dataset(args.data_dir, max_videos_per_class=args.max_per_class, max_frames=args.max_frames, clip_seconds=args.clip_seconds, target_fps=args.target_fps)
    if X.shape[0] == 0:
        print('No features extracted. Ensure dataset is at data/real and data/fake with .mp4 files.')
    else:
        # save features and labels
        feat_path = save_features_csv(X, y, paths, out_dir=args.out_dir)
        print(f'Saved features to {feat_path}')

        # run N stratified splits and save metrics
        n = max(1, int(args.n_splits))
        metrics = run_stratified_splits(X, y, n_splits=n, random_state=42)
        os.makedirs(args.out_dir, exist_ok=True)
        metrics_path = os.path.join(args.out_dir, 'metrics.json')
        with open(metrics_path, 'w') as fh:
            json.dump(metrics, fh, indent=2)
        print(f'Saved metrics to {metrics_path}')

        agg = metrics['aggregated']
        print('Aggregated metrics (mean ± std):')
        print(f"  Recall (fake): {agg['recall_fake_mean']:.4f} ± {agg['recall_fake_std']:.4f}")
        print(f"  ROC-AUC: {agg['roc_auc_mean']:.4f} ± {agg['roc_auc_std']:.4f}")

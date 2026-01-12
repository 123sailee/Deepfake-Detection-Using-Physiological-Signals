"""
Face detection and ROI extraction utilities.

We detect faces with MediaPipe and compute simple forehead and cheek ROIs
relative to the face bounding box. These ROIs are used to extract RGB
averages over time as proxies for rPPG signals.

Physiological inconsistency note:
Real videos contain subtle, coherent pulse-induced color changes across
face regions (forehead and cheeks) that follow cardiac dynamics. Deepfakes
often fail to reproduce these micro-variations consistently across regions
and time, creating detectable inconsistencies in the extracted signals.
This file computes the ROIs used to capture those signals.
"""
from typing import Tuple, List, Dict
import cv2
import numpy as np
try:
    import mediapipe as mp
    mp_face = mp.solutions.face_detection
except Exception:
    mp_face = None
    # OpenCV Haar cascade will be used as a fallback
    import cv2
    _haar = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def get_face_rois_from_frame(frame: np.ndarray, detection) -> Dict[str, Tuple[int, int, int, int]]:
    """Given an RGB frame and a MediaPipe detection, return forehead and cheek ROIs.

    Returns coords as (x, y, w, h) in image pixel space.
    If detection is None or low confidence, returns empty dict.
    """
    h, w, _ = frame.shape
    if detection is None:
        return {}

    # bounding box normalized
    box = detection.location_data.relative_bounding_box
    x = int(box.xmin * w)
    y = int(box.ymin * h)
    bw = int(box.width * w)
    bh = int(box.height * h)

    # clamp
    x = max(0, x)
    y = max(0, y)
    bw = min(w - x, bw)
    bh = min(h - y, bh)

    # Forehead: upper 25% of face bounding box
    fh = max(2, int(0.25 * bh))
    forehead = (x + int(0.15 * bw), y + 0, int(0.7 * bw), fh)

    # Left cheek and right cheek: lower half, left/right thirds
    ch = max(2, int(0.3 * bh))
    cheely = y + int(0.45 * bh)
    cheek_w = max(2, int(0.28 * bw))
    left_cheek = (x + int(0.08 * bw), cheely, cheek_w, ch)
    right_cheek = (x + int(0.64 * bw), cheely, cheek_w, ch)

    return {"forehead": forehead, "left_cheek": left_cheek, "right_cheek": right_cheek}


def extract_rgb_averages_from_video(video_path: str, max_frames: int = 150, downscale: int = 1, clip_seconds: float = None, frame_step: int = 1) -> Dict[str, np.ndarray]:
    """Read a video and extract per-frame RGB average time-series for each ROI.

    Parameters:
    - video_path: input video file
    - max_frames: maximum number of processed frames to return (after stepping)
    - downscale: spatial downscale factor for frames (integer)
    - clip_seconds: if set, clip to first `clip_seconds` seconds of the video
    - frame_step: temporal downsampling; process every `frame_step`-th frame

    Returns a dict mapping region -> array shape (n_frames, 3).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video {video_path}")

    # determine FPS to allow clip_seconds -> number of frames translation
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    except Exception:
        fps = 30.0

    results = {"forehead": [], "left_cheek": [], "right_cheek": []}
    last_rois = None
    frame_count = 0
    processed_frames = 0
    if mp_face is not None:
        fd = mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.5)
    else:
        fd = None

    # If clip_seconds provided, compute the target number of processed frames
    if clip_seconds is not None:
        # aim for processed frames at the post-downsample rate
        target_processed = int(max(1, round(clip_seconds * (fps / max(1, frame_step)))))
        # cap processed frames by provided max_frames
        max_processed = min(max_frames, target_processed)
    else:
        max_processed = max_frames

    while processed_frames < max_processed:
            ret, frame = cap.read()
            if not ret:
                break
            if downscale != 1:
                frame = cv2.resize(frame, (frame.shape[1] // downscale, frame.shape[0] // downscale))
            # MediaPipe expects RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Skip frames according to temporal downsampling step
            if frame_count % max(1, frame_step) != 0:
                frame_count += 1
                continue

            detection = None
            rois = {}
            if fd is not None:
                try:
                    res = fd.process(rgb)
                    if res.detections:
                        detection = res.detections[0]
                        rois = get_face_rois_from_frame(rgb, detection)
                except Exception:
                    rois = {}
            else:
                # Haar cascade fallback
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = _haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
                if len(faces) > 0:
                    # take first face
                    (x, y, w_box, h_box) = faces[0]
                    # convert to normalized-like structure using a simple dict
                    rois = get_face_rois_from_frame(rgb, type('D', (), {'location_data': type('R', (), {'relative_bounding_box': type('B', (), {'xmin': x / frame.shape[1], 'ymin': y / frame.shape[0], 'width': w_box / frame.shape[1], 'height': h_box / frame.shape[0]})})}))

            # If detection failed, reuse last successful ROIs (first-detected-frame fallback)
            if not rois and last_rois is not None:
                rois = last_rois

            if rois:
                last_rois = rois
                for k, (x, y, w_box, h_box) in rois.items():
                    roi = rgb[y : y + h_box, x : x + w_box]
                    if roi.size == 0:
                        avg = np.array([0.0, 0.0, 0.0])
                    else:
                        avg = roi.reshape(-1, 3).mean(axis=0)
                    results[k].append(avg)
            else:
                # pad zeros if no detection ever occurred
                for k in results:
                    results[k].append(np.array([0.0, 0.0, 0.0]))

            frame_count += 1
            processed_frames += 1

    cap.release()

    # convert lists to arrays
    for k in list(results.keys()):
        if len(results[k]) == 0:
            results[k] = np.zeros((0, 3), dtype=float)
        else:
            results[k] = np.vstack(results[k]).astype(float)

    return results

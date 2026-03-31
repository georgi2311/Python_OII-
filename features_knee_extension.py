import os
from glob import glob
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

mp_pose = mp.solutions.pose

def angle_3pts(a, b, c):
    a = np.array(a, dtype=np.float32)
    b = np.array(b, dtype=np.float32)
    c = np.array(c, dtype=np.float32)
    ba = a - b
    bc = c - b
    denom = (np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-8
    cosang = np.dot(ba, bc) / denom
    cosang = np.clip(cosang, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))

def extract_landmarks(video_path, pose, min_vis=0.5, frame_skip=1):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, None

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    i = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        i += 1
        if frame_skip > 1 and (i % frame_skip != 0):
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(frame_rgb)
        if not res.pose_landmarks:
            continue

        lm = res.pose_landmarks.landmark
        arr = np.array([[p.x, p.y, p.z, p.visibility] for p in lm], dtype=np.float32)

        # require hips + knees visible
        idxs = [
            mp_pose.PoseLandmark.LEFT_HIP.value,
            mp_pose.PoseLandmark.RIGHT_HIP.value,
            mp_pose.PoseLandmark.LEFT_KNEE.value,
            mp_pose.PoseLandmark.RIGHT_KNEE.value,
        ]
        if np.min(arr[idxs, 3]) < min_vis:
            continue

        frames.append(arr)

    cap.release()
    if len(frames) < 10:
        return None, fps
    return np.stack(frames, axis=0), fps

def features_knee_extension(lms, fps):
    """
    Knee Extension: primary signal is knee angle change (hip-knee-ankle).
    We also capture symmetry, hip stability (cheating), and speed.
    """
    T = lms.shape[0]
    xy = lms[:, :, :2]

    LHP = mp_pose.PoseLandmark.LEFT_HIP.value
    RHP = mp_pose.PoseLandmark.RIGHT_HIP.value
    LKN = mp_pose.PoseLandmark.LEFT_KNEE.value
    RKN = mp_pose.PoseLandmark.RIGHT_KNEE.value
    LANK = mp_pose.PoseLandmark.LEFT_ANKLE.value
    RANK = mp_pose.PoseLandmark.RIGHT_ANKLE.value

    hip_mid = (xy[:, LHP] + xy[:, RHP]) / 2.0

    knee_L = np.array([angle_3pts(xy[t, LHP], xy[t, LKN], xy[t, LANK]) for t in range(T)], dtype=np.float32)
    knee_R = np.array([angle_3pts(xy[t, RHP], xy[t, RKN], xy[t, RANK]) for t in range(T)], dtype=np.float32)

    def rom(x):
        return float(np.max(x) - np.min(x))

    dt = 1.0 / max(fps, 1e-6)
    knee_speed_L = float(np.mean(np.abs(np.diff(knee_L)) / dt)) if T > 1 else 0.0
    knee_speed_R = float(np.mean(np.abs(np.diff(knee_R)) / dt)) if T > 1 else 0.0

    feats = {
        "knee_max_L": float(np.max(knee_L)),
        "knee_max_R": float(np.max(knee_R)),
        "knee_min_L": float(np.min(knee_L)),
        "knee_min_R": float(np.min(knee_R)),
        "knee_rom_L": rom(knee_L),
        "knee_rom_R": rom(knee_R),

        "sym_knee_rom_diff": abs(rom(knee_L) - rom(knee_R)),
        "sym_knee_max_diff": abs(float(np.max(knee_L)) - float(np.max(knee_R))),

        "knee_speed_mean": (knee_speed_L + knee_speed_R) / 2.0,

        # stability/cheating proxy
        "hip_sway": float(np.std(hip_mid[:, 0])),

        "frames_used": int(T),
        "fps": float(fps),
    }
    return feats

def collect_videos(folder):
    vids = []
    for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv"):
        vids += glob(os.path.join(folder, "**", ext), recursive=True)
    return vids

def build_dataset(correct_folder, incorrect_folder, out_csv):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.2,
        min_tracking_confidence=0.2,
    )

    rows = []
    for label, folder in [(1, correct_folder), (0, incorrect_folder)]:
        vids = collect_videos(folder)
        print(f"{folder} -> {len(vids)} videos")

        for vp in vids:
            lms, fps = extract_landmarks(vp, pose, min_vis=0.5, frame_skip=1)
            if lms is None:
                continue
            feats = features_knee_extension(lms, fps)
            feats["label"] = label
            feats["video_path"] = vp.replace("\\", "/")
            rows.append(feats)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print("Saved:", out_csv, "| samples:", len(df))
    print(df["label"].value_counts(dropna=False))
    return df

if __name__ == "__main__":
    correct = "data/videos/knee_leg/knee_basic_1/correct"
    incorrect = "data/videos/knee_leg/knee_basic_1/incorrect"
    out_csv = "data/features/knee_extension_features.csv"
    build_dataset(correct, incorrect, out_csv)

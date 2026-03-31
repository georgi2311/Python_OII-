import os
from glob import glob
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

mp_pose = mp.solutions.pose

# ---------- Helpers ----------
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

        # require shoulders + hips visible for torso stability check
        idxs = [
            mp_pose.PoseLandmark.LEFT_SHOULDER.value,
            mp_pose.PoseLandmark.RIGHT_SHOULDER.value,
            mp_pose.PoseLandmark.LEFT_HIP.value,
            mp_pose.PoseLandmark.RIGHT_HIP.value,
        ]
        if np.min(arr[idxs, 3]) < min_vis:
            continue

        frames.append(arr)

    cap.release()
    if len(frames) < 10:
        return None, fps
    return np.stack(frames, axis=0), fps  # (T,33,4)

# ---------- Arm Raise features ----------
def features_arm_raise(lms, fps):
    """
    Computes simple, strong features for Arm Raise:
    - shoulder flexion/abduction proxy: angle(hip-shoulder-wrist)
    - elbow angle (to detect bent arm)
    - symmetry L/R
    - torso lean / sway (cheating)
    - speed (tempo proxy)
    """
    T = lms.shape[0]
    xy = lms[:, :, :2]

    LSH = mp_pose.PoseLandmark.LEFT_SHOULDER.value
    RSH = mp_pose.PoseLandmark.RIGHT_SHOULDER.value
    LEL = mp_pose.PoseLandmark.LEFT_ELBOW.value
    REL = mp_pose.PoseLandmark.RIGHT_ELBOW.value
    LWR = mp_pose.PoseLandmark.LEFT_WRIST.value
    RWR = mp_pose.PoseLandmark.RIGHT_WRIST.value
    LHP = mp_pose.PoseLandmark.LEFT_HIP.value
    RHP = mp_pose.PoseLandmark.RIGHT_HIP.value

    # midpoints
    shoulder_mid = (xy[:, LSH] + xy[:, RSH]) / 2.0
    hip_mid = (xy[:, LHP] + xy[:, RHP]) / 2.0

    # Shoulder raise proxy: angle(hip - shoulder - wrist)
    sh_raise_L = np.array([angle_3pts(xy[t, LHP], xy[t, LSH], xy[t, LWR]) for t in range(T)], dtype=np.float32)
    sh_raise_R = np.array([angle_3pts(xy[t, RHP], xy[t, RSH], xy[t, RWR]) for t in range(T)], dtype=np.float32)

    # Elbow angle: angle(shoulder - elbow - wrist)
    elbow_L = np.array([angle_3pts(xy[t, LSH], xy[t, LEL], xy[t, LWR]) for t in range(T)], dtype=np.float32)
    elbow_R = np.array([angle_3pts(xy[t, RSH], xy[t, REL], xy[t, RWR]) for t in range(T)], dtype=np.float32)

    def rom(x):
        return float(np.max(x) - np.min(x))

    # Speed proxy
    dt = 1.0 / max(fps, 1e-6)
    speed_raise_L = float(np.mean(np.abs(np.diff(sh_raise_L)) / dt)) if T > 1 else 0.0
    speed_raise_R = float(np.mean(np.abs(np.diff(sh_raise_R)) / dt)) if T > 1 else 0.0
    speed_mean = (speed_raise_L + speed_raise_R) / 2.0

    # Cheating: torso sway/lean (x sway of shoulders/hips)
    shoulder_sway = float(np.std(shoulder_mid[:, 0]))
    hip_sway = float(np.std(hip_mid[:, 0]))

    feats = {
        # how high/large the raise is
        "raise_max_L": float(np.max(sh_raise_L)),
        "raise_max_R": float(np.max(sh_raise_R)),
        "raise_rom_L": rom(sh_raise_L),
        "raise_rom_R": rom(sh_raise_R),

        # symmetry
        "sym_raise_max_diff": abs(float(np.max(sh_raise_L)) - float(np.max(sh_raise_R))),
        "sym_raise_rom_diff": abs(rom(sh_raise_L) - rom(sh_raise_R)),

        # elbow (arm straightness)
        "elbow_mean_L": float(np.mean(elbow_L)),
        "elbow_mean_R": float(np.mean(elbow_R)),
        "elbow_min_L": float(np.min(elbow_L)),
        "elbow_min_R": float(np.min(elbow_R)),
        "sym_elbow_mean_diff": abs(float(np.mean(elbow_L)) - float(np.mean(elbow_R))),

        # tempo
        "raise_speed_mean": float(speed_mean),

        # stability
        "shoulder_sway": shoulder_sway,
        "hip_sway": hip_sway,

        # misc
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
            feats = features_arm_raise(lms, fps)
            feats["label"] = label
            feats["video_path"] = vp.replace("\\", "/")
            rows.append(feats)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print("Saved:", out_csv, "| samples:", len(df))
    print(df["label"].value_counts(dropna=False))
    return df

if __name__ == "__main__":
    correct = "data/videos/shoulder/shoulder_basic_1/correct/Arm Raise Correct"
    incorrect = "data/videos/shoulder/shoulder_basic_1/incorrect/Arm Raise Incorrect"
    out_csv = "data/features/arm_raise_features.csv"
    build_dataset(correct, incorrect, out_csv)

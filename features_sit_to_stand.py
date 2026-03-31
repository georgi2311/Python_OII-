import os
from glob import glob
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

mp_pose = mp.solutions.pose

# --- Helpers ---
def angle_3pts(a, b, c):
    """Angle ABC in degrees, with b as vertex. a,b,c are 2D or 3D points (np.array)."""
    a = np.array(a, dtype=np.float32)
    b = np.array(b, dtype=np.float32)
    c = np.array(c, dtype=np.float32)
    ba = a - b
    bc = c - b
    denom = (np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-8
    cosang = np.dot(ba, bc) / denom
    cosang = np.clip(cosang, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))

def vec_angle_to_vertical(v):
    """Angle between vector v and vertical axis (0,-1). Uses 2D (x,y)."""
    v = np.array(v, dtype=np.float32)
    vert = np.array([0.0, -1.0], dtype=np.float32)
    denom = (np.linalg.norm(v) * np.linalg.norm(vert)) + 1e-8
    cosang = np.dot(v, vert) / denom
    cosang = np.clip(cosang, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))

def extract_landmarks(video_path, pose, min_vis=0.5):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, None

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(frame_rgb)

        if not res.pose_landmarks:
            continue

        lm = res.pose_landmarks.landmark
        # keep (x,y,z,vis)
        arr = np.array([[p.x, p.y, p.z, p.visibility] for p in lm], dtype=np.float32)

        # quick visibility check: hips + shoulders should be visible
        idxs = [
            mp_pose.PoseLandmark.LEFT_HIP.value,
            mp_pose.PoseLandmark.RIGHT_HIP.value,
            mp_pose.PoseLandmark.LEFT_SHOULDER.value,
            mp_pose.PoseLandmark.RIGHT_SHOULDER.value,
        ]
        if np.min(arr[idxs, 3]) < min_vis:
            continue

        frames.append(arr)

    cap.release()
    if len(frames) < 10:
        return None, fps

    return np.stack(frames, axis=0), fps  # (T, 33, 4)

def features_sit_to_stand(lms, fps):
    """
    lms: (T,33,4) normalized coordinates.
    We compute angles on 2D (x,y) and stability from (x,y).
    """
    T = lms.shape[0]

    # landmark indices
    LSH = mp_pose.PoseLandmark.LEFT_SHOULDER.value
    RSH = mp_pose.PoseLandmark.RIGHT_SHOULDER.value
    LHP = mp_pose.PoseLandmark.LEFT_HIP.value
    RHP = mp_pose.PoseLandmark.RIGHT_HIP.value
    LKN = mp_pose.PoseLandmark.LEFT_KNEE.value
    RKN = mp_pose.PoseLandmark.RIGHT_KNEE.value
    LANK = mp_pose.PoseLandmark.LEFT_ANKLE.value
    RANK = mp_pose.PoseLandmark.RIGHT_ANKLE.value

    # 2D points
    xy = lms[:, :, :2]

    shoulder_mid = (xy[:, LSH] + xy[:, RSH]) / 2.0
    hip_mid = (xy[:, LHP] + xy[:, RHP]) / 2.0

    # Torso vector: hip -> shoulder
    torso_vec = shoulder_mid - hip_mid
    torso_lean = np.array([vec_angle_to_vertical(v) for v in torso_vec], dtype=np.float32)  # degrees

    # Knee angles (hip-knee-ankle)
    knee_L = np.array([angle_3pts(xy[t, LHP], xy[t, LKN], xy[t, LANK]) for t in range(T)], dtype=np.float32)
    knee_R = np.array([angle_3pts(xy[t, RHP], xy[t, RKN], xy[t, RANK]) for t in range(T)], dtype=np.float32)

    # Hip angles (shoulder-hip-knee) - proxy for hip flexion
    hip_L = np.array([angle_3pts(xy[t, LSH], xy[t, LHP], xy[t, LKN]) for t in range(T)], dtype=np.float32)
    hip_R = np.array([angle_3pts(xy[t, RSH], xy[t, RHP], xy[t, RKN]) for t in range(T)], dtype=np.float32)

    def rom(x):
        return float(np.max(x) - np.min(x))

    # Speed (mean abs derivative)
    dt = 1.0 / max(fps, 1e-6)
    torso_speed = float(np.mean(np.abs(np.diff(torso_lean)) / dt))
    kneeL_speed = float(np.mean(np.abs(np.diff(knee_L)) / dt))
    kneeR_speed = float(np.mean(np.abs(np.diff(knee_R)) / dt))

    # Stability: how much hip/shoulder midpoints move sideways
    hip_sway = float(np.std(hip_mid[:, 0]))
    sh_sway = float(np.std(shoulder_mid[:, 0]))

    feats = {
        "torso_lean_max": float(np.max(torso_lean)),
        "torso_lean_mean": float(np.mean(torso_lean)),
        "torso_lean_std": float(np.std(torso_lean)),
        "knee_rom_L": rom(knee_L),
        "knee_rom_R": rom(knee_R),
        "hip_rom_L": rom(hip_L),
        "hip_rom_R": rom(hip_R),
        "sym_knee_rom_diff": abs(rom(knee_L) - rom(knee_R)),
        "sym_hip_rom_diff": abs(rom(hip_L) - rom(hip_R)),
        "torso_speed": torso_speed,
        "knee_speed_mean": (kneeL_speed + kneeR_speed) / 2.0,
        "hip_sway": hip_sway,
        "shoulder_sway": sh_sway,
        "frames_used": int(T),
        "fps": float(fps),
    }
    return feats

def build_dataset(root_correct, root_incorrect, out_csv):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.2,
        min_tracking_confidence=0.2,
    )

    rows = []
    for label, folder in [(1, root_correct), (0, root_incorrect)]:
        vids = []
        for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv"):
            vids += glob(os.path.join(folder, "**", ext), recursive=True)

        print(f"{folder} -> {len(vids)} videos")

        for vp in vids:
            lms, fps = extract_landmarks(vp, pose, min_vis=0.5)
            if lms is None:
                continue
            feats = features_sit_to_stand(lms, fps)
            feats["label"] = label
            feats["video_path"] = vp.replace("\\", "/")
            rows.append(feats)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print("Saved:", out_csv, "| samples:", len(df))
    print(df["label"].value_counts(dropna=False))
    return df

if __name__ == "__main__":
    correct = "data/videos/back_posture/back_basic_1/correct"
    incorrect = "data/videos/back_posture/back_basic_1/incorrect"
    out_csv = "data/features/sit_to_stand_features.csv"

    build_dataset(correct, incorrect, out_csv)

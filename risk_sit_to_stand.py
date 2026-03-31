import os
from glob import glob
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

mp_pose = mp.solutions.pose

# ------------------------- Geometry helpers -------------------------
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

def vec_angle_to_vertical(v):
    v = np.array(v, dtype=np.float32)
    vert = np.array([0.0, -1.0], dtype=np.float32)
    denom = (np.linalg.norm(v) * np.linalg.norm(vert)) + 1e-8
    cosang = np.dot(v, vert) / denom
    cosang = np.clip(cosang, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))

# ------------------------- Pose extraction -------------------------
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
        arr = np.array([[p.x, p.y, p.z, p.visibility] for p in lm], dtype=np.float32)

        # require shoulders + hips visible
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

# ------------------------- Windowing -------------------------
def make_windows(lms, fps, window_sec=1.0, stride_sec=0.5):
    """Return list of (start_idx, end_idx) windows over time."""
    T = lms.shape[0]
    win = max(5, int(round(window_sec * fps)))
    stride = max(1, int(round(stride_sec * fps)))

    windows = []
    for s in range(0, T - win + 1, stride):
        e = s + win
        windows.append((s, e))
    if not windows:
        windows = [(0, T)]
    return windows

# ------------------------- Features (for Sit To Stand) -------------------------
def features_sit_to_stand(lms, fps):
    T = lms.shape[0]
    xy = lms[:, :, :2]

    LSH = mp_pose.PoseLandmark.LEFT_SHOULDER.value
    RSH = mp_pose.PoseLandmark.RIGHT_SHOULDER.value
    LHP = mp_pose.PoseLandmark.LEFT_HIP.value
    RHP = mp_pose.PoseLandmark.RIGHT_HIP.value
    LKN = mp_pose.PoseLandmark.LEFT_KNEE.value
    RKN = mp_pose.PoseLandmark.RIGHT_KNEE.value
    LANK = mp_pose.PoseLandmark.LEFT_ANKLE.value
    RANK = mp_pose.PoseLandmark.RIGHT_ANKLE.value

    shoulder_mid = (xy[:, LSH] + xy[:, RSH]) / 2.0
    hip_mid = (xy[:, LHP] + xy[:, RHP]) / 2.0

    torso_vec = shoulder_mid - hip_mid
    torso_lean = np.array([vec_angle_to_vertical(v) for v in torso_vec], dtype=np.float32)

    knee_L = np.array([angle_3pts(xy[t, LHP], xy[t, LKN], xy[t, LANK]) for t in range(T)], dtype=np.float32)
    knee_R = np.array([angle_3pts(xy[t, RHP], xy[t, RKN], xy[t, RANK]) for t in range(T)], dtype=np.float32)

    hip_L = np.array([angle_3pts(xy[t, LSH], xy[t, LHP], xy[t, LKN]) for t in range(T)], dtype=np.float32)
    hip_R = np.array([angle_3pts(xy[t, RSH], xy[t, RHP], xy[t, RKN]) for t in range(T)], dtype=np.float32)

    def rom(x):
        return float(np.max(x) - np.min(x))

    dt = 1.0 / max(fps, 1e-6)
    torso_speed = float(np.mean(np.abs(np.diff(torso_lean)) / dt)) if T > 1 else 0.0
    knee_speed = float(np.mean((np.abs(np.diff(knee_L)) + np.abs(np.diff(knee_R))) / 2.0 / dt)) if T > 1 else 0.0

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
        "knee_speed": knee_speed,
        "hip_sway": float(np.std(hip_mid[:, 0])),
        "shoulder_sway": float(np.std(shoulder_mid[:, 0])),
        "frames_used": int(T),
        "fps": float(fps),
    }
    return feats

# ------------------------- Dataset (window-level) -------------------------
def collect_videos(folder):
    vids = []
    for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv"):
        vids += glob(os.path.join(folder, "**", ext), recursive=True)
    return vids

def build_window_dataset(correct_folder, incorrect_folder, out_csv):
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
            lms, fps = extract_landmarks(vp, pose, min_vis=0.5)
            if lms is None:
                continue

            windows = make_windows(lms, fps, window_sec=1.0, stride_sec=0.5)
            for (s, e) in windows:
                feats = features_sit_to_stand(lms[s:e], fps)
                feats["label"] = label
                feats["video_path"] = vp.replace("\\", "/")
                feats["t_start"] = s / fps
                feats["t_end"] = e / fps
                rows.append(feats)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print("Saved:", out_csv, "| window-samples:", len(df))
    print(df["label"].value_counts())
    return df

# ------------------------- Train model (window-level) -------------------------
def train_model(df, model_path):
    y = df["label"].astype(int)
    X = df.drop(columns=["label", "video_path", "t_start", "t_end"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    rf = RandomForestClassifier(
        n_estimators=400,
        random_state=42,
        class_weight="balanced_subsample"
    )
    rf.fit(X_train, y_train)
    pred = rf.predict(X_test)

    print("\nConfusion matrix:\n", confusion_matrix(y_test, pred))
    print("\nReport:\n", classification_report(y_test, pred, zero_division=0))

    joblib.dump({"model": rf, "feature_cols": list(X.columns)}, model_path)
    print("Model saved:", model_path)
    return rf, list(X.columns)

# ------------------------- EMA + Risk score -------------------------
def ema_smooth(p, alpha=0.4):
    out = []
    s = None
    for x in p:
        s = x if s is None else (alpha * x + (1 - alpha) * s)
        out.append(s)
    return np.array(out, dtype=np.float32)

def risk_from_video(video_path, model_pack, window_sec=1.0, stride_sec=0.5, alpha=0.4, last_n=5):
    rf = model_pack["model"]
    cols = model_pack["feature_cols"]

    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.2,
        min_tracking_confidence=0.2,
    )

    lms, fps = extract_landmarks(video_path, pose, min_vis=0.5)
    if lms is None:
        return None

    windows = make_windows(lms, fps, window_sec=window_sec, stride_sec=stride_sec)

    feats_list = []
    times = []
    for (s, e) in windows:
        feats = features_sit_to_stand(lms[s:e], fps)
        feats_list.append(feats)
        times.append((s / fps, e / fps))

    Xw = pd.DataFrame(feats_list)[cols]
    p = rf.predict_proba(Xw)[:, 1]  # p_correct per window
    p_s = ema_smooth(p, alpha=alpha)

    # risk uses last_n windows (or all if fewer)
    tail = p_s[-last_n:] if len(p_s) >= last_n else p_s
    p_final = float(np.mean(tail))
    risk = 1.0 - p_final

    # peak (worst moment)
    risk_peak = 1.0 - float(np.min(p_s))

    # verdict thresholds
    if risk > 0.6:
        verdict = "high_risk_incorrect"
    elif risk > 0.3:
        verdict = "mid_risk_needs_correction"
    else:
        verdict = "low_risk_correct"

    return {
        "video_path": video_path.replace("\\", "/"),
        "fps_used": float(fps),
        "num_windows": int(len(p)),
        "p_correct_windows": [float(x) for x in p],
        "p_correct_ema": [float(x) for x in p_s],
        "windows_sec": times,
        "p_final": p_final,
        "risk": float(risk),
        "risk_peak": float(risk_peak),
        "verdict": verdict,
    }

# ------------------------- MAIN -------------------------
if __name__ == "__main__":
    correct = "data/videos/back_posture/back_basic_1/correct"
    incorrect = "data/videos/back_posture/back_basic_1/incorrect"
    out_csv = "data/features/sit_to_stand_windows.csv"
    model_path = "models/sit_to_stand_rf_window.joblib"

    os.makedirs("models", exist_ok=True)

    # 1) build window dataset
    df = build_window_dataset(correct, incorrect, out_csv)

    # 2) train & save model
    model_pack = {"model": None, "feature_cols": None}
    rf, cols = train_model(df, model_path)
    model_pack["model"] = rf
    model_pack["feature_cols"] = cols

    # 3) demo risk on a sample video (first correct found)
    vids = collect_videos(correct)
    if vids:
        report = risk_from_video(vids[0], model_pack)
        print("\n--- RISK REPORT (demo) ---")
        print("verdict:", report["verdict"])
        print("risk:", report["risk"])
        print("p_final:", report["p_final"])
        print("num_windows:", report["num_windows"])

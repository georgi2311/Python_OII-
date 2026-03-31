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
    return np.stack(frames, axis=0), fps

def make_windows(lms, fps, window_sec=1.0, stride_sec=0.5):
    T = lms.shape[0]
    win = max(5, int(round(window_sec * fps)))
    stride = max(1, int(round(stride_sec * fps)))
    windows = [(s, s + win) for s in range(0, T - win + 1, stride)]
    return windows if windows else [(0, T)]

def features_arm_raise(lms, fps):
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

    shoulder_mid = (xy[:, LSH] + xy[:, RSH]) / 2.0
    hip_mid = (xy[:, LHP] + xy[:, RHP]) / 2.0

    sh_raise_L = np.array([angle_3pts(xy[t, LHP], xy[t, LSH], xy[t, LWR]) for t in range(T)], dtype=np.float32)
    sh_raise_R = np.array([angle_3pts(xy[t, RHP], xy[t, RSH], xy[t, RWR]) for t in range(T)], dtype=np.float32)

    elbow_L = np.array([angle_3pts(xy[t, LSH], xy[t, LEL], xy[t, LWR]) for t in range(T)], dtype=np.float32)
    elbow_R = np.array([angle_3pts(xy[t, RSH], xy[t, REL], xy[t, RWR]) for t in range(T)], dtype=np.float32)

    def rom(x): return float(np.max(x) - np.min(x))

    dt = 1.0 / max(fps, 1e-6)
    raise_speed = float(np.mean((np.abs(np.diff(sh_raise_L)) + np.abs(np.diff(sh_raise_R))) / 2.0 / dt)) if T > 1 else 0.0

    feats = {
        "raise_max_L": float(np.max(sh_raise_L)),
        "raise_max_R": float(np.max(sh_raise_R)),
        "raise_rom_L": rom(sh_raise_L),
        "raise_rom_R": rom(sh_raise_R),
        "sym_raise_max_diff": abs(float(np.max(sh_raise_L)) - float(np.max(sh_raise_R))),
        "sym_raise_rom_diff": abs(rom(sh_raise_L) - rom(sh_raise_R)),

        "elbow_mean_L": float(np.mean(elbow_L)),
        "elbow_mean_R": float(np.mean(elbow_R)),
        "elbow_min_L": float(np.min(elbow_L)),
        "elbow_min_R": float(np.min(elbow_R)),
        "sym_elbow_mean_diff": abs(float(np.mean(elbow_L)) - float(np.mean(elbow_R))),

        "raise_speed": raise_speed,
        "shoulder_sway": float(np.std(shoulder_mid[:, 0])),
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
                feats = features_arm_raise(lms[s:e], fps)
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

    os.makedirs("models", exist_ok=True)
    joblib.dump({"model": rf, "feature_cols": list(X.columns)}, model_path)
    print("Model saved:", model_path)
    return {"model": rf, "feature_cols": list(X.columns)}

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
        feats_list.append(features_arm_raise(lms[s:e], fps))
        times.append((s / fps, e / fps))

    Xw = pd.DataFrame(feats_list)[cols]
    p = rf.predict_proba(Xw)[:, 1]
    p_s = ema_smooth(p, alpha=alpha)

    tail = p_s[-last_n:] if len(p_s) >= last_n else p_s
    p_final = float(np.mean(tail))
    risk = 1.0 - p_final

    # peak risk (worst moment)
    risk_peak = 1.0 - float(np.min(p_s))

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

if __name__ == "__main__":
    correct = "data/videos/shoulder/shoulder_basic_1/correct"
    incorrect = "data/videos/shoulder/shoulder_basic_1/incorrect"
    out_csv = "data/features/arm_raise_windows.csv"
    model_path = "models/arm_raise_rf_window.joblib"

    df = build_window_dataset(correct, incorrect, out_csv)
    model_pack = train_model(df, model_path)

    vids = collect_videos(correct)
    if vids:
        report = risk_from_video(vids[0], model_pack)
        print("\n--- RISK REPORT (demo) ---")
        print("verdict:", report["verdict"])
        print("risk:", report["risk"])
        print("risk_peak:", report["risk_peak"])
        print("p_final:", report["p_final"])
        print("num_windows:", report["num_windows"])

import os
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.python.solutions import pose as mp_pose
from glob import glob

mp_drawing = mp.solutions.drawing_utils
mp_style = mp.solutions.drawing_styles
mp_pose = mp.solutions.pose


pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    enable_segmentation=False,
    min_detection_confidence=0.2,
    min_tracking_confidence=0.2
)


def extract_pose_landmarks(video_path, pose):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Не мога да отворя видео:", video_path)
        return np.empty((0, 33, 4), dtype=np.float32)

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print("frames:", total, "fps:", fps, "size:", w, "x", h)

    all_frames = []
    detected = 0
    missed = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pose.process(frame_rgb)

        if result.pose_landmarks:
            detected += 1
            landmarks = [[lm.x, lm.y, lm.z, lm.visibility]
                         for lm in result.pose_landmarks.landmark]
            all_frames.append(landmarks)
        else:
            missed += 1

    cap.release()

    print("detected frames:", detected, "missed:", missed)
    return np.array(all_frames, dtype=np.float32)  # (frames_with_pose, 33, 4)


def draw_pose_on_video(video_path, out_path, pose):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Не мога да отворя видео:", video_path)
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    detected = 0
    total = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        total += 1

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pose.process(frame_rgb)

        if result.pose_landmarks:
            detected += 1
            mp_drawing.draw_landmarks(
                frame,
                result.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_style.get_default_pose_landmarks_style()
            )

        out.write(frame)

    cap.release()
    out.release()
    print(f"Записано: {out_path} | detected {detected}/{total} frames")


folder = "data/videos/back_posture/back_basic_1/correct/Sit To Stand Correct"
candidates = []
for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv"):
    candidates += glob(os.path.join(folder, "**", ext), recursive=True)

print("Found videos:", len(candidates))
print("First video:", candidates[0] if candidates else "NONE")

if not candidates:
    raise SystemExit("Няма намерени видео файлове. Провери разширенията/папките.")

video_path = candidates[0]
pose_data = extract_pose_landmarks(video_path, pose)
print("pose_data shape:", pose_data.shape)


# === DRAW OVERLAY VIDEO ===
os.makedirs("outputs", exist_ok=True)

draw_pose_on_video(
    video_path,
    "outputs/sit_to_stand_overlay.mp4",
    pose
)


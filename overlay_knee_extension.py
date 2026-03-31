import os
from glob import glob
import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_style = mp.solutions.drawing_styles

def collect_videos(folder):
    vids = []
    for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv"):
        vids += glob(os.path.join(folder, "**", ext), recursive=True)
    return vids

def draw_pose_on_video(video_path, out_path, pose):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Не мога да отворя видео:", video_path)
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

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

if __name__ == "__main__":
    # взимаме първото correct knee extension видео
    folder = "data/videos/knee_leg/knee_basic_1/correct/Knee Extension Correct"
    vids = collect_videos(folder)

    if not vids:
        raise SystemExit("❌ Не намерих видеа в knee correct папката.")

    video_path = vids[0]
    print("Using video:", video_path)

    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.2,
        min_tracking_confidence=0.2,
    )

    draw_pose_on_video(video_path, "outputs/knee_extension_overlay.mp4", pose)

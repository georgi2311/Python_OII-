import argparse
import joblib

from assistant_logic import decide_action

# Import risk functions for each exercise (each file defines risk_from_video(video_path, model_pack, ...))
from risk_sit_to_stand import risk_from_video as risk_back
from risk_arm_raise import risk_from_video as risk_arm
from risk_knee_extension import risk_from_video as risk_knee


MODEL_PATHS = {
    "back_posture": "models/sit_to_stand_rf_window.joblib",
    "shoulder": "models/arm_raise_rf_window.joblib",
    "knee_leg": "models/knee_extension_rf_window.joblib",
}

RISK_FUNCS = {
    "back_posture": risk_back,
    "shoulder": risk_arm,
    "knee_leg": risk_knee,
}


def recommend(area, age_group, pain_level):
    """
    Module A (rules): returns a single exercise_id + intensity parameters.
    """
    exercise_map = {
        "shoulder": "shoulder_basic_1 (Arm Raise)",
        "knee_leg": "knee_basic_1 (Knee Extension)",
        "back_posture": "back_basic_1 (Sit To Stand)",
    }
    exercise_id = exercise_map[area]

    # Difficulty level (compressed rules)
    if age_group == "young":
        level = "hard" if pain_level == "low" else ("medium" if pain_level == "mid" else "easy")
    else:  # older
        level = "medium" if pain_level == "low" else "easy"

    presets = {
        "easy": {
            "sets": 2,
            "reps": "6-8",
            "tempo": "3s up / 3s down",
            "rom": "60-70%",
            "rest_sec": "60-90",
            "hold_sec": 0,
        },
        "medium": {
            "sets": 3,
            "reps": "8-12",
            "tempo": "controlled",
            "rom": "80-90%",
            "rest_sec": "45-60",
            "hold_sec": 0,
        },
        "hard": {
            "sets": "3-4",
            "reps": "12-15",
            "tempo": "controlled + 1s hold",
            "rom": "100% (if no pain)",
            "rest_sec": "30-45",
            "hold_sec": 1,
        },
    }

    params = presets[level].copy()

    # Extra-safe rule
    if age_group == "older" and pain_level == "high":
        params.update({
            "sets": 2,
            "reps": "5-6",
            "tempo": "very slow",
            "rom": "40-60%",
            "rest_sec": "90",
            "hold_sec": 0,
        })
        level = "extra-safe"

    return {"exercise_id": exercise_id, "level": level, "params": params}


def main():
    parser = argparse.ArgumentParser(
        description="Unified Rehab Assistant (Module A+B+C): recommendation + execution scoring + risk"
    )

    parser.add_argument(
        "--area",
        choices=["shoulder", "knee_leg", "back_posture"],
        required=True,
        help="Pain/exercise area"
    )

    parser.add_argument(
        "--video",
        required=True,
        help="Path to video file (.mp4/.avi/.mov)"
    )

    parser.add_argument(
        "--age_group",
        choices=["young", "older"],
        required=True,
        help="Age group"
    )

    parser.add_argument(
        "--pain_level",
        choices=["low", "mid", "high"],
        required=True,
        help="Pain level"
    )

    # Optional parameters for risk pipeline
    parser.add_argument("--window_sec", type=float, default=1.0)
    parser.add_argument("--stride_sec", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.4)
    parser.add_argument("--last_n", type=int, default=5)

    args = parser.parse_args()

    # Module A: recommendation
    rec = recommend(args.area, args.age_group, args.pain_level)

    # Module B+C: scoring + risk
    model_path = MODEL_PATHS[args.area]
    risk_fn = RISK_FUNCS[args.area]

    model_pack = joblib.load(model_path)

    report = risk_fn(
        args.video,
        model_pack,
        window_sec=args.window_sec,
        stride_sec=args.stride_sec,
        alpha=args.alpha,
        last_n=args.last_n
    )

    if report is None:
        print("❌ Could not compute risk (no landmarks detected).")
        return

    decision = decide_action(
        age_group=args.age_group,
        pain_level=args.pain_level,
        risk=report["risk"],
        risk_peak=report.get("risk_peak"),
    )

    # Print unified output
    print("\n==============================")
    print("UNIFIED REHAB ASSISTANT RESULT")
    print("==============================")
    print("area:", args.area)
    print("video:", report["video_path"])
    print("age_group:", args.age_group)
    print("pain_level:", args.pain_level)

    print("\n--- RECOMMENDATION (Module A) ---")
    print("exercise:", rec["exercise_id"])
    print("level:", rec["level"])
    for k, v in rec["params"].items():
        print(f"{k}: {v}")

    print("\n--- EXECUTION SCORING (Module B + C) ---")
    print("verdict:", report.get("verdict"))
    print("risk:", report["risk"])
    print("risk_peak:", report.get("risk_peak"))
    print("p_final:", report.get("p_final"))
    print("num_windows:", report.get("num_windows"))

    print("\n--- ASSISTANT DECISION (Module C) ---")
    for k, v in decision.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()


import argparse
import joblib

from risk_arm_raise import risk_from_video
from assistant_logic import decide_action

MODEL_PATH = "models/arm_raise_rf_window.joblib"

def main():
    parser = argparse.ArgumentParser(
        description="Risk inference for Arm Raise (shoulder) exercise"
    )

    parser.add_argument(
        "video",
        type=str,
        help="Path to input video (.mp4, .avi, .mov)"
    )

    parser.add_argument(
        "--age_group",
        type=str,
        choices=["young", "older"],
        required=True,
        help="Age group: young or older"
    )

    parser.add_argument(
        "--pain_level",
        type=str,
        choices=["low", "mid", "high"],
        required=True,
        help="Pain level: low, mid or high"
    )

    # optional knobs (ако искаш да тестваш)
    parser.add_argument("--window_sec", type=float, default=1.0)
    parser.add_argument("--stride_sec", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.4)
    parser.add_argument("--last_n", type=int, default=5)

    args = parser.parse_args()

    model_pack = joblib.load(MODEL_PATH)

    report = risk_from_video(
        args.video,
        model_pack,
        window_sec=args.window_sec,
        stride_sec=args.stride_sec,
        alpha=args.alpha,
        last_n=args.last_n
    )

    if report is None:
        print("Could not compute risk (no landmarks detected).")
        return

    print("\n--- ARM RAISE | RISK REPORT ---")
    print("video:", report["video_path"])
    print("verdict:", report["verdict"])
    print("risk:", report["risk"])
    print("risk_peak:", report.get("risk_peak"))
    print("p_final:", report["p_final"])
    print("num_windows:", report["num_windows"])

    decision = decide_action(
        age_group=args.age_group,
        pain_level=args.pain_level,
        risk=report["risk"],
        risk_peak=report.get("risk_peak"),
    )

    print("\n--- ASSISTANT DECISION ---")
    print("age_group:", args.age_group)
    print("pain_level:", args.pain_level)
    for k, v in decision.items():
        print(f"{k}: {v}")

if __name__ == "__main__":
    main()

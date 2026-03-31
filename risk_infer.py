import argparse
import joblib

from risk_sit_to_stand import risk_from_video
from assistant_logic import decide_action

MODEL_PATH = "models/sit_to_stand_rf_window.joblib"

def main():
    parser = argparse.ArgumentParser(
        description="Risk inference for Sit To Stand exercise"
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

    args = parser.parse_args()

    # 1️⃣ Load trained model
    model_pack = joblib.load(MODEL_PATH)

    # 2️⃣ Compute risk
    report = risk_from_video(args.video, model_pack)
    if report is None:
        print("❌ Could not compute risk (no landmarks detected).")
        return

    print("\n--- RISK REPORT ---")
    print("video:", report["video_path"])
    print("verdict:", report["verdict"])
    print("risk:", report["risk"])
    print("p_final:", report["p_final"])
    print("risk_peak:", report.get("risk_peak"))
    print("num_windows:", report["num_windows"])

    # 3️⃣ Assistant decision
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

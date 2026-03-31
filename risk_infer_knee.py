import argparse
import joblib

from risk_knee_extension import risk_from_video
from assistant_logic import decide_action

MODEL_PATH = "models/knee_extension_rf_window.joblib"

def main():
    parser = argparse.ArgumentParser(
        description="Risk inference for Knee Extension (knee_leg)"
    )

    parser.add_argument("video", type=str, help="Path to input video")
    parser.add_argument("--age_group", choices=["young", "older"], required=True)
    parser.add_argument("--pain_level", choices=["low", "mid", "high"], required=True)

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
        print("❌ Could not compute risk (no landmarks detected).")
        return

    print("\n--- KNEE EXTENSION | RISK REPORT ---")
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

import os
import tempfile
import joblib
import streamlit as st

from assistant_logic import decide_action

# Risk functions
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
    exercise_map = {
        "shoulder": "shoulder_basic_1 (Arm Raise)",
        "knee_leg": "knee_basic_1 (Knee Extension)",
        "back_posture": "back_basic_1 (Sit To Stand)",
    }
    exercise_id = exercise_map[area]

    if age_group == "young":
        level = "hard" if pain_level == "low" else ("medium" if pain_level == "mid" else "easy")
    else:
        level = "medium" if pain_level == "low" else "easy"

    presets = {
        "easy": {"sets": 2, "reps": "6-8", "tempo": "3s up / 3s down", "rom": "60-70%", "rest_sec": "60-90", "hold_sec": 0},
        "medium": {"sets": 3, "reps": "8-12", "tempo": "controlled", "rom": "80-90%", "rest_sec": "45-60", "hold_sec": 0},
        "hard": {"sets": "3-4", "reps": "12-15", "tempo": "controlled + 1s hold", "rom": "100% (if no pain)", "rest_sec": "30-45", "hold_sec": 1},
    }

    params = presets[level].copy()

    if age_group == "older" and pain_level == "high":
        params.update({"sets": 2, "reps": "5-6", "tempo": "very slow", "rom": "40-60%", "rest_sec": "90", "hold_sec": 0})
        level = "extra-safe"

    return {"exercise_id": exercise_id, "level": level, "params": params}


def save_uploaded_video(uploaded_file):
    suffix = os.path.splitext(uploaded_file.name)[-1].lower()
    if suffix not in [".mp4", ".avi", ".mov", ".mkv"]:
        return None, "Unsupported file type. Please upload .mp4/.avi/.mov/.mkv"

    tmp_dir = tempfile.mkdtemp(prefix="rehab_demo_")
    tmp_path = os.path.join(tmp_dir, uploaded_file.name)
    with open(tmp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return tmp_path, None


def main():
    st.set_page_config(page_title="Rehab Assistant Demo", layout="wide")
    st.title("🧠 Intelligent Rehab Assistant (Demo UI)")
    st.caption("Module A: Recommendation (rules) • Module B: Pose-based scoring • Module C: Risk + decision")

    # Sidebar inputs
    st.sidebar.header("Inputs")

    area = st.sidebar.selectbox("Area", ["shoulder", "knee_leg", "back_posture"])
    age_group = st.sidebar.selectbox("Age group", ["young", "older"])
    pain_level = st.sidebar.selectbox("Pain level", ["low", "mid", "high"])

    st.sidebar.markdown("---")
    st.sidebar.subheader("Risk settings (optional)")
    window_sec = st.sidebar.slider("window_sec", 0.5, 2.0, 1.0, 0.1)
    stride_sec = st.sidebar.slider("stride_sec", 0.1, 1.5, 0.5, 0.1)
    alpha = st.sidebar.slider("EMA alpha", 0.05, 0.9, 0.4, 0.05)
    last_n = st.sidebar.slider("last_n windows", 1, 15, 5, 1)

    uploaded = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Module A — Recommendation")
        rec = recommend(area, age_group, pain_level)
        st.write(f"**Exercise:** {rec['exercise_id']}")
        st.write(f"**Level:** {rec['level']}")
        st.json(rec["params"])

    with col2:
        st.subheader("Run analysis (Module B + C)")
        if uploaded is None:
            st.info("Upload a video to start.")
            return

        video_path, err = save_uploaded_video(uploaded)
        if err:
            st.error(err)
            return

        st.video(uploaded)

        if st.button("▶ Run scoring + risk"):
            # Load model
            model_path = MODEL_PATHS[area]
            risk_fn = RISK_FUNCS[area]

            if not os.path.exists(model_path):
                st.error(f"Model not found: {model_path}")
                return

            model_pack = joblib.load(model_path)

            with st.spinner("Processing video (pose extraction + risk scoring)..."):
                report = risk_fn(
                    video_path,
                    model_pack,
                    window_sec=window_sec,
                    stride_sec=stride_sec,
                    alpha=alpha,
                    last_n=last_n
                )

            if report is None:
                st.error("No landmarks detected. Try another video or check video quality.")
                return

            decision = decide_action(
                age_group=age_group,
                pain_level=pain_level,
                risk=report["risk"],
                risk_peak=report.get("risk_peak"),
            )

            st.success("Done ✅")

            st.subheader("Results")
            # Quick “traffic light”
            action = decision.get("action", "")
            if action == "OK":
                st.markdown("### ✅ OK")
            elif action == "CORRECT_FORM":
                st.markdown("### ⚠️ Needs correction")
            else:
                st.markdown("### 🛑 STOP")

            st.write("**Verdict:**", report.get("verdict"))
            st.metric("Risk", f"{report['risk']:.3f}")
            if report.get("risk_peak") is not None:
                st.metric("Peak risk", f"{report['risk_peak']:.3f}")
            if report.get("p_final") is not None:
                st.metric("p_final", f"{report['p_final']:.3f}")

            st.write("**Decision parameters (adaptive):**")
            st.json(decision)

            # Optional: show timeline arrays (for debugging/demo)
            with st.expander("Show timeline details (p_correct windows / EMA)"):
                st.write("num_windows:", report.get("num_windows"))
                st.write("windows_sec:", report.get("windows_sec"))
                st.write("p_correct_windows:", report.get("p_correct_windows"))
                st.write("p_correct_ema:", report.get("p_correct_ema"))


if __name__ == "__main__":
    main()

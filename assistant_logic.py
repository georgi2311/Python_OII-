import numpy as np

def decide_action(age_group, pain_level, risk, risk_peak=None):
    """
    age_group: 'young' | 'older'
    pain_level: 'low' | 'mid' | 'high'
    risk: final smoothed risk (0–1)
    risk_peak: worst-moment risk (optional, 0–1)
    """

    # --- Base decision from smoothed risk ---
    if risk > 0.6:
        action = "STOP"
    elif risk > 0.3:
        action = "CORRECT_FORM"
    else:
        action = "OK"

    # --- Extra safety: if peak risk is high, escalate ---
    if risk_peak is not None and risk_peak > 0.7:
        action = "STOP"

    # --- Base scaling from pain level ---
    if pain_level == "high":
        rom_scale = 0.6
        reps_scale = 0.7
        rest_add = 30
    elif pain_level == "mid":
        rom_scale = 0.8
        reps_scale = 0.85
        rest_add = 15
    else:  # low
        rom_scale = 1.0
        reps_scale = 1.0
        rest_add = 0

    # --- Risk-based regression ---
    if action == "STOP":
        rom_scale *= 0.7
        reps_scale *= 0.7
        rest_add += 30
    elif action == "CORRECT_FORM":
        rom_scale *= 0.85
        reps_scale *= 0.9
        rest_add += 15

    # --- Extra-safe rule ---
    if age_group == "older" and pain_level == "high":
        rom_scale = min(rom_scale, 0.6)
        reps_scale = min(reps_scale, 0.7)
        rest_add = max(rest_add, 30)

    return {
        "action": action,
        "rom_scale": round(rom_scale, 2),
        "reps_scale": round(reps_scale, 2),
        "rest_add_seconds": rest_add,
        "risk": round(risk, 3),
        "risk_peak": None if risk_peak is None else round(risk_peak, 3),
    }

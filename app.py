# ===========================
# 🩺 AI Medical Diagnosis System
# Diagnosis + Treatment Recommendations (Final Professional UI)
# ===========================

import os
import traceback
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
import streamlit as st
import threading
import requests
import time
import joblib

# ----------------------------
# Model & API Setup
# ----------------------------
FEATURE_ORDER = ["id", "age", "sex", "dataset", "cp", "trestbps", "chol", "fbs",
                 "restecg", "thalch", "exang", "oldpeak", "slope", "ca", "thal"]

app = Flask(__name__)
CORS(app)

MODEL_PATH = "model/heart_disease_model.pkl"
model = None

try:
    model = joblib.load(MODEL_PATH)
    print("✅ Model loaded successfully.")
except Exception as e:
    model = None
    print(f"❌ Error loading model: {e}")

# ----------------------------
# Utility Functions
# ----------------------------
def _risk_level(prob: float):
    if prob is None:
        return "Unknown", "#7f8c8d"
    if prob < 0.40:
        return "Low", "#2ecc71"
    if prob < 0.70:
        return "Moderate", "#f39c12"
    return "High", "#e74c3c"


def _generate_recommendations(inputs: dict, prob: float):
    recs = []
    alerts = []

    age = inputs["age"]
    sex = "Male" if int(inputs["sex"]) == 1 else "Female"
    trestbps = inputs["trestbps"]
    chol = inputs["chol"]
    fbs = inputs["fbs"]
    thalch = inputs["thalch"]
    exang = inputs["exang"]
    oldpeak = inputs["oldpeak"]
    cp = inputs["cp"]
    ca = inputs["ca"]
    thal = inputs["thal"]

    level, _color = _risk_level(prob)
    summary = f"Risk category: {level}"

    # Recommendations
    if prob is not None:
        if prob >= 0.70:
            recs += [
                "Urgent cardiology evaluation.",
                "Order 12-lead ECG and cardiac troponin (if symptomatic).",
                "Consider stress testing or imaging (e.g., stress echo or nuclear).",
                "Optimize risk factors: BP, lipids, diabetes; initiate guideline-directed therapy as appropriate."
            ]
        elif prob >= 0.40:
            recs += [
                "Schedule cardiology follow-up.",
                "Baseline 12-lead ECG; consider exercise stress test depending on symptoms.",
                "Lifestyle counseling: diet (DASH/Mediterranean), physical activity, weight management.",
                "Reassess in 1–3 months or earlier if symptoms progress."
            ]
        else:
            recs += [
                "Reassure; continue routine risk-factor optimization.",
                "Lifestyle counseling: nutrition, activity, smoking cessation if relevant.",
                "Periodic monitoring of BP, lipids, and fasting glucose."
            ]

    # Conditional recommendations
    if trestbps >= 140:
        recs.append("Elevated BP: confirm with repeat measurements/home BP; manage per hypertension guidelines.")
    if chol >= 240:
        recs.append("High cholesterol: obtain fasting lipid panel; consider statin eligibility per ASCVD risk.")
    if fbs == 1:
        recs.append("Fasting blood sugar >120 mg/dl: screen for diabetes (HbA1c, repeat FPG).")
    if exang == 1:
        recs.append("Exercise-induced angina reported: prioritize functional testing and activity modification until workup.")
    if oldpeak >= 2.0:
        alerts.append("ST depression ≥2.0: consider ischemia—expedite diagnostic testing.")
    if cp >= 2:
        recs.append("Typical/atypical angina pattern: characterize symptom onset, duration, and triggers; consider anti-anginal therapy per guideline.")
    if thalch < 85 and age > 60:
        recs.append("Low peak HR for age: consider chronotropic incompetence evaluation if symptomatic.")
    if ca >= 2:
        recs.append("Multiple major vessels noted: correlate with imaging if available and review CAD history.")
    if thal == 2 or thal == 3:
        recs.append("Abnormal thal finding: correlate with prior perfusion studies if any.")

    if (prob or 0) >= 0.85 or oldpeak >= 3.0 or (exang == 1 and cp >= 2):
        alerts.append("High likelihood of ischemia: consider urgent evaluation if symptoms are ongoing or unstable.")
    if age >= 75 and (prob or 0) >= 0.6:
        alerts.append("Elderly with elevated risk—consider lower threshold for inpatient observation depending on presentation.")

    # Remove duplicates
    def _dedup(seq):
        seen, out = set(), []
        for s in seq:
            if s not in seen:
                seen.add(s)
                out.append(s)
        return out

    return summary, _dedup(recs), _dedup(alerts)

# ----------------------------
# Flask Route
# ----------------------------
@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"ok": False, "error": "Model not loaded"}), 500

    try:
        data = request.get_json()
        missing = [f for f in FEATURE_ORDER if f not in data]
        if missing:
            return jsonify({"ok": False, "error": f"Missing features: {missing}"}), 400

        row = [float(data[f]) for f in FEATURE_ORDER]
        X = np.array([row], dtype=float)

        y_pred = int(model.predict(X)[0])
        try:
            proba = float(model.predict_proba(X)[0][1])
        except Exception:
            proba = None

        inputs = {k: float(data[k]) if k not in ["sex", "fbs", "exang"] else int(data[k]) for k in FEATURE_ORDER}
        summary, recs, alerts = _generate_recommendations(inputs, proba)
        level, color = _risk_level(proba)

        return jsonify({
            "ok": True,
            "prediction": y_pred,
            "positive_probability": proba,
            "risk_level": level,
            "recommendation_summary": summary,
            "recommendations": recs,
            "alerts": alerts
        })

    except Exception as e:
        return jsonify({"ok": False, "error": str(e), "trace": traceback.format_exc()}), 500


# ----------------------------
# Streamlit UI
# ----------------------------
def run_streamlit():
    st.set_page_config(page_title="AI Medical Diagnosis System", page_icon="🩺", layout="wide")
    st.title("🩺 Interactive Disease Diagnosis Demo")
    st.markdown("Enter the patient’s medical information and click Diagnose.")
    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("👤 Patient Info")
        dataset = st.selectbox("Dataset", ["Cleveland", "Hungary", "VA", "Switzerland"], key="dataset_select")
        dataset_value = {"Cleveland": 0, "Hungary": 1, "VA": 2, "Switzerland": 3}[dataset]
        age = st.number_input("Age", 20, 90, 50, key="age_input")
        sex = st.selectbox("Gender", ["Male", "Female"], key="gender_select")
        cp = st.number_input("Chest Pain Type (cp)", 0, 3, 1, key="cp_input")
        trestbps = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120, key="trestbps_input")
        chol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200, key="chol_input")

    with col2:
        st.subheader("🧬 Medical & Exercise Data")
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"], key="fbs_select")
        restecg = st.number_input("Rest ECG (0–2)", 0, 2, 1, key="restecg_input")
        thalch = st.number_input("Max Heart Rate Achieved", 70, 210, 150, key="thalch_input")
        exang = st.selectbox("Exercise Induced Angina", ["No", "Yes"], key="exang_select")
        oldpeak = st.number_input("ST Depression (oldpeak)", 0.0, 6.0, 1.0, step=0.1, key="oldpeak_input")
        slope = st.number_input("Slope", 0, 2, 1, key="slope_input")
        ca = st.number_input("Major Vessels (0–3)", 0, 3, 0, key="ca_input")
        thal = st.number_input("Thal", 0, 3, 1, key="thal_input")

    st.divider()

    if st.button("🔍 Diagnose"):
        payload = {
            "id": 1,
            "age": age,
            "sex": 1 if sex == "Male" else 0,
            "dataset": dataset_value,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": 1 if fbs == "Yes" else 0,
            "restecg": restecg,
            "thalch": thalch,
            "exang": 1 if exang == "Yes" else 0,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal
        }

        try:
            resp = requests.post("http://localhost:5000/predict", json=payload)
            result = resp.json()

            if result.get("ok"):
                proba = result.get("positive_probability")
                risk_level = result.get("risk_level", "Unknown")
                prob_pct = f"{proba*100:.2f}%" if proba is not None else "N/A"
                recs = result.get("recommendations", [])
                alerts = result.get("alerts", [])
                summary = result.get("recommendation_summary", "")

                st.success(f"Risk Level: {risk_level} | Probability: {prob_pct}")
                if alerts:
                    st.error("🚨 Alerts:")
                    for a in alerts:
                        st.write(f"- {a}")
                if recs:
                    st.info("🩺 Recommendations:")
                    for r in recs:
                        st.write(f"- {r}")
            else:
                st.error(result.get("error", "Unknown error."))
        except Exception as e:
            st.error(f"❌ Connection Error: {e}")

# ----------------------------
# Run Both
# ----------------------------
def run_flask():
    app.run(host="127.0.0.1", port=5000, debug=False)

if __name__ == "__main__":
    threading.Thread(target=run_flask, daemon=True).start()
    time.sleep(2)
    run_streamlit()
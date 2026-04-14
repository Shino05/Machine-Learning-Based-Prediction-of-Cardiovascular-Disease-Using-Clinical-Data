import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import joblib
import streamlit as st
 
# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="CVD Prediction Dashboard",
    page_icon="❤️",
    layout="wide"
)
 
# ── Load models ───────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
 
@st.cache_resource
def load_models():
    rf       = joblib.load(os.path.join(BASE_DIR, "rf_model.pkl"))
    xgb      = joblib.load(os.path.join(BASE_DIR, "xgb_model.pkl"))
    scaler   = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
    features = joblib.load(os.path.join(BASE_DIR, "feature_names.pkl"))
    return rf, xgb, scaler, features
 
loaded_rf, loaded_xgb, loaded_scaler, loaded_features = load_models()
 
# ── Prediction function ───────────────────────────────────────
def predict_cvd(patient_data, model_name="Random Forest"):
    model      = loaded_rf if model_name == "Random Forest" else loaded_xgb
    input_row  = np.array([[patient_data[f] for f in loaded_features]])
    prediction = model.predict(input_row)[0]
    probability= model.predict_proba(input_row)[0][1]
 
    if probability < 0.33:
        risk_level = "🟢 LOW RISK"
    elif probability < 0.66:
        risk_level = "🟡 MODERATE RISK"
    else:
        risk_level = "🔴 HIGH RISK"
 
    return {
        "prediction":  int(prediction),
        "probability": round(float(probability), 4),
        "risk_level":  risk_level,
        "diagnosis":   "Cardiovascular Disease Detected" if prediction == 1 else "No CVD Detected"
    }
 
# ══════════════════════════════════════════════════════════════
#   HEADER
# ══════════════════════════════════════════════════════════════
st.title("❤️ Cardiovascular Disease Prediction Dashboard")
st.markdown("Enter a patient's clinical values to predict CVD risk using trained ML models.")
st.divider()
 
# ══════════════════════════════════════════════════════════════
#   SIDEBAR — Patient Input
# ══════════════════════════════════════════════════════════════
st.sidebar.header("🧑‍⚕️ Patient Clinical Data")
st.sidebar.markdown("Fill in the patient details below:")
 
age               = st.sidebar.slider("Age (years)",               20, 80, 55)
gender            = st.sidebar.selectbox("Gender",                 ["Male", "Female"])
chestpain         = st.sidebar.selectbox("Chest Pain Type",        ["0 - Typical Angina", "1 - Atypical", "2 - Non-anginal", "3 - Asymptomatic"])
restingBP         = st.sidebar.slider("Resting Blood Pressure",    80, 200, 130)
serumcholestrol   = st.sidebar.slider("Serum Cholesterol (mg/dl)", 100, 400, 240)
fastingbloodsugar = st.sidebar.selectbox("Fasting Blood Sugar > 120 mg/dl", ["No (0)", "Yes (1)"])
restingrelectro   = st.sidebar.selectbox("Resting ECG",            ["0 - Normal", "1 - ST-T Abnormality", "2 - LV Hypertrophy"])
maxheartrate      = st.sidebar.slider("Max Heart Rate",            60, 220, 150)
exerciseangia     = st.sidebar.selectbox("Exercise Induced Angina",["No (0)", "Yes (1)"])
oldpeak           = st.sidebar.slider("Oldpeak (ST Depression)",   0.0, 6.0, 2.3, step=0.1)
slope             = st.sidebar.selectbox("Slope of ST Segment",    ["0", "1", "2"])
noofmajorvessels  = st.sidebar.selectbox("No. of Major Vessels",   ["0", "1", "2", "3"])
model_choice      = st.sidebar.radio("Choose Model", ["Random Forest", "XGBoost"])
 
# Parse inputs
patient = {
    "age":                age,
    "gender":             1 if gender == "Male" else 0,
    "chestpain":          int(chestpain[0]),
    "restingBP":          restingBP,
    "serumcholestrol":    serumcholestrol,
    "fastingbloodsugar":  1 if fastingbloodsugar == "Yes (1)" else 0,
    "restingrelectro":    int(restingrelectro[0]),
    "maxheartrate":       maxheartrate,
    "exerciseangia":      1 if exerciseangia == "Yes (1)" else 0,
    "oldpeak":            oldpeak,
    "slope":              int(slope),
    "noofmajorvessels":   int(noofmajorvessels),
}
 
# ══════════════════════════════════════════════════════════════
#   PREDICTION RESULT
# ══════════════════════════════════════════════════════════════
result = predict_cvd(patient, model_name=model_choice)
 
col1, col2, col3, col4 = st.columns(4)
 
with col1:
    st.metric("Model Used", model_choice)
 
with col2:
    st.metric("Diagnosis", result["diagnosis"])
 
with col3:
    st.metric("CVD Probability", f"{result['probability']*100:.1f}%")
 
with col4:
    st.metric("Risk Level", result["risk_level"])
 
# Coloured alert box
if result["prediction"] == 1:
    st.error(f"⚠️  **{result['diagnosis']}** — CVD probability is **{result['probability']*100:.1f}%**. Immediate medical review recommended.")
else:
    st.success(f"✅  **{result['diagnosis']}** — CVD probability is **{result['probability']*100:.1f}%**. Continue routine monitoring.")
 
st.divider()
 
# ══════════════════════════════════════════════════════════════
#   BATCH DASHBOARD CHARTS
# ══════════════════════════════════════════════════════════════
st.subheader("📊 Population-Level CVD Dashboard")
st.caption("Based on 200 simulated patients using the trained model.")
 
# Generate dummy batch data
np.random.seed(42)
n = 200
dummy = pd.DataFrame({
    "age":               np.random.randint(30, 75, n),
    "gender":            np.random.randint(0, 2, n),
    "chestpain":         np.random.randint(0, 4, n),
    "restingBP":         np.random.randint(90, 180, n),
    "serumcholestrol":   np.random.randint(150, 350, n),
    "fastingbloodsugar": np.random.randint(0, 2, n),
    "restingrelectro":   np.random.randint(0, 3, n),
    "maxheartrate":      np.random.randint(70, 200, n),
    "exerciseangia":     np.random.randint(0, 2, n),
    "oldpeak":           np.round(np.random.uniform(0, 6, n), 1),
    "slope":             np.random.randint(0, 3, n),
    "noofmajorvessels":  np.random.randint(0, 4, n),
})
 
model_b = loaded_rf if model_choice == "Random Forest" else loaded_xgb
probs   = model_b.predict_proba(dummy[loaded_features].values)[:, 1]
preds   = model_b.predict(dummy[loaded_features].values)
 
dummy["cvd_probability"] = np.round(probs, 4)
dummy["cvd_prediction"]  = preds
dummy["diagnosis"]        = dummy["cvd_prediction"].map({0: "No CVD", 1: "CVD Detected"})
dummy["risk_level"]       = pd.cut(
    dummy["cvd_probability"],
    bins=[0, 0.33, 0.66, 1.0],
    labels=["LOW", "MODERATE", "HIGH"],
    include_lowest=True
)
 
# Three charts side by side
c1, c2, c3 = st.columns(3)
 
with c1:
    st.markdown("**Diagnosis Distribution**")
    fig1, ax1 = plt.subplots(figsize=(4, 4))
    diag_counts = dummy["diagnosis"].value_counts()
    ax1.pie(diag_counts, labels=diag_counts.index, autopct="%1.1f%%",
            colors=["#2ecc71", "#e74c3c"], startangle=90)
    st.pyplot(fig1)
    plt.close()
 
with c2:
    st.markdown("**Risk Level Distribution**")
    fig2, ax2 = plt.subplots(figsize=(4, 4))
    risk_counts = dummy["risk_level"].value_counts().reindex(["LOW", "MODERATE", "HIGH"])
    bars = ax2.bar(risk_counts.index, risk_counts.values,
                   color=["#2ecc71", "#f39c12", "#e74c3c"])
    for bar, v in zip(bars, risk_counts.values):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 0.5,
                 str(v), ha="center", fontweight="bold")
    ax2.set_ylabel("Patients")
    st.pyplot(fig2)
    plt.close()
 
with c3:
    st.markdown("**Probability Distribution**")
    fig3, ax3 = plt.subplots(figsize=(4, 4))
    cvd_pos = dummy[dummy["cvd_prediction"] == 1]["cvd_probability"]
    cvd_neg = dummy[dummy["cvd_prediction"] == 0]["cvd_probability"]
    ax3.hist(cvd_neg, bins=20, alpha=0.6, color="#2ecc71", label="No CVD")
    ax3.hist(cvd_pos, bins=20, alpha=0.6, color="#e74c3c", label="CVD Detected")
    ax3.set_xlabel("CVD Probability")
    ax3.set_ylabel("Count")
    ax3.legend()
    st.pyplot(fig3)
    plt.close()
 
st.divider()
 
# ══════════════════════════════════════════════════════════════
#   PATIENT INPUT SUMMARY TABLE
# ══════════════════════════════════════════════════════════════
st.subheader("🗂️ Current Patient Input Summary")
summary_df = pd.DataFrame({
    "Feature": loaded_features,
    "Value":   [patient[f] for f in loaded_features]
})
st.dataframe(summary_df, use_container_width=True, hide_index=True)
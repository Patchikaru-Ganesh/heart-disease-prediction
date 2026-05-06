import streamlit as st
import pickle
import numpy as np

# ── Page Config ──────────────────────────────────────
st.set_page_config(
    page_title="🫀 Heart Disease Predictor",
    page_icon="❤️",
    layout="wide"
)

import streamlit as st
import pickle
import numpy as np
import os

# ── Page Config ──────────────────────────────────────
st.set_page_config(
    page_title="🫀 Heart Disease Predictor",
    page_icon="❤️",
    layout="wide"
)

# ── Load Model & Scaler ──────────────────────────────
@st.cache_resource
def load_model():
    # Works both locally and on cloud
    base_path = os.path.dirname(os.path.dirname(__file__))
    model_path  = os.path.join(base_path, "models", "heart_model.pkl")
    scaler_path = os.path.join(base_path, "models", "scaler.pkl")

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

model, scaler = load_model()

# ── Header ───────────────────────────────────────────
st.title("🫀 Heart Disease Prediction System")
st.markdown("Fill in the **patient details** below to predict heart disease risk")
st.markdown("---")

# ── Input Form ───────────────────────────────────────
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("👤 Personal Info")
    age = st.number_input(
        "Age", min_value=1,
        max_value=120, value=45)
    sex = st.selectbox(
        "Sex", options=[1, 0],
        format_func=lambda x:
        "Male" if x == 1 else "Female")
    cp = st.selectbox(
        "Chest Pain Type",
        options=[0, 1, 2, 3],
        format_func=lambda x: {
            0: "Typical Angina",
            1: "Atypical Angina",
            2: "Non-Anginal Pain",
            3: "Asymptomatic"}[x])
    fbs = st.selectbox(
        "Fasting Blood Sugar > 120mg/dl",
        options=[1, 0],
        format_func=lambda x:
        "Yes" if x == 1 else "No")

with col2:
    st.subheader("🩺 Medical Info")
    trestbps = st.number_input(
        "Resting Blood Pressure",
        80, 200, 120)
    chol = st.number_input(
        "Cholesterol (mg/dl)",
        100, 600, 200)
    restecg = st.selectbox(
        "Resting ECG",
        options=[0, 1, 2],
        format_func=lambda x: {
            0: "Normal",
            1: "ST-T Abnormality",
            2: "Left Ventricular"}[x])
    thalach = st.number_input(
        "Max Heart Rate",
        60, 220, 150)

with col3:
    st.subheader("💓 Heart Info")
    exang = st.selectbox(
        "Exercise Induced Angina",
        options=[1, 0],
        format_func=lambda x:
        "Yes" if x == 1 else "No")
    oldpeak = st.number_input(
        "ST Depression (oldpeak)",
        0.0, 10.0, 1.0, step=0.1)
    slope = st.selectbox(
        "Slope of Peak Exercise ST",
        options=[0, 1, 2],
        format_func=lambda x: {
            0: "Upsloping",
            1: "Flat",
            2: "Downsloping"}[x])
    ca = st.selectbox(
        "Number of Major Vessels",
        options=[0, 1, 2, 3])
    thal = st.selectbox(
        "Thalassemia",
        options=[0, 1, 2, 3],
        format_func=lambda x: {
            0: "Normal",
            1: "Fixed Defect",
            2: "Reversible Defect",
            3: "Unknown"}[x])

st.markdown("---")

# ── Predict Button ───────────────────────────────────
if st.button("🔍 Predict Heart Disease",
             use_container_width=True):

    # Prepare input
    input_data = np.array([[
        age, sex, cp, trestbps, chol,
        fbs, restecg, thalach, exang,
        oldpeak, slope, ca, thal
    ]])

    # Scale and predict
    input_scaled = scaler.transform(input_data)
    prediction   = model.predict(input_scaled)[0]
    probability  = model.predict_proba(input_scaled)[0]

    st.markdown("---")
    st.markdown("## 🔬 Prediction Result")

    col_a, col_b = st.columns(2)

    with col_a:
        if prediction == 1:
            st.error("⚠️ High Risk — Heart Disease Detected!")
            st.markdown("""
            **Recommended Actions:**
            - 🏥 Consult a cardiologist immediately
            - 💊 Review current medications
            - 🥗 Follow heart healthy diet
            - 🚶 Light exercise as advised by doctor
            - 🚭 Avoid smoking and alcohol
            """)
        else:
            st.success("✅ Low Risk — No Heart Disease Detected!")
            st.markdown("""
            **Recommended Actions:**
            - ✅ Continue healthy lifestyle
            - 🏃 Regular exercise recommended
            - 🥗 Maintain balanced diet
            - 📅 Annual health checkups
            - 😴 Get adequate sleep
            """)

    with col_b:
        st.markdown("### 📊 Risk Analysis")
        risk_percent = probability[1] * 100

        # Risk meter
        if risk_percent < 30:
            st.success(f"Risk Level: {risk_percent:.1f}%")
        elif risk_percent < 60:
            st.warning(f"Risk Level: {risk_percent:.1f}%")
        else:
            st.error(f"Risk Level: {risk_percent:.1f}%")

        st.progress(int(risk_percent))

        st.metric(
            label="Heart Disease Probability",
            value=f"{risk_percent:.1f}%"
        )
        st.metric(
            label="Confidence Score",
            value=f"{max(probability)*100:.1f}%"
        )

# ── Footer ───────────────────────────────────────────
st.markdown("---")
st.markdown(
    "⚠️ **Disclaimer:** This tool is for "
    "educational purposes only. "
    "Always consult a qualified doctor "
    "for medical advice."
)
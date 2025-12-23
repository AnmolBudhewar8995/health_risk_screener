import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

st.set_page_config(layout="wide")
st.title("🩺 AI-Driven Health Risk Screener")
st.caption("Educational demo only — not medical advice")

model = joblib.load("models/health_model.pkl")

# ---------------- USER INPUT ----------------
st.sidebar.header("Enter Your Health Details")

age = st.sidebar.slider("Age", 18, 90, 35)
bmi = st.sidebar.slider("BMI", 15.0, 45.0, 24.0)
sys_bp = st.sidebar.slider("Systolic BP", 90, 200, 120)
dia_bp = st.sidebar.slider("Diastolic BP", 50, 120, 80)
chol = st.sidebar.slider("Cholesterol", 120, 350, 180)
glu = st.sidebar.slider("Fasting Glucose", 60, 300, 95)
hr = st.sidebar.slider("Heart Rate", 40, 130, 72)
activity = st.sidebar.slider("Physical Activity (days/week)", 0, 7, 3)
smoking = st.sidebar.checkbox("Smoker")

input_df = pd.DataFrame([{
    "age": age,
    "bmi": bmi,
    "systolic_bp": sys_bp,
    "diastolic_bp": dia_bp,
    "cholesterol": chol,
    "glucose": glu,
    "heart_rate": hr,
    "physical_activity": activity,
    "smoking": int(smoking)
}]).astype(float)

# ---------------- PREDICTION ----------------
if st.button("Assess My Risk"):
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0]

    risk_map = {0: "Low", 1: "Moderate", 2: "High"}
    st.subheader(f"🔍 Predicted Risk Level: **{risk_map[pred]}**")

    st.write("### Risk Probability")
    st.bar_chart(prob)

    # ---------------- SHAP EXPLANATION ----------------
    st.subheader("🔎 Why this prediction?")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_df)
    fig = shap.force_plot(
        explainer.expected_value[pred],
        shap_values[pred][0, :],
        input_df.iloc[0, :],
        matplotlib=True,
        show=False,
    )
    st.pyplot(fig)

    # ---------------- ADVICE ----------------
    st.subheader("💡 Lifestyle Suggestions")
    tips = []

    if bmi > 30:
        tips.append("Maintain a healthy weight with balanced diet and exercise.")
    if sys_bp > 140:
        tips.append("Monitor blood pressure and reduce salt intake.")
    if chol > 240:
        tips.append("Limit saturated fats and increase fiber intake.")
    if glu > 125:
        tips.append("Reduce sugar intake and monitor blood glucose.")
    if smoking:
        tips.append("Quitting smoking significantly lowers health risks.")
    if activity < 4:
        tips.append("Aim for at least 4–5 days of physical activity per week.")

    if not tips:
        st.success("Great habits! Keep maintaining a healthy lifestyle.")

    for t in tips:
        st.write("•", t)

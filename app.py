import streamlit as st
import joblib
import pandas as pd

# ──────── Load model, scaler, and feature names ─────────
model = joblib.load("logistic_regression_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_names = joblib.load("features.pkl")

# ──────── Streamlit UI ─────────────
st.set_page_config(page_title="Telco Churn Predictor", layout="centered")
st.title("📞 Telco Customer Churn Prediction")
st.markdown("Using **Logistic Regression** model")

# ──────── User Inputs ──────────────
tenure = st.slider("Tenure (months)", 0, 72, 12)
monthly_charges = st.number_input("Monthly Charges (₹)", 0.0, 1000.0, 500.0)
total_charges = st.number_input("Total Charges (₹)", 0.0, 10000.0, 3000.0)
contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
tech_support = st.selectbox("Tech Support", ["Yes", "No"])
online_security = st.selectbox("Online Security", ["Yes", "No"])
paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
payment_method = st.selectbox("Payment Method", [
    "Electronic check", "Mailed check",
    "Bank transfer (automatic)", "Credit card (automatic)"
])
senior_citizen = st.selectbox("Senior Citizen", ["Yes", "No"])
partner = st.selectbox("Has Partner", ["Yes", "No"])
dependents = st.selectbox("Has Dependents", ["Yes", "No"])

# ──────── Input Processing ─────────
row = {
    "tenure": tenure,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
    "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
    "Partner": 1 if partner == "Yes" else 0,
    "Dependents": 1 if dependents == "Yes" else 0,
    "PaperlessBilling": 1 if paperless_billing == "Yes" else 0,
    "TechSupport": 1 if tech_support == "Yes" else 0,
    "OnlineSecurity": 1 if online_security == "Yes" else 0,
}

def encode_ohe(value, prefix, choices):
    return {f"{prefix}_{choice}": 1 if value == choice else 0 for choice in choices[1:]}

row.update(encode_ohe(contract, "Contract", ["Month-to-month", "One year", "Two year"]))
row.update(encode_ohe(internet_service, "InternetService", ["DSL", "Fiber optic", "No"]))
row.update(encode_ohe(payment_method, "PaymentMethod", [
    "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
]))

# Fill all features
row_full = {col: row.get(col, 0) for col in feature_names}
input_df = pd.DataFrame([row_full])[feature_names]

# ──────── Prediction ───────────────
if st.button("📊 Predict Churn"):
    input_scaled = scaler.transform(input_df)
    pred = model.predict(input_scaled)[0]
    prob = model.predict_proba(input_scaled)[0][1]

    if pred == 1:
        st.error(f"⚠️ Customer is **likely to churn** (Probability: {prob:.2%})")
    else:
        st.success(f"✅ Customer is **likely to stay** (Probability: {(1 - prob):.2%})")

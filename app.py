import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("models/loan_prediction_model.pkl")

# Page settings
st.set_page_config(
    page_title="Loan Eligibility Prediction",
    page_icon="🏦",
    layout="centered"
)

# App title
st.title("🏦 Loan Eligibility Prediction System")
st.write("Enter the applicant's details below to predict loan eligibility.")

# Input fields
gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married", ["Yes", "No"])
dependents = st.selectbox("Number of Dependents", ["0", "1", "2", "3+"])
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("Self Employed", ["Yes", "No"])

applicant_income = st.number_input(
    "Applicant Income", min_value=0, value=5000
)

coapplicant_income = st.number_input(
    "Coapplicant Income", min_value=0, value=0
)

loan_amount = st.number_input(
    "Loan Amount (in thousands)", min_value=0, value=150
)

loan_term = st.selectbox(
    "Loan Amount Term (months)", [360, 180, 120, 240, 60, 36, 12]
)

credit_history = st.selectbox("Credit History", [1.0, 0.0])

property_area = st.selectbox(
    "Property Area", ["Urban", "Semiurban", "Rural"]
)

# Prediction button
if st.button("Predict Loan Eligibility"):

    input_data = pd.DataFrame([{
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area": property_area
    }])

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("Prediction: Loan Approved ✅")
    else:
        st.error("Prediction: Loan Not Approved ❌")

    st.info("This is a machine learning prediction, not an actual bank decision.")
import streamlit as st
import pandas as pd
import pickle

# Load Model and Scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("sc.pkl", "rb"))

# Page Configuration
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="wide"
)

# Sidebar
st.sidebar.title("🩺 Diabetes Prediction")
st.sidebar.info(
    "Enter patient details and click the Predict button."
)

# Title
st.title("🩺 Diabetes Prediction System")
st.write("Predict whether a patient is diabetic using Machine Learning.")

st.divider()

# Input Section
col1, col2 = st.columns(2)

with col1:
    st.subheader("Patient Information")
    Pregnancies = st.slider("Pregnancies", 0, 17, 1)
    Glucose = st.slider("Glucose", 0, 200, 120)
    BloodPressure = st.slider("Blood Pressure", 0, 140, 70)
    SkinThickness = st.slider("Skin Thickness", 0, 99, 20)

with col2:
    st.subheader("Medical Details")
    Insulin = st.slider("Insulin", 0, 900, 80)
    BMI = st.slider("BMI", 0.0, 70.0, 25.0)
    DiabetesPedigreeFunction = st.slider("Diabetes Pedigree Function", 0.0, 2.5, 0.47)
    Age = st.slider("Age", 1, 100, 33)

st.divider()

# Show Input Summary
st.subheader("Input Summary")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Glucose", Glucose)
c2.metric("BMI", BMI)
c3.metric("Age", Age)
c4.metric("Insulin", Insulin)

# Prediction
if st.button("🔍 Predict"):

    input_data = [[
        Pregnancies,
        Glucose,
        BloodPressure,
        SkinThickness,
        Insulin,
        BMI,
        DiabetesPedigreeFunction,
        Age
    ]]

    scaled_data = scaler.transform(input_data)
    prediction = model.predict(scaled_data)

    st.divider()
    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.error("⚠️ Patient is Diabetic")
    else:
        st.success("✅ Patient is Not Diabetic")

st.divider()
st.caption("Developed by Snehal Kolekar")
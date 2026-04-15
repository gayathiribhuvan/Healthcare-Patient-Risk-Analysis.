import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Page configuration
st.set_page_config(page_title="Healthcare Patient Risk Analysis", layout="centered")

st.title("🏥 Healthcare Patient Risk Analysis")
st.markdown("Predict test results and get doctor recommendations based on patient data.")

# Load model and encoders
@st.cache_resource
def load_assets():
    with open("healthcare_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("encoders.pkl", "rb") as f:
        encoders = pickle.load(f)
    return model, encoders

try:
    model, encoders = load_assets()
    feature_encoders = encoders['features']
    target_encoder = encoders['target']
except FileNotFoundError:
    st.error("Model files not found! Please run export_model.py first.")
    st.stop()

# Information Input
st.subheader("Patient Information")
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=0, max_value=120, value=30)
    gender = st.selectbox("Gender", feature_encoders['Gender'].classes_)
    blood_type = st.selectbox("Blood Type", feature_encoders['Blood Type'].classes_)

with col2:
    condition = st.selectbox("Medical Condition", feature_encoders['Medical Condition'].classes_)
    admission_type = st.selectbox("Admission Type", feature_encoders['Admission Type'].classes_)
    medication = st.selectbox("Medication", feature_encoders['Medication'].classes_)

# Prediction Logic
if st.button("Predict Risk Result"):
    # Prepare input data
    input_data = {
        'Age': age,
        'Gender': gender,
        'Blood Type': blood_type,
        'Medical Condition': condition,
        'Admission Type': admission_type,
        'Medication': medication
    }
    
    input_df = pd.DataFrame([input_data])
    
    # Encode inputs
    for col in ['Gender', 'Blood Type', 'Medical Condition', 'Admission Type', 'Medication']:
        input_df[col] = feature_encoders[col].transform(input_df[col])
    
    # Predict
    prediction_idx = model.predict(input_df)[0]
    result_label = target_encoder.inverse_transform([prediction_idx])[0]
    
    # Display Result
    st.divider()
    st.subheader(f"Predicted Result: {result_label}")
    
    # AI Doctor Recommendation Logic (Rule-based from notebook)
    recommendation = ""
    if result_label == "Normal":
        recommendation = f"Patient condition is stable. Continue taking {medication} as prescribed. Maintain a healthy lifestyle and attend regular check-ups."
    elif result_label == "Abnormal":
        recommendation = f"Patient shows abnormal results related to {condition}. Immediate medical attention is recommended. Continue {medication} and consult a specialist."
    else: # Inconclusive
        recommendation = f"Test results are inconclusive. Further diagnostic tests are required. Continue monitoring and follow prescribed medication: {medication}."
    
    st.info(f"**Doctor's Recommendation:**\n\n{recommendation}")

st.markdown("---")
st.caption("Developed for Lab Exam - Healthcare Risk Analysis System")

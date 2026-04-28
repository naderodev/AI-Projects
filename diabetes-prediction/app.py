import streamlit as st
import joblib
import numpy as np

model = joblib.load("../model/model.pkl")

st.title("Diabetes Prediction App")

glucose = st.slider("Glucose", 0, 200)
bmi = st.slider("BMI", 0.0, 50.0)
age = st.slider("Age", 0, 100)

if st.button("Predict"):
    data = np.array([[glucose, bmi, age]])
    prediction = model.predict(data)
    st.write("Prediction:", "Diabetic" if prediction[0] == 1 else "Not Diabetic")
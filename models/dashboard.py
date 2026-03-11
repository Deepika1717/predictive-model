import streamlit as st
import requests

st.title("AI Manufacturing Intelligence")

temperature = st.slider("Temperature", 50, 100, 80)
pressure = st.slider("Pressure", 1, 5, 3)
speed = st.slider("Machine Speed", 500, 2000, 1200)

if st.button("Predict"):

    data = {
        "Temperature_C": temperature,
        "Pressure_Bar": pressure,
        "Motor_Speed_RPM": speed
    }

    response = requests.post(
        "http://127.0.0.1:8000/predict",
        json=data
    )

    st.json(response.json())
from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI(title="Manufacturing AI System")

process_model = joblib.load("models/process_model.pkl")
process_scaler = joblib.load("models/process_scaler.pkl")

quality_model = joblib.load("models/quality_model.pkl")
quality_scaler = joblib.load("models/quality_scaler.pkl")

anomaly_model = joblib.load("anomaly_model.pkl")
anomaly_scaler = joblib.load("anomaly_scaler.pkl")


@app.get("/")
def home():
    return {"message": "AI Manufacturing System Running"}


@app.post("/predict")

def predict(data: dict):

    df = pd.DataFrame([data])

    process_scaled = process_scaler.transform(df)

    energy = process_model.predict(process_scaled)

    quality_scaled = quality_scaler.transform(df)

    quality = quality_model.predict(quality_scaled)

    anomaly_scaled = anomaly_scaler.transform(df)

    anomaly = anomaly_model.predict(anomaly_scaled)

    status = "Anomaly Detected 🚨" if anomaly[0] == -1 else "Normal"

    return {
        "Predicted_Energy_kW": float(energy[0]),
        "Hardness": float(quality[0][0]),
        "Friability": float(quality[0][1]),
        "Content_Uniformity": float(quality[0][2]),
        "Dissolution_Rate": float(quality[0][3]),
        "System_Status": status
    }
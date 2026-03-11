import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

print("Loading dataset for anomaly detection...")

data = pd.read_excel("Data/_h_batch_process_data.xlsx")

# Clean column names
data.columns = data.columns.str.strip()

# Convert categorical columns to numeric
data = pd.get_dummies(data)

# Remove batch id if present
X = data.drop(columns=["Batch_ID"], errors="ignore")

# Scaling
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# Train anomaly model
model = IsolationForest(
    n_estimators=200,
    contamination=0.05,
    random_state=42
)

print("Training anomaly model...")

model.fit(X_scaled)

# Save model
joblib.dump(model, "anomaly_model.pkl")
joblib.dump(scaler, "anomaly_scaler.pkl")

print("Anomaly model saved")
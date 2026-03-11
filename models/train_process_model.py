import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

print("Loading process dataset...")

data = pd.read_excel("Data/_h_batch_process_data.xlsx")

data.columns = data.columns.str.strip()
# Convert Phase text column to numbers
if "Phase" in data.columns:
    data = pd.get_dummies(data, columns=["Phase"])

target = "Power_Consumption_kW"

X = data.drop(columns=[target, "Batch_ID"], errors="ignore")
y = data[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = XGBRegressor(
    n_estimators=1200,
    learning_rate=0.03,
    max_depth=8,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=42
)

print("Training process model...")

model.fit(X_train, y_train)

pred = model.predict(X_test)

score = r2_score(y_test, pred)

print("Process Model R2:", score)

joblib.dump(model, "models/process_model.pkl")
joblib.dump(scaler, "models/process_scaler.pkl")

print("Process model saved")
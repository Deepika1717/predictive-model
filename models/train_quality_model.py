import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

print("Loading quality dataset...")

data = pd.read_excel("Data/_h_batch_production_data.xlsx")

data.columns = data.columns.str.strip()

targets = [
    "Hardness",
    "Friability",
    "Content_Uniformity",
    "Dissolution_Rate"
]

X = data.drop(columns=targets + ["Batch_ID"], errors="ignore")
y = data[targets]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = MultiOutputRegressor(
    XGBRegressor(
        n_estimators=900,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42
    )
)

print("Training quality model...")

model.fit(X_train, y_train)

pred = model.predict(X_test)

score = r2_score(y_test, pred)

print("Quality Model R2:", score)

joblib.dump(model, "models/quality_model.pkl")
joblib.dump(scaler, "models/quality_scaler.pkl")

print("Quality model saved")
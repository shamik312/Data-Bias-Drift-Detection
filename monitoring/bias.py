import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import precision_score, recall_score

# -----------------------------
# Load dataset
# -----------------------------
columns = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country",
    "income"
]

df = pd.read_csv("data/adult.csv", header=None, names=columns)
df = df.replace(" ?", np.nan).dropna()
df["income"] = df["income"].str.strip()

X = df.drop(columns=["income"])
y = df["income"].apply(lambda x: 1 if x.startswith(">50K") else 0)

# -----------------------------
# Load trained model
# -----------------------------
model = joblib.load("model/logistic_income_model.pkl")

# Predictions
y_pred = model.predict(X)

# -----------------------------
# Bias detection: Gender
# -----------------------------
print("\nBias Analysis by Gender")
for group in df["sex"].unique():
    idx = df["sex"] == group
    precision = precision_score(y[idx], y_pred[idx])
    recall = recall_score(y[idx], y_pred[idx])
    print(f"{group}: Precision={precision:.3f}, Recall={recall:.3f}")

# -----------------------------
# Bias detection: Race
# -----------------------------
print("\nBias Analysis by Race")
for group in df["race"].unique():
    idx = df["race"] == group
    precision = precision_score(y[idx], y_pred[idx])
    recall = recall_score(y[idx], y_pred[idx])
    print(f"{group}: Precision={precision:.3f}, Recall={recall:.3f}")

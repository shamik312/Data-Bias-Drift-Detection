from flask import Flask, render_template
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import precision_score, recall_score

app = Flask(__name__)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country",
    "income"
]

df = pd.read_csv("data/adult.csv", header=None, names=COLUMNS)
df = df.replace(" ?", np.nan).dropna()
df["income"] = df["income"].str.strip()

X = df.drop(columns=["income"])
y = df["income"].apply(lambda x: 1 if x.startswith(">50K") else 0)

# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------
model = joblib.load("model/logistic_income_model.pkl")
y_pred = model.predict(X)

# --------------------------------------------------
# BIAS CALCULATION
# --------------------------------------------------
bias_results = []

for group in df["sex"].unique():
    idx = df["sex"] == group
    bias_results.append({
        "group": f"Gender: {group}",
        "precision": round(precision_score(y[idx], y_pred[idx], zero_division=0), 3),
        "recall": round(recall_score(y[idx], y_pred[idx], zero_division=0), 3)
    })

for group in df["race"].unique():
    idx = df["race"] == group
    bias_results.append({
        "group": f"Race: {group}",
        "precision": round(precision_score(y[idx], y_pred[idx], zero_division=0), 3),
        "recall": round(recall_score(y[idx], y_pred[idx], zero_division=0), 3)
    })

# --------------------------------------------------
# DRIFT RESULTS (STATIC FROM PSI ANALYSIS)
# --------------------------------------------------
drift_results = [
    {"feature": "age", "psi": 0.33, "status": "significant"},
    {"feature": "education-num", "psi": 0.02, "status": "no"},
    {"feature": "hours-per-week", "psi": 0.18, "status": "moderate"}
]

# --------------------------------------------------
# ROUTE
# --------------------------------------------------
@app.route("/")
def index():
    return render_template(
        "index.html",
        bias=bias_results,
        drift=drift_results
    )

# --------------------------------------------------
# RUN APP
# --------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)

import pandas as pd
import numpy as np

# --------------------------------------------------
# PSI calculation function
# --------------------------------------------------
def calculate_psi(expected, actual, bins=10):
    """
    expected: baseline (training) feature values
    actual: new (production) feature values
    """
    breakpoints = np.percentile(expected, np.linspace(0, 100, bins + 1))

    expected_counts = np.histogram(expected, bins=breakpoints)[0]
    actual_counts = np.histogram(actual, bins=breakpoints)[0]

    expected_perc = expected_counts / len(expected)
    actual_perc = actual_counts / len(actual)

    psi = np.sum(
        (expected_perc - actual_perc)
        * np.log((expected_perc + 1e-10) / (actual_perc + 1e-10))
    )

    return psi


# --------------------------------------------------
# Load training data (baseline)
# --------------------------------------------------
columns = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country",
    "income"
]

df_train = pd.read_csv("data/adult.csv", header=None, names=columns)

# Clean data
df_train = df_train.replace(" ?", np.nan)
df_train = df_train.dropna()

# --------------------------------------------------
# FORCE numeric columns to numeric dtype (IMPORTANT)
# --------------------------------------------------
numeric_cols = [
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week"
]

for col in numeric_cols:
    df_train[col] = pd.to_numeric(df_train[col], errors="coerce")

df_train = df_train.dropna()

# --------------------------------------------------
# Simulate NEW incoming data (introduce drift)
# --------------------------------------------------
df_new = df_train.copy()

# Artificial drift
df_new["age"] = df_new["age"] + np.random.randint(5, 15, size=len(df_new))
df_new["hours-per-week"] = df_new["hours-per-week"] + np.random.randint(-5, 10, size=len(df_new))

# --------------------------------------------------
# Features to monitor for drift
# --------------------------------------------------
monitor_features = [
    "age",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week"
]

print("\nDATA DRIFT DETECTION (PSI)\n")

# --------------------------------------------------
# Compute PSI for each feature
# --------------------------------------------------
for feature in monitor_features:
    psi_value = calculate_psi(
        df_train[feature].values,
        df_new[feature].values
    )

    if psi_value < 0.1:
        status = "No drift"
    elif psi_value < 0.25:
        status = "Moderate drift"
    else:
        status = "Significant drift"

    print(f"{feature:20s} PSI = {psi_value:.3f} → {status}")

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
import joblib
import os

# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------
DATA_PATH = "data/adult.csv"

columns = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country",
    "income"
]

df = pd.read_csv(DATA_PATH, header=None, names=columns)

# Handle missing values
df = df.replace(" ?", np.nan).dropna()

# --------------------------------------------------
# 2. Define target
# --------------------------------------------------
X = df.drop(columns=["income"])
print(df["income"].value_counts())
#y = df["income"].apply(lambda x: 1 if x == ">50K" else 0)
df["income"] = df["income"].str.strip()

y = df["income"].apply(
    lambda x: 1 if x.startswith(">50K") else 0
)

# --------------------------------------------------
# 3. Separate feature types
# --------------------------------------------------
categorical_cols = X.select_dtypes(include="object").columns
numerical_cols = X.select_dtypes(exclude="object").columns

# --------------------------------------------------
# 4. Preprocessing
# --------------------------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", "passthrough", numerical_cols),
    ]
)

# --------------------------------------------------
# 5. Model
# --------------------------------------------------
model = LogisticRegression(max_iter=1000)

pipeline = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        ("model", model),
    ]
)

# --------------------------------------------------
# 6. Train-test split
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --------------------------------------------------
# 7. Train model
# --------------------------------------------------
pipeline.fit(X_train, y_train)

# --------------------------------------------------
# 8. Evaluate
# --------------------------------------------------
y_pred = pipeline.predict(X_test)

print("Baseline Model Performance")
print(f"Accuracy : {accuracy_score(y_test, y_pred):.3f}")
print(f"Precision: {precision_score(y_test, y_pred):.3f}")
print(f"Recall   : {recall_score(y_test, y_pred):.3f}")

# --------------------------------------------------
# 9. Save trained model
# --------------------------------------------------
os.makedirs("model", exist_ok=True)
joblib.dump(pipeline, "model/logistic_income_model.pkl")

print("Model saved as model/logistic_income_model.pkl")

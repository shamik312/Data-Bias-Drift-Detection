# ML Bias & Drift Monitoring System

## 📌 Project Overview
This project implements an **ML monitoring system** to analyze **bias** and **data drift** in a trained machine learning model. Instead of focusing only on prediction accuracy, the system evaluates **model fairness across demographic groups** and **data distribution changes over time**, which are critical challenges in real-world ML deployments.

The project uses the **Adult Income (Census) dataset** as a case study and demonstrates how monitoring logic can be applied to any tabular classification problem.

---

## 🎯 Problem Statement
Machine learning models may appear accurate during training but can:
- Perform **unequally across demographic groups** (bias)
- Become **unreliable over time** due to changing data distributions (drift)

This project addresses both issues by building:
- A **bias detection module** using group-wise performance metrics
- A **data drift detection module** using Population Stability Index (PSI)
- A **dashboard UI** to visualize model health

---

## 📊 Dataset
- **Dataset:** Adult Income Dataset (UCI Machine Learning Repository)
- **Task:** Binary classification  
  - `>50K` → High income  
  - `<=50K` → Low income
- **Sensitive Attributes:**  
  - Gender (`sex`)  
  - Race (`race`)

The dataset is widely used in fairness and responsible AI research.

---

## 🧠 Model
- **Algorithm:** Logistic Regression  
- **Why Logistic Regression?**
  - Interpretable baseline model
  - Commonly used in fairness analysis
  - Easier to reason about bias than complex models

The model is trained once and saved as a serialized file (`.pkl`) to simulate a deployed production model.

---

## ⚖️ Bias Detection
Bias is measured by comparing **group-wise performance metrics** across sensitive attributes.

### Metrics used:
- **Precision**
- **Recall**

### Interpretation:
- A lower recall for a group indicates the model is **missing qualified positive cases** for that group.
- Differences in recall or precision across groups signal **model bias**, not societal inequality.

---

## 📉 Data Drift Detection
Data drift is detected using **Population Stability Index (PSI)**, which compares feature distributions between:
- Training (baseline) data
- New or simulated incoming data

### PSI Thresholds:
| PSI Value | Interpretation |
|---------|---------------|
| < 0.1 | No drift |
| 0.1 – 0.25 | Moderate drift |
| > 0.25 | Significant drift |

Drift detection helps identify when a model may become outdated and require retraining.

---

## 🖥️ Dashboard (UI/UX)
A **Flask-based web dashboard** is used to visualize:
- Bias metrics across gender and race
- Drift status for key numerical features
- Overall system health

### Design principles:
- No user input (monitoring-only dashboard)
- Clear tables and color-coded drift indicators
- Focus on interpretability and decision support

import pandas as pd
import joblib

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

# Load test data
X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

# Load Random Forest model
model = joblib.load("models/random_forest.pkl")

# Fraud probabilities
probabilities = model.predict_proba(X_test)[:, 1]

print("\nFRAUDGUARD AI - THRESHOLD ANALYSIS")
print("----------------------------------")

print("PR-AUC:", round(average_precision_score(y_test, probabilities), 4))

# Compare thresholds
for threshold in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]:

    predictions = (probabilities >= threshold).astype(int)

    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    print(f"\nThreshold: {threshold}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")

print("\nThreshold Analysis Completed!")

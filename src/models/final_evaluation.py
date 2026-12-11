
import pandas as pd
import joblib

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score
)

# Load saved validation model
model = joblib.load("models/fraudguard_random_forest.pkl")

# Load test dataset
X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

# Load selected threshold
with open("models/best_threshold.txt", "r") as file:
    threshold = float(file.read())

# Predict fraud probabilities
probabilities = model.predict_proba(X_test)[:, 1]

# Apply fixed validation threshold
predictions = (probabilities >= threshold).astype(int)

print("\n===== FRAUDGUARD AI FINAL EVALUATION =====")

print("\nSelected Threshold:", threshold)

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print(
    "\nPR-AUC:",
    round(average_precision_score(y_test, probabilities), 4)
)

print("\nFinal Evaluation Completed!")

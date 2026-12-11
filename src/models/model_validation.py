
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

# Load original training data
X_train = pd.read_csv("data/processed/X_train.csv")
y_train = pd.read_csv("data/processed/y_train.csv").squeeze()

# Split training data into train and validation
X_fit, X_val, y_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

print("Training Records:", len(X_fit))
print("Validation Records:", len(X_val))
print("Validation Fraud Cases:", int(y_val.sum()))

# Train Random Forest
model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_fit, y_fit)

# Validation probabilities
probabilities = model.predict_proba(X_val)[:, 1]

print("\n===== VALIDATION RESULTS =====")

print(
    "PR-AUC:",
    round(average_precision_score(y_val, probabilities), 4)
)

best_threshold = 0.5
best_f1 = 0

for threshold in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]:

    predictions = (probabilities >= threshold).astype(int)

    precision = precision_score(
        y_val, predictions, zero_division=0
    )
    recall = recall_score(
        y_val, predictions, zero_division=0
    )
    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    print(f"\nThreshold: {threshold}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold

# Save validation-selected model and threshold
joblib.dump(model, "models/fraudguard_random_forest.pkl")

with open("models/best_threshold.txt", "w") as file:
    file.write(str(best_threshold))

print("\nBest Validation Threshold:", best_threshold)
print("Best Validation F1 Score:", round(best_f1, 4))
print("\nValidation Completed Successfully!")
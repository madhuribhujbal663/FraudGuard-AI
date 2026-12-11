
import pandas as pd

# Load dataset
df = pd.read_csv("data/raw/creditcard.csv")

print("\n===== FRAUDGUARD AI =====")

# Dataset size
print("\nTotal Transactions:", len(df))

# Genuine and Fraud count
genuine = (df["Class"] == 0).sum()
fraud = (df["Class"] == 1).sum()

print("Genuine Transactions:", genuine)
print("Fraud Transactions:", fraud)

# Fraud percentage
fraud_percentage = (fraud / len(df)) * 100
print("Fraud Percentage:", round(fraud_percentage, 4), "%")

# Dataset information
print("\nDataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

# Missing values
print("\nMissing Values:", df.isnull().sum().sum())

# Transaction amount analysis
print("\nTransaction Amount Statistics:")
print(df["Amount"].describe())

print("\n===== ANALYSIS COMPLETED =====")


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/raw/creditcard.csv")

sns.set_theme(style="whitegrid")

# 1. Fraud vs Genuine Transactions
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Class"
)

plt.title("Fraud vs Genuine Transactions")
plt.xlabel("Transaction Class (0 = Genuine, 1 = Fraud)")
plt.ylabel("Number of Transactions")
plt.savefig("data/processed/fraud_vs_genuine.png")
plt.show()


# 2. Transaction Amount Distribution
plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="Amount",
    bins=50
)

plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")
plt.savefig("data/processed/amount_distribution.png")
plt.show()


# 3. Fraud vs Genuine Amount
plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Class",
    y="Amount"
)

plt.title("Fraud vs Genuine Amount Comparison")
plt.xlabel("Class (0 = Genuine, 1 = Fraud)")
plt.ylabel("Transaction Amount")
plt.savefig("data/processed/fraud_amount_comparison.png")
plt.show()

print("EDA Completed Successfully!")

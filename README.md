# 🛡️ FraudGuard AI
### AI-Powered Financial Fraud Detection & Risk Analytics Platform

FraudGuard AI is a machine learning-based financial fraud detection application designed to identify potentially fraudulent transactions and analyze transaction risk using a Random Forest classification model.

This project demonstrates how machine learning can support fraud detection through predictive analytics and an interactive Streamlit dashboard.

## 🚀 Key Features

- **Fraud Detection:** Predicts whether a transaction is potentially fraudulent or genuine.
- **Risk Score Analysis:** Displays the predicted fraud probability.
- **Interactive Dashboard:** Visualizes transaction statistics and fraud patterns.
- **Fraud Alerts:** Highlights transactions flagged by the machine learning model.
- **Transaction History:** Displays predictions, actual labels, and review status.
- **Data Visualization:** Includes transaction distribution charts and a confusion matrix.
- **CSV Report:** Supports downloading transaction analysis reports.

## 🧠 Machine Learning Model

**Algorithm:** Random Forest Classifier

- Class imbalance handled using `class_weight="balanced"`.
- Decision threshold: `0.40`
- Train-test split: 80:20
- Stratified sampling used during splitting.
- StandardScaler applied to the Time and Amount features.

## 📊 Model Performance

Evaluation results on the test dataset:

| Metric | Result |
|---|---:|
| Precision | 87.23% |
| Recall | 83.67% |
| F1-Score | 85.4% |
| PR-AUC | 0.8431 |

**Confusion Matrix**

| | Predicted Genuine | Predicted Fraud |
|---|---:|---:|
| Actual Genuine | 56,852 | 12 |
| Actual Fraud | 16 | 82 |

The model identified 82 out of 98 actual fraudulent transactions in the test set.

## 🗂️ Dataset

This project uses the **Credit Card Fraud Detection Dataset** from Kaggle (ULB).

Dataset characteristics:
- 284,807 transactions
- 31 features
- `Class = 0`: Genuine transaction
- `Class = 1`: Fraudulent transaction

The dataset is anonymized and intended for research and educational purposes. It does not contain actual UPI or bank account details.

Dataset source: [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

## 🛠️ Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Random Forest
- XGBoost
- Streamlit
- Plotly
- Matplotlib
- Seaborn
- Joblib

## 📁 Project Structure

```text
FraudGuard-AI/
│
├── backend/
├── data/
│   ├── raw/
│   ├── processed/
│   └── sample/
│
├── frontend/
│   └── app.py
│
├── models/
├── notebooks/
├── powerbi/
├── reports/
├── src/
│   ├── data_processing/
│   ├── feature_engineering/
│   ├── models/
│   └── evaluation/
│
├── tests/
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/madhuribhujbal663/FraudGuard-AI.git
```

### 2. Navigate to the project directory

```bash
cd FraudGuard-AI
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Add the required local files

Download the Kaggle dataset and place it at:

```text
data/raw/creditcard.csv
```

The application also requires these previously generated files:

```text
data/processed/X_test.csv
data/processed/y_test.csv
models/fraudguard_random_forest.pkl
models/best_threshold.txt
```

Ensure these files are available in their respective folders before launching the dashboard.

### 7. Run the application

```bash
streamlit run frontend/app.py
```

The application will open in your browser at:

```text
http://localhost:8501
```

## 📸 Application Pages

1. Dashboard
2. Transaction Analysis
3. Fraud Alerts
4. Transaction History

## 🎯 Project Objective

The objective of FraudGuard AI is to demonstrate the application of machine learning techniques in identifying potentially fraudulent financial transactions, analyzing risk scores, and presenting insights through an interactive analytics dashboard.

## 🔮 Future Enhancements

- Real-time transaction monitoring
- Advanced fraud detection algorithms
- Explainable AI for model predictions
- Database integration
- Power BI analytics integration
- Secure API integration

## ⚠️ Disclaimer

FraudGuard AI is an academic demonstration prototype developed for educational and learning purposes. It is not a production banking system and should not be used to make real financial decisions.

## 👩‍💻 Author

**Madhuri Bhujbal**

GitHub: [@madhuribhujbal663](https://github.com/madhuribhujbal663)

---

⭐ If you find this project interesting, consider giving the repository a star!

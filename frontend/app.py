
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import random
from sklearn.metrics import confusion_matrix, recall_score

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="FraudGuard AI",
    page_icon="🛡️",
    layout="wide"
)

# ---------------- CUSTOM DARK THEME ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #081426, #101F38);
    color: #EAF2FF;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1 {
    color: #60A5FA !important;
    font-weight: 800 !important;
}

h2, h3, h4 {
    color: #93C5FD !important;
}

.stApp p, .stApp label {
    color: #DCE8F8;
}

[data-testid="stSidebar"] {
    background: #0B1930;
    border-right: 1px solid #29496F;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #172D4B, #10223B);
    border: 1px solid #29496F;
    padding: 18px;
    border-radius: 14px;
}

[data-testid="stMetricLabel"] {
    color: #AFC7E8 !important;
}

[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-weight: 800;
}

.stButton button, .stDownloadButton button {
    background: #2563EB !important;
    color: #FFFFFF !important;
    border: 1px solid #60A5FA !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
}

.stButton button:hover, .stDownloadButton button:hover {
    background: #1D4ED8 !important;
}

[data-testid="stExpander"] {
    background: #142943;
    border: 1px solid #29496F;
    border-radius: 10px;
}

hr {
    border-color: #29496F !important;
}
/* Fix Streamlit Top Header */
header[data-testid="stHeader"] {
    background-color: #0B172A !important;
}

header[data-testid="stHeader"] button {
    color: #FFFFFF !important;
}

header[data-testid="stHeader"] svg {
    fill: #FFFFFF !important;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    model = joblib.load("models/fraudguard_random_forest.pkl")

    with open("models/best_threshold.txt", "r") as file:
        threshold = float(file.read())

    return model, threshold


# ---------------- LOAD DATA ----------------

@st.cache_data
def load_data():
    X = pd.read_csv("data/processed/X_test.csv")
    y = pd.read_csv("data/processed/y_test.csv")

    return X, y


model, threshold = load_model()
X, y = load_data()

# ---------------- MODEL PREDICTIONS ----------------

actual = y.iloc[:, 0].to_numpy()

probabilities = model.predict_proba(X)[:, 1]

predictions = (probabilities >= threshold).astype(int)

total = len(X)

genuine_count = int((actual == 0).sum())
fraud_count = int((actual == 1).sum())

detected_fraud = int(
    ((actual == 1) & (predictions == 1)).sum()
)

fraud_recall = recall_score(
    actual,
    predictions,
    zero_division=0
)

# ---------------- DARK CHART THEME ----------------

def apply_dark_chart_theme(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#142943",
        plot_bgcolor="#142943",
        font=dict(
            color="#EAF2FF",
            size=14
        ),
        title_font=dict(
            color="#60A5FA",
            size=18
        ),
        margin=dict(
            l=30,
            r=30,
            t=50,
            b=30
        )
    )

    fig.update_xaxes(gridcolor="#29496F")
    fig.update_yaxes(gridcolor="#29496F")

    return fig


# ---------------- TRANSACTION HISTORY ----------------

history = pd.DataFrame({
    "Transaction ID": X.index,
    "Fraud Risk Score (%)": (probabilities * 100).round(2),
    "Prediction": [
        "Fraud" if p == 1 else "Genuine"
        for p in predictions
    ],
    "Actual Label": [
        "Fraud" if a == 1 else "Genuine"
        for a in actual
    ]
})

history["Review Status"] = history["Prediction"].apply(
    lambda value: "Needs Review"
    if value == "Fraud"
    else "Not Flagged"
)


# ---------------- SIDEBAR ----------------

st.sidebar.title("🛡️ FRAUDGUARD AI")

st.sidebar.caption("Financial Risk Analytics")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Transaction Analysis",
        "Fraud Alerts",
        "Transaction History"
    ]
)

st.sidebar.divider()

st.sidebar.metric("Model", "Random Forest")

st.sidebar.metric(
    "Threshold",
    f"{threshold:.2f}"
)

st.sidebar.caption(
    "Academic Demonstration Prototype"
)


# ==================================================
# PAGE 1 - DASHBOARD
# ==================================================

if page == "Dashboard":

    st.title("🛡️ FRAUDGUARD AI")

    st.subheader("Financial Fraud Detection Dashboard")

    st.caption(
        "Machine Learning | Fraud Detection | Risk Analytics"
    )

    st.divider()

    st.header("📊 Analytics Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Transactions",
        f"{total:,}"
    )

    c2.metric(
        "Genuine Transactions",
        f"{genuine_count:,}"
    )

    c3.metric(
        "Fraud Transactions",
        f"{fraud_count:,}"
    )

    c4.metric(
        "Fraud Recall",
        f"{fraud_recall * 100:.2f}%"
    )

    st.caption(
        f"Correctly detected fraud cases: "
        f"{detected_fraud} of {fraud_count}."
    )

    st.divider()

    # Actual Transaction Distribution

    left, right = st.columns(2)

    with left:

        st.subheader("Actual Transaction Distribution")

        chart_data = pd.DataFrame({
            "Type": ["Genuine", "Fraud"],
            "Count": [genuine_count, fraud_count]
        })

        fig1 = px.pie(
            chart_data,
            names="Type",
            values="Count",
            hole=0.5,
            color_discrete_sequence=["#2563EB", "#EF4444"]
        )

        fig1 = apply_dark_chart_theme(fig1)

        st.plotly_chart(
            fig1,
            use_container_width=True
        )

    # Model Prediction Distribution

    with right:

        st.subheader("Model Prediction Distribution")

        pred_data = pd.DataFrame({
            "Prediction": ["Genuine", "Fraud"],
            "Count": [
                int((predictions == 0).sum()),
                int((predictions == 1).sum())
            ]
        })

        fig2 = px.bar(
            pred_data,
            x="Prediction",
            y="Count",
            text="Count",
            color="Prediction",
            color_discrete_map={
                "Genuine": "#2563EB",
                "Fraud": "#EF4444"
            }
        )

        fig2.update_traces(
            textposition="outside"
        )

        fig2 = apply_dark_chart_theme(fig2)

        st.plotly_chart(
            fig2,
            use_container_width=True
        )


    # ---------------- TRANSACTION TREND LINE CHART ----------------

    st.subheader("📈 Fraud Detection Trend Analysis")

    trend_data = pd.DataFrame({
        "Time": X["Time"].to_numpy(),
        "Actual": actual,
        "Predicted": predictions
    })

    # Sort transactions using the original Time feature
    trend_data = trend_data.sort_values("Time").reset_index(drop=True)

    # Divide test transactions into 10 time segments
    trend_data["Time Segment"] = pd.qcut(
        trend_data["Time"],
        q=10,
        labels=False,
        duplicates="drop"
    )

    trend_summary = trend_data.groupby(
        "Time Segment",
        observed=False
    ).agg(
        Actual_Fraud=("Actual", "sum"),
        Detected_Fraud=("Predicted", "sum")
    ).reset_index()

    trend_long = trend_summary.melt(
        id_vars="Time Segment",
        value_vars=["Actual_Fraud", "Detected_Fraud"],
        var_name="Fraud Type",
        value_name="Transaction Count"
    )

    trend_long["Fraud Type"] = trend_long["Fraud Type"].map({
        "Actual_Fraud": "Actual Fraud",
        "Detected_Fraud": "Model Detected Fraud"
    })

    fig_line = px.line(
        trend_long,
        x="Time Segment",
        y="Transaction Count",
        color="Fraud Type",
        markers=True,
        color_discrete_map={
            "Actual Fraud": "#EF4444",
            "Model Detected Fraud": "#3B82F6"
        },
        title="Actual vs Model Detected Fraud Across Time Segments"
    )

    fig_line = apply_dark_chart_theme(fig_line)

    st.plotly_chart(
        fig_line,
        use_container_width=True
    )

    # ---------------- FRAUD RISK HEATMAP ----------------

    st.subheader("🔥 Fraud Risk Analysis Heatmap")

    heatmap_data = pd.DataFrame({
        "Actual Class": [
            "Genuine" if value == 0 else "Fraud"
            for value in actual
        ],
        "Risk Score": probabilities
    })

    heatmap_data["Risk Band"] = pd.cut(
        heatmap_data["Risk Score"],
        bins=[0, 0.2, 0.4, 0.6, 0.8, 1.000001],
        labels=[
            "0–20%",
            "20–40%",
            "40–60%",
            "60–80%",
            "80–100%"
        ],
        include_lowest=True
    )

    heatmap_counts = pd.crosstab(
        heatmap_data["Actual Class"],
        heatmap_data["Risk Band"]
    ).reindex(
        index=["Genuine", "Fraud"],
        columns=[
            "0–20%",
            "20–40%",
            "40–60%",
            "60–80%",
            "80–100%"
        ],
        fill_value=0
    )

    fig_heatmap = px.imshow(
        heatmap_counts,
        labels={
            "x": "Predicted Fraud Risk Score",
            "y": "Actual Transaction Class",
            "color": "Transaction Count"
        },
        x=heatmap_counts.columns,
        y=heatmap_counts.index,
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="auto",
        title="Actual Transaction Class vs Predicted Risk Score"
    )

    fig_heatmap = apply_dark_chart_theme(fig_heatmap)

    st.plotly_chart(
        fig_heatmap,
        use_container_width=True
    )


    # Risk Score Distribution

    st.subheader("Fraud Risk Score Distribution")

    risk_data = pd.DataFrame({
        "Risk Score (%)": probabilities * 100
    })

    fig3 = px.histogram(
        risk_data,
        x="Risk Score (%)",
        nbins=30,
        color_discrete_sequence=["#3B82F6"]
    )

    fig3 = apply_dark_chart_theme(fig3)

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

    # Confusion Matrix

    st.subheader("Model Confusion Matrix")

    cm = confusion_matrix(
        actual,
        predictions,
        labels=[0, 1]
    )

    fig4 = px.imshow(
        cm,
        x=["Predicted Genuine", "Predicted Fraud"],
        y=["Actual Genuine", "Actual Fraud"],
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="auto"
    )

    fig4 = apply_dark_chart_theme(fig4)

    st.plotly_chart(
        fig4,
        use_container_width=True
    )


# ==================================================
# PAGE 2 - TRANSACTION ANALYSIS
# ==================================================

elif page == "Transaction Analysis":

    st.title("🔍 Transaction Risk Analysis")

    st.write(
        "Select a demo transaction to analyze its fraud risk."
    )

    demo_type = st.selectbox(
        "Choose Demo Transaction",
        [
            "Genuine Transaction",
            "Fraud Transaction",
            "Random Transaction"
        ]
    )

    if st.button(
        "Analyze Transaction",
        type="primary"
    ):

        if demo_type == "Genuine Transaction":

            candidates = y.index[
                y.iloc[:, 0] == 0
            ].tolist()

        elif demo_type == "Fraud Transaction":

            candidates = y.index[
                y.iloc[:, 0] == 1
            ].tolist()

        else:

            candidates = X.index.tolist()

        if candidates:

            row_index = random.choice(candidates)

            probability = probabilities[row_index]

            prediction = int(predictions[row_index])

            actual_class = int(actual[row_index])

            st.divider()

            st.subheader("Analysis Result")

            col1, col2 = st.columns(2)

            col1.metric(
                "Fraud Risk Score",
                f"{probability * 100:.2f}%"
            )

            if prediction == 1:

                col2.error(
                    "⚠️ Potential Fraud Detected"
                )

            else:

                col2.success(
                    "✅ Genuine Classification"
                )

            st.progress(float(probability))

            st.caption(
                "Risk score is the model's predicted probability, "
                "not a verified fraud probability."
            )

            st.write(
                "Transaction ID:",
                row_index
            )

            with st.expander("View Transaction Features"):

                st.dataframe(
                    X.iloc[[row_index]],
                    use_container_width=True
                )

            with st.expander("View Actual Dataset Label"):

                st.write(
                    "Actual Dataset Label:",
                    "Fraud" if actual_class == 1 else "Genuine"
                )

        else:

            st.warning("No transaction available.")


# ==================================================
# PAGE 3 - FRAUD ALERTS
# ==================================================

elif page == "Fraud Alerts":

    st.title("🚨 Fraud Alerts")

    st.write(
        "Transactions flagged by the machine learning model."
    )

    alerts = history[
        history["Prediction"] == "Fraud"
    ]

    st.metric(
        "Flagged Transactions",
        f"{len(alerts):,}"
    )

    if len(alerts) > 0:

        st.warning(
            "These transactions have been flagged for review."
        )

        st.dataframe(
            alerts.sort_values(
                "Fraud Risk Score (%)",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.success("No transactions flagged.")


# ==================================================
# PAGE 4 - TRANSACTION HISTORY
# ==================================================

elif page == "Transaction History":

    st.title("📋 Transaction History")

    st.write(
        "Explore model predictions for the test dataset."
    )

    filter_type = st.selectbox(
        "Filter Transactions",
        [
            "All",
            "Genuine",
            "Fraud"
        ]
    )

    if filter_type == "Fraud":

        displayed = history[
            history["Prediction"] == "Fraud"
        ]

    elif filter_type == "Genuine":

        displayed = history[
            history["Prediction"] == "Genuine"
        ]

    else:

        displayed = history

    st.metric(
        "Displayed Transactions",
        f"{len(displayed):,}"
    )

    st.dataframe(
        displayed,
        use_container_width=True,
        hide_index=True
    )

    csv = history.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Prediction Report (CSV)",
        data=csv,
        file_name="fraudguard_prediction_report.csv",
        mime="text/csv"
    )


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "FraudGuard AI | Academic Demonstration Prototype | "
    "Not for real banking decisions"
)

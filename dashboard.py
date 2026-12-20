import streamlit as st
import pandas as pd

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


@st.cache_data
def load_dataset():
    return pd.read_csv(
        BASE_DIR / "data" / "cleaned_churn.csv"
    )


@st.cache_data
def load_report(filename, index_col=None):
    return pd.read_csv(
        BASE_DIR / "reports" / filename,
        index_col=index_col
    )

def show_overview():

    st.header("Customer Analytics Overview")

    df = load_dataset()

    total_customers = len(df)
    churned_customers = (df["Churn"] == "Yes").sum()
    retained_customers = (df["Churn"] == "No").sum()

    churn_rate = churned_customers / total_customers * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Retained Customers", f"{retained_customers:,}")
    col3.metric("Churned Customers", f"{churned_customers:,}")
    col4.metric("Churn Rate", f"{churn_rate:.2f}%")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Customer Churn Distribution")

        churn_counts = df["Churn"].value_counts()

        st.bar_chart(churn_counts)

    with col2:

        st.subheader("Churn Rate by Contract Type")

        contract_churn = pd.crosstab(
            df["Contract"],
            df["Churn"],
            normalize="index"
        )["Yes"] * 100

        st.bar_chart(contract_churn)

    st.divider()

    col3, col4 = st.columns(2)

    with col3:

        st.subheader("Churn Rate by Payment Method")

        payment_churn = pd.crosstab(
            df["PaymentMethod"],
            df["Churn"],
            normalize="index"
        )["Yes"] * 100

        st.bar_chart(payment_churn)

    with col4:

        st.subheader("Churn Rate by Internet Service")

        internet_churn = pd.crosstab(
            df["InternetService"],
            df["Churn"],
            normalize="index"
        )["Yes"] * 100

        st.bar_chart(internet_churn)

    st.divider()

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(100),
        hide_index=True
    )

    st.caption(
        "Showing the first 100 customer records "
        "from the cleaned IBM Telco dataset."
    )

def show_model_performance():

    st.header("Model Performance")

    comparison = load_report("model_comparison.csv")

    evaluation = load_report(
        "evaluation_metrics.csv",
        index_col=0
    )

    importance = load_report("feature_importance.csv")

    optimized = evaluation.loc["Optimized Threshold"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("ROC-AUC", f"{optimized['ROC-AUC']:.4f}")

    col2.metric(
        "Recall",
        f"{optimized['Recall'] * 100:.2f}%"
    )

    col3.metric(
        "Precision",
        f"{optimized['Precision'] * 100:.2f}%"
    )

    col4.metric(
        "F2 Score",
        f"{optimized['F2 Score']:.4f}"
    )

    st.divider()

    st.subheader("Cross-Validation Model Comparison")

    st.dataframe(
        comparison.round(4),
        hide_index=True
    )

    st.bar_chart(
        comparison.set_index("Model")[
            ["Precision", "Recall", "F1 Score", "ROC-AUC"]
        ]
    )

    st.divider()

    st.subheader("Threshold Optimization")

    st.dataframe(evaluation.round(4))

    st.bar_chart(
        evaluation[
            ["Accuracy", "Precision", "Recall", "F2 Score"]
        ].T
    )

    st.info(
        "The optimized threshold prioritizes identifying "
        "churning customers, increasing recall at the "
        "cost of additional false positives."
    )

    st.divider()

    st.subheader("Global Feature Importance")

    top_features = importance.head(10)

    st.bar_chart(
        top_features.set_index("Feature")["Importance"]
    )

    st.dataframe(
        top_features.round(4),
        hide_index=True
    )

    st.caption(
        "Permutation importance measures the decrease "
        "in ROC-AUC after shuffling individual features."
    )

    st.divider()

    st.subheader("Demographic Performance Analysis")

    fairness = load_report("fairness_analysis.csv")

    st.dataframe(
        fairness.round(4),
        hide_index=True
    )

    st.caption(
        "This is a preliminary subgroup performance analysis "
        "and does not establish that the model is unbiased."
    )

def show_business_insights():

    st.header("Business Insights & Retention Strategies")

    insights = [
        (
            "Customer Tenure",
            "Shorter-tenure customers tend to churn more.",
            "Introduce onboarding programs and early "
            "customer satisfaction follow-ups."
        ),
        (
            "Contract Type",
            "Month-to-month contracts have higher churn rates.",
            "Test incentives for suitable long-term contracts."
        ),
        (
            "Monthly Charges",
            "Churned customers have higher average monthly charges.",
            "Review pricing satisfaction and offer suitable plans."
        ),
        (
            "Payment Method",
            "Electronic check users have higher churn rates.",
            "Investigate payment difficulties and offer alternatives."
        ),
        (
            "Internet Service",
            "Fiber optic customers show higher churn rates.",
            "Investigate connectivity, pricing and customer complaints."
        ),
        (
            "Technical Support",
            "Customers without technical support show higher churn rates.",
            "Offer proactive assistance and relevant support trials."
        )
    ]

    for title, observation, recommendation in insights:

        with st.expander(title, expanded=True):

            st.markdown(f"**Observation:** {observation}")

            st.markdown(
                f"**Recommended action:** {recommendation}"
            )

    st.divider()

    st.subheader("Model Limitations")

    st.markdown("""
    - The dataset represents a fictional telecom company.
    - Model probabilities are estimates, not guarantees.
    - Correlation does not establish causation.
    - The optimized threshold generates additional false positives.
    - Correlated features can affect feature importance.
    - Initial exploratory analysis included the full dataset.
    - Real-world deployment requires validation on new customer data.
    - Human review is necessary before retention decisions.
    """)

    st.warning(
        "This application is intended for decision support, "
        "not fully automated customer treatment."
    )


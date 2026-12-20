import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt

from pathlib import Path
from dashboard import (
    show_overview,
    show_model_performance,
    show_business_insights
)
st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_model():
    model = joblib.load(
        BASE_DIR / "models" / "churn_model.joblib"
    )

    with open(
        BASE_DIR / "models" / "model_metadata.json", "r"
    ) as file:
        metadata = json.load(file)

    return model, metadata

def explain_prediction(model, customer_df):

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["model"]

    feature_names = preprocessor.get_feature_names_out()

    transformed_data = preprocessor.transform(customer_df)

    if hasattr(transformed_data, "toarray"):
        transformed_data = transformed_data.toarray()

    coefficients = classifier.coef_[0]

    contributions = (
        np.asarray(transformed_data).ravel()
        * coefficients
    )

    explanation = pd.DataFrame({
        "Feature": feature_names,
        "Contribution": contributions
    })

    explanation["Feature"] = (
        explanation["Feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
    )

    explanation["Absolute Contribution"] = (
        explanation["Contribution"].abs()
    )

    return explanation.sort_values(
        by="Absolute Contribution",
        ascending=False
    )

def show_explanation(explanation):

    top_features = explanation.head(10).sort_values(
        "Contribution"
    )

    colors = [
        "indianred" if value > 0 else "seagreen"
        for value in top_features["Contribution"]
    ]

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.barh(
        top_features["Feature"],
        top_features["Contribution"],
        color=colors
    )

    ax.axvline(0, color="gray", linewidth=1)

    ax.set_xlabel("Contribution to Churn Log-Odds")
    ax.set_title("Factors Influencing Customer Prediction")

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

def get_recommendations(customer):

    recommendations = []

    if customer["tenure"] <= 12:
        recommendations.append(
            "Provide proactive onboarding support and "
            "early customer satisfaction follow-ups."
        )

    if customer["Contract"] == "Month-to-month":
        recommendations.append(
            "Discuss suitable long-term subscription plans."
        )

    if customer["InternetService"] == "Fiber optic":
        recommendations.append(
            "Review internet reliability, pricing and "
            "customer service feedback."
        )

    if customer["TechSupport"] == "No":
        recommendations.append(
            "Offer technical assistance or a support trial."
        )

    if customer["OnlineSecurity"] == "No":
        recommendations.append(
            "Discuss relevant online security services."
        )

    if customer["PaymentMethod"] == "Electronic check":
        recommendations.append(
            "Offer convenient alternative payment methods."
        )

    if not recommendations:
        recommendations.append(
            "Continue monitoring customer satisfaction "
            "and offer relevant loyalty benefits."
        )

    return recommendations

try:
    model, metadata = load_model()

except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()
threshold = float(metadata["threshold"])

st.title("Customer Churn Intelligence")

st.markdown(
    "Predict customer churn, understand influencing factors, "
    "and support retention decisions."
)

st.divider()
def show_prediction():
    st.header("Customer Churn Prediction")

col1, col2, col3 = st.columns(3)

with col1:

    st.subheader("Customer Profile")

    gender = st.selectbox(
        "Gender", ["Female", "Male"]
    )

    senior_citizen = st.selectbox(
        "Senior Citizen", ["No", "Yes"]
    )

    partner = st.selectbox(
        "Partner", ["No", "Yes"]
    )

    dependents = st.selectbox(
        "Dependents", ["No", "Yes"]
    )

    tenure = st.number_input(
        "Tenure (months)",
        min_value=0,
        max_value=72,
        value=12,
        step=1
    )

with col2:

    st.subheader("Account & Billing")

    contract = st.selectbox(
        "Contract Type",
        ["Month-to-month", "One year", "Two year"]
    )

    paperless_billing = st.selectbox(
        "Paperless Billing", ["No", "Yes"]
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    monthly_charges = st.number_input(
        "Monthly Charges ($)",
        min_value=0.0,
        max_value=200.0,
        value=70.0,
        step=0.5
    )

    total_charges = st.number_input(
        "Total Charges ($)",
        min_value=0.0,
        max_value=10000.0,
        value=840.0
    )

with col3:

    st.subheader("Subscribed Services")

    phone_service = st.selectbox(
        "Phone Service", ["No", "Yes"]
    )

    if phone_service == "Yes":
        multiple_lines = st.selectbox(
            "Multiple Lines", ["No", "Yes"]
        )
    else:
        multiple_lines = "No phone service"

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    if internet_service == "No":

        online_security = "No internet service"
        online_backup = "No internet service"
        device_protection = "No internet service"
        tech_support = "No internet service"
        streaming_tv = "No internet service"
        streaming_movies = "No internet service"

        st.info("Internet-related services are unavailable.")

    else:

        online_security = st.selectbox(
            "Online Security", ["No", "Yes"]
        )

        online_backup = st.selectbox(
            "Online Backup", ["No", "Yes"]
        )

        device_protection = st.selectbox(
            "Device Protection", ["No", "Yes"]
        )

        tech_support = st.selectbox(
            "Technical Support", ["No", "Yes"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV", ["No", "Yes"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies", ["No", "Yes"]
        )

customer_data = {
    "gender": gender,
    "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges
}

customer_data["TotalServices"] = sum(
    customer_data[column] == "Yes"
    for column in metadata["service_columns"]
)

customer_df = pd.DataFrame(
    [customer_data],
    columns=metadata["features"]
)

st.divider()

if st.button("Predict Churn", type="primary"):

    if tenure == 0 and total_charges != 0:

        st.error(
            "Customers with zero tenure should have "
            "zero accumulated charges for this dataset."
        )

    else:

        try:

            probability = model.predict_proba(
                customer_df
            )[0, 1]

            prediction = int(probability >= threshold)

            st.subheader("Prediction Results")

            result_col1, result_col2, result_col3 = st.columns(3)

            result_col1.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )

            result_col2.metric(
                "Classification",
                "Churn" if prediction == 1 else "No Churn"
            )

            result_col3.metric(
                "Decision Threshold",
                f"{threshold * 100:.2f}%"
            )

            st.progress(float(probability))

            if prediction == 1:

                st.warning(
                    "Customer flagged for retention review."
                )

            else:

                st.success(
                    "Customer is below the churn screening threshold."
                )

            st.caption(
                "This is a model-estimated probability, not a "
                "guarantee. Predictions should support human "
                "decision-making."
            )

            st.divider()

            st.subheader("Prediction Explanation")

            explanation = explain_prediction(
                model, customer_df
            )

            show_explanation(explanation)

            st.caption(
                "Feature contributions explain the model's "
                "log-odds calculation, not causal effects."
            )

            st.divider()

            st.subheader("Retention Recommendations")

            if prediction == 1:

                recommendations = get_recommendations(
                    customer_data
                )

                for recommendation in recommendations:
                    st.markdown(f"- {recommendation}")

            else:

                st.info(
                    "Continue regular customer engagement "
                    "and monitor customer satisfaction."
                )

            st.caption(
                "Recommendations are rule-based suggestions "
                "and require human review."
            )
        except Exception as error:
            st.error(f"Prediction failed: {error}")

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Overview",
        "Churn Prediction",
        "Model Performance",
        "Business Insights"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("**Model:** Logistic Regression")

st.sidebar.markdown(
    f"**Decision Threshold:** {threshold * 100:.2f}%"
)

if page == "Overview":

    show_overview()

elif page == "Churn Prediction":

    show_prediction()

elif page == "Model Performance":

    show_model_performance()

elif page == "Business Insights":

    show_business_insights()



from pathlib import Path
import json

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_PATH = ROOT_DIR / "models" / "churniq_xgboost_pipeline.joblib"
CONFIG_PATH = ROOT_DIR / "models" / "model_config.json"
SHAP_DIR = ROOT_DIR / "reports" / "shap"

BATCH_RESULTS_PATH = ROOT_DIR / "reports" / "batch_predictions.csv"
BATCH_THRESHOLD_PATH = ROOT_DIR / "reports" / "batch_threshold.txt"

REQUIRED_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges"
]

NUMERICAL_COLUMNS = [
    "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"
]


# ==========================================================
# 2. PAGE CONFIGURATION AND APP HEADER
# ==========================================================

st.set_page_config(
    page_title="ChurnIQ | Customer Retention Analytics",
    page_icon="📊",
    layout="wide"
)

st.title("📊 ChurnIQ")
st.subheader("Customer Churn Prediction & Retention Analytics")
st.caption(
    "An ML-powered dashboard to understand customer churn "
    "and support data-driven retention decisions."
)


# ==========================================================
# 3. LOAD DATA, MODEL AND CONFIGURATION
# ==========================================================

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"], errors="coerce"
    )

    # In this dataset, blank TotalCharges values correspond to zero-tenure customers.
    zero_tenure_missing = (
        data["TotalCharges"].isna() & (data["tenure"] == 0)
    )
    data.loc[zero_tenure_missing, "TotalCharges"] = 0

    if data["TotalCharges"].isna().any():
        raise ValueError(
            "The source dataset contains TotalCharges values that could not be "
            "converted to numbers."
        )

    return data


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


try:
    df = load_data()
    model = load_model()
    config = load_config()
except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.info(
        "Check that the dataset, trained model and model_config.json "
        "are present in the expected project folders."
    )
    st.stop()

THRESHOLD = float(config.get("threshold", 0.55))


# ==========================================================
# 4. SHARED HELPER FUNCTIONS
# ==========================================================

def make_prediction_frame(values):
    """Create a one-row DataFrame in the exact training feature order."""
    return pd.DataFrame([values], columns=REQUIRED_FEATURES)


def risk_label(probability, threshold):
    return "High Risk" if probability >= threshold else "Lower Risk"


def load_saved_batch_results():
    """Load the most recently saved local batch report and its threshold."""
    if not BATCH_RESULTS_PATH.exists():
        return None, THRESHOLD

    saved_results = pd.read_csv(BATCH_RESULTS_PATH)

    saved_threshold = THRESHOLD
    if BATCH_THRESHOLD_PATH.exists():
        try:
            saved_threshold = float(
                BATCH_THRESHOLD_PATH.read_text(encoding="utf-8").strip()
            )
        except (ValueError, OSError):
            saved_threshold = THRESHOLD

    return saved_results, saved_threshold


# ==========================================================
# 5. SIDEBAR NAVIGATION
# ==========================================================

st.sidebar.title("ChurnIQ Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Business Overview",
        "Churn Analytics",
        "Customer Prediction",
        "Batch Prediction",
        "Retention Priority",
        "Explainable AI"
    ]
)

st.sidebar.divider()
st.sidebar.info(
    f"Model: {config.get('model', 'XGBoost')}\n\n"
    f"Prediction threshold: {THRESHOLD:.2f}"
)


# ==========================================================
# 6. BUSINESS OVERVIEW
# ==========================================================

if page == "Business Overview":

    st.header("Business Overview")

    total_customers = len(df)
    churned_customers = int((df["Churn"] == "Yes").sum())
    active_customers = int((df["Churn"] == "No").sum())
    churn_rate = (
        churned_customers / total_customers * 100
        if total_customers else 0
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Churned Customers", f"{churned_customers:,}")
    col3.metric("Active Customers", f"{active_customers:,}")
    col4.metric("Churn Rate", f"{churn_rate:.2f}%")

    st.divider()
    st.subheader("Customer Churn Distribution")

    churn_counts = (
        df["Churn"]
        .value_counts()
        .rename_axis("Customer Status")
        .reset_index(name="Customers")
    )

    churn_fig = px.pie(
        churn_counts,
        names="Customer Status",
        values="Customers",
        hole=0.45,
        title="Churned vs Retained Customers"
    )
    st.plotly_chart(churn_fig, use_container_width=True)

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.caption(
        "Dataset: IBM Telco Customer Churn | "
        f"{total_customers:,} customer records"
    )


# ==========================================================
# 7. CHURN ANALYTICS
# ==========================================================

elif page == "Churn Analytics":

    st.header("Churn Analytics")
    st.write(
        "Explore how churn varies across customer contracts, tenure, "
        "payment methods and monthly charges."
    )

    contract_data = (
        df.groupby("Contract", observed=False)["Churn"]
        .apply(lambda values: (values == "Yes").mean() * 100)
        .reset_index(name="Churn Rate")
        .sort_values("Churn Rate", ascending=False)
    )

    contract_fig = px.bar(
        contract_data,
        x="Contract",
        y="Churn Rate",
        color="Churn Rate",
        title="Churn Rate by Contract Type",
        labels={"Churn Rate": "Churn Rate (%)"}
    )
    st.plotly_chart(contract_fig, use_container_width=True)

    analysis_df = df.copy()
    analysis_df["Tenure Group"] = pd.cut(
        analysis_df["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=[
            "0–12 months", "13–24 months",
            "25–48 months", "49–72 months"
        ]
    )

    tenure_data = (
        analysis_df.groupby("Tenure Group", observed=False)["Churn"]
        .apply(lambda values: (values == "Yes").mean() * 100)
        .reset_index(name="Churn Rate")
    )

    tenure_fig = px.bar(
        tenure_data,
        x="Tenure Group",
        y="Churn Rate",
        title="Churn Rate by Customer Tenure",
        labels={"Churn Rate": "Churn Rate (%)"}
    )
    st.plotly_chart(tenure_fig, use_container_width=True)

    payment_data = (
        df.groupby("PaymentMethod")["Churn"]
        .apply(lambda values: (values == "Yes").mean() * 100)
        .reset_index(name="Churn Rate")
        .sort_values("Churn Rate", ascending=False)
    )

    payment_fig = px.bar(
        payment_data,
        x="PaymentMethod",
        y="Churn Rate",
        title="Churn Rate by Payment Method",
        labels={"Churn Rate": "Churn Rate (%)"}
    )
    st.plotly_chart(payment_fig, use_container_width=True)

    charges_fig = px.histogram(
        df,
        x="MonthlyCharges",
        color="Churn",
        barmode="overlay",
        opacity=0.65,
        nbins=30,
        title="Monthly Charges Distribution by Churn Status"
    )
    st.plotly_chart(charges_fig, use_container_width=True)

    st.info(
        "These charts show associations in the dataset. "
        "They do not establish that a particular factor causes churn."
    )


# ==========================================================
# 8. INDIVIDUAL CUSTOMER PREDICTION
# ==========================================================

elif page == "Customer Prediction":

    st.header("Individual Customer Churn Prediction")
    st.write(
        "Enter a customer's service and account details to estimate "
        "their churn probability."
    )

    with st.form("individual_prediction_form"):

        st.subheader("Customer Profile")
        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior_citizen = st.selectbox(
                "Senior Citizen", [0, 1],
                format_func=lambda value: "Yes" if value == 1 else "No"
            )
            partner = st.selectbox("Has Partner", ["Yes", "No"])
            dependents = st.selectbox("Has Dependents", ["Yes", "No"])
            tenure = st.number_input(
                "Tenure (months)", min_value=0, max_value=72, value=12, step=1
            )
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )
            paperless_billing = st.selectbox(
                "Paperless Billing", ["Yes", "No"]
            )

        with col2:
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox(
                "Multiple Lines", ["No", "Yes", "No phone service"]
            )
            internet_service = st.selectbox(
                "Internet Service", ["DSL", "Fiber optic", "No"]
            )
            online_security = st.selectbox(
                "Online Security", ["Yes", "No", "No internet service"]
            )
            online_backup = st.selectbox(
                "Online Backup", ["Yes", "No", "No internet service"]
            )
            device_protection = st.selectbox(
                "Device Protection", ["Yes", "No", "No internet service"]
            )
            tech_support = st.selectbox(
                "Tech Support", ["Yes", "No", "No internet service"]
            )

        with col3:
            streaming_tv = st.selectbox(
                "Streaming TV", ["Yes", "No", "No internet service"]
            )
            streaming_movies = st.selectbox(
                "Streaming Movies", ["Yes", "No", "No internet service"]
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
                "Monthly Charges", min_value=0.0, value=70.0, step=1.0
            )
            total_charges = st.number_input(
                "Total Charges", min_value=0.0, value=840.0, step=10.0
            )

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            type="primary",
            use_container_width=True
        )

    if submitted:
        customer_values = {
            "gender": gender,
            "SeniorCitizen": senior_citizen,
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

        customer_frame = make_prediction_frame(customer_values)
        probability = float(model.predict_proba(customer_frame)[0, 1])
        predicted_risk = risk_label(probability, THRESHOLD)

        st.divider()
        st.subheader("Prediction Result")

        result_col1, result_col2 = st.columns(2)
        result_col1.metric(
            "Predicted Churn Probability", f"{probability * 100:.2f}%"
        )
        result_col2.metric("Risk Classification", predicted_risk)

        if predicted_risk == "High Risk":
            st.warning(
                "This customer is above the configured churn-risk threshold. "
                "Consider reviewing their service experience and account needs."
            )
        else:
            st.success(
                "This customer is below the configured churn-risk threshold."
            )

        st.caption(
            f"Classification threshold: {THRESHOLD * 100:.0f}%. "
            "A model score is an estimate, not a guarantee of future behaviour."
        )

        suggestions = []
        if contract == "Month-to-month":
            suggestions.append(
                "Review whether a suitable longer-term contract offers value."
            )
        if tenure <= 12:
            suggestions.append(
                "Consider an onboarding check-in and proactive support."
            )
        if payment_method == "Electronic check":
            suggestions.append(
                "Explain available automatic payment options, if appropriate."
            )
        if tech_support == "No" and internet_service != "No":
            suggestions.append(
                "Check whether the customer needs technical support."
            )

        if suggestions:
            st.subheader("Potential Follow-up Areas")
            for suggestion in suggestions:
                st.write(f"• {suggestion}")


# ==========================================================
# 9. BATCH CUSTOMER CHURN PREDICTION
# ==========================================================

elif page == "Batch Prediction":

    st.header("Batch Customer Churn Prediction")
    st.write(
        "Upload a CSV file containing multiple customer records. "
        "ChurnIQ calculates churn probabilities and identifies "
        "customers who may need retention attention."
    )

    st.subheader("Upload Customer Dataset")
    uploaded_file = st.file_uploader(
        "Choose a customer CSV file",
        type=["csv"],
        key="batch_csv_uploader"
    )

    st.caption(
        "Your CSV must contain all 19 model input columns. "
        "customerID is optional. An existing Churn column, if present, "
        "is ignored during prediction."
    )

    with st.expander("View required CSV columns"):
        st.code(", ".join(REQUIRED_FEATURES))

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
        except Exception as error:
            st.error(f"Could not read the uploaded CSV: {error}")
            st.stop()

        st.subheader("Uploaded Dataset Preview")
        st.write(f"Number of uploaded records: **{len(batch_df):,}**")
        st.dataframe(batch_df.head(10), use_container_width=True)

        missing_columns = [
            column for column in REQUIRED_FEATURES
            if column not in batch_df.columns
        ]

        if missing_columns:
            st.error(
                "Your CSV is missing required columns: "
                + ", ".join(missing_columns)
            )
            st.stop()

        if batch_df.empty:
            st.warning("The uploaded CSV contains no customer records.")
            st.stop()

        if "customerID" in batch_df.columns:
            customer_ids = batch_df["customerID"].astype(str).reset_index(drop=True)
        else:
            customer_ids = pd.Series(
                [f"Customer_{index + 1}" for index in range(len(batch_df))]
            )

        X_batch = batch_df[REQUIRED_FEATURES].copy()

        for column in NUMERICAL_COLUMNS:
            X_batch[column] = pd.to_numeric(
                X_batch[column], errors="coerce"
            )

        # Match the preprocessing assumption used for zero-tenure records.
        zero_tenure_missing = (
            X_batch["TotalCharges"].isna() & (X_batch["tenure"] == 0)
        )
        X_batch.loc[zero_tenure_missing, "TotalCharges"] = 0

        invalid_numeric = X_batch[NUMERICAL_COLUMNS].isna().any()
        if invalid_numeric.any():
            st.error(
                "Invalid or missing numeric values were found in: "
                + ", ".join(invalid_numeric[invalid_numeric].index.tolist())
            )
            st.stop()

        if (X_batch[["tenure", "MonthlyCharges", "TotalCharges"]] < 0).any().any():
            st.error(
                "Tenure, Monthly Charges and Total Charges cannot be negative."
            )
            st.stop()

        st.divider()

        if st.button(
            "Run Batch Prediction",
            type="primary",
            use_container_width=True
        ):
            try:
                with st.spinner("Analysing customer records..."):
                    probabilities = model.predict_proba(X_batch)[:, 1]
                    predictions = (probabilities >= THRESHOLD).astype(int)

                    results = pd.DataFrame({
                        "Customer ID": customer_ids,
                        "Contract": X_batch["Contract"].reset_index(drop=True),
                        "Tenure": X_batch["tenure"].reset_index(drop=True),
                        "Payment Method": X_batch["PaymentMethod"].reset_index(drop=True),
                        "Monthly Charges": X_batch["MonthlyCharges"].reset_index(drop=True),
                        "Churn Probability (%)": (probabilities * 100).round(2),
                        "Prediction": [
                            "High Risk" if value == 1 else "Lower Risk"
                            for value in predictions
                        ]
                    })

                    results = results.sort_values(
                        "Churn Probability (%)",
                        ascending=False
                    ).reset_index(drop=True)

                    # Persist the latest batch report locally.
                    BATCH_RESULTS_PATH.parent.mkdir(
                        parents=True, exist_ok=True
                    )
                    results.to_csv(BATCH_RESULTS_PATH, index=False)
                    BATCH_THRESHOLD_PATH.write_text(
                        str(THRESHOLD), encoding="utf-8"
                    )

                    # Keep a session copy for fast page navigation.
                    st.session_state["batch_results"] = results.copy()
                    st.session_state["batch_threshold"] = THRESHOLD

                high_risk_count = int((predictions == 1).sum())
                lower_risk_count = len(predictions) - high_risk_count
                average_probability = float(probabilities.mean() * 100)

                st.success(
                    "Batch prediction completed. The report was saved locally."
                )

                st.subheader("Batch Prediction Summary")
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Total Customers", f"{len(results):,}")
                col2.metric("High-Risk Customers", f"{high_risk_count:,}")
                col3.metric("Lower-Risk Customers", f"{lower_risk_count:,}")
                col4.metric("Average Churn Score", f"{average_probability:.2f}%")

                st.caption(
                    f"High-risk classification threshold: {THRESHOLD * 100:.0f}%"
                )

                st.subheader("Customer Churn Prediction Results")
                st.dataframe(
                    results,
                    use_container_width=True,
                    hide_index=True
                )

                risk_summary = pd.DataFrame({
                    "Risk Category": ["High Risk", "Lower Risk"],
                    "Customers": [high_risk_count, lower_risk_count]
                })
                risk_fig = px.pie(
                    risk_summary,
                    names="Risk Category",
                    values="Customers",
                    hole=0.45,
                    title="Customer Risk Distribution"
                )
                st.plotly_chart(risk_fig, use_container_width=True)

                csv_data = results.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download Churn Prediction CSV",
                    data=csv_data,
                    file_name="churniq_batch_predictions.csv",
                    mime="text/csv",
                    use_container_width=True
                )

                st.info(
                    "High Risk means the predicted probability is at or above "
                    "the configured threshold. It does not guarantee that a "
                    "customer will churn."
                )
                st.caption(
                    "Local report: reports/batch_predictions.csv"
                )

            except Exception as error:
                st.error(f"Batch prediction failed: {error}")


# ==========================================================
# 10. RETENTION PRIORITY AND BUSINESS INSIGHTS
# ==========================================================

elif page == "Retention Priority":

    st.header("Retention Priority & Business Insights")
    st.write(
        "Prioritise customers using their predicted churn scores and "
        "explore customer segments that may need attention."
    )

    # Prefer the latest in-session results; otherwise reload the local report.
    if "batch_results" in st.session_state:
        results = st.session_state["batch_results"].copy()
        saved_threshold = float(
            st.session_state.get("batch_threshold", THRESHOLD)
        )
    else:
        try:
            results, saved_threshold = load_saved_batch_results()
        except Exception as error:
            st.error(f"Unable to load saved batch results: {error}")
            st.stop()

        if results is not None:
            st.session_state["batch_results"] = results.copy()
            st.session_state["batch_threshold"] = saved_threshold

    if results is None:
        st.warning(
            "No saved batch predictions found. Go to Batch Prediction, "
            "upload a CSV and run predictions first."
        )
        st.stop()

    required_result_columns = [
        "Customer ID", "Contract", "Tenure", "Payment Method",
        "Monthly Charges", "Churn Probability (%)", "Prediction"
    ]
    missing_result_columns = [
        column for column in required_result_columns
        if column not in results.columns
    ]

    if missing_result_columns:
        st.error(
            "The saved report is missing columns: "
            + ", ".join(missing_result_columns)
            + ". Run batch prediction again."
        )
        st.stop()

    if results.empty:
        st.warning("The saved prediction report contains no records.")
        st.stop()

    # Recalculate the risk label using the threshold stored with this report.
    results["Churn Probability (%)"] = pd.to_numeric(
        results["Churn Probability (%)"], errors="coerce"
    )
    results["Tenure"] = pd.to_numeric(results["Tenure"], errors="coerce")
    results = results.dropna(
        subset=["Churn Probability (%)", "Tenure"]
    ).copy()

    if results.empty:
        st.error("The saved report does not contain valid prediction scores.")
        st.stop()

    results["Prediction"] = results["Churn Probability (%)"].apply(
        lambda score: (
            "High Risk" if score >= saved_threshold * 100 else "Lower Risk"
        )
    )

    high_risk = results[
        results["Prediction"] == "High Risk"
    ].copy()

    st.success("Saved batch prediction data loaded successfully.")

    st.subheader("Retention Overview")
    total_customers = len(results)
    high_risk_count = len(high_risk)
    high_risk_percentage = high_risk_count / total_customers * 100
    average_risk = results["Churn Probability (%)"].mean()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Customers Analysed", f"{total_customers:,}")
    col2.metric("High-Risk Customers", f"{high_risk_count:,}")
    col3.metric("High-Risk Share", f"{high_risk_percentage:.1f}%")
    col4.metric("Average Churn Score", f"{average_risk:.1f}%")

    st.caption(
        f"High risk is defined as a predicted churn probability of at least "
        f"{saved_threshold * 100:.0f}%."
    )
    st.caption(f"Persistent report: {BATCH_RESULTS_PATH.name}")
    st.divider()

    st.subheader("Priority Customer Contact List")

    if high_risk.empty:
        st.success(
            "No customers crossed the configured high-risk threshold."
        )
    else:
        high_risk = high_risk.sort_values(
            "Churn Probability (%)", ascending=False
        ).reset_index(drop=True)
        high_risk.insert(0, "Priority Rank", range(1, len(high_risk) + 1))

        st.write(
            "Customers are ranked by predicted churn probability. "
            "The highest scores appear first."
        )
        st.dataframe(
            high_risk.head(20),
            use_container_width=True,
            hide_index=True
        )

        priority_csv = high_risk.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download High-Risk Customer List",
            data=priority_csv,
            file_name="churniq_retention_priority.csv",
            mime="text/csv"
        )

    st.divider()
    st.subheader("Customer Segment Risk Analysis")

    segment_column = st.selectbox(
        "Analyse customers by",
        ["Contract", "Payment Method", "Tenure Group"]
    )

    analysis_df = results.copy()
    analysis_df["Tenure Group"] = pd.cut(
        analysis_df["Tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=[
            "0–12 months", "13–24 months",
            "25–48 months", "49–72 months"
        ]
    )

    segment_summary = (
        analysis_df.groupby(segment_column, observed=False)
        .agg(
            Customers=("Customer ID", "count"),
            Average_Predicted_Churn=("Churn Probability (%)", "mean"),
            High_Risk_Customers=(
                "Prediction",
                lambda values: (values == "High Risk").sum()
            )
        )
        .reset_index()
    )

    segment_summary["High Risk Share (%)"] = (
        segment_summary["High_Risk_Customers"]
        / segment_summary["Customers"].replace(0, float("nan"))
        * 100
    ).round(2)
    segment_summary["Average_Predicted_Churn"] = (
        segment_summary["Average_Predicted_Churn"].round(2)
    )

    st.dataframe(
        segment_summary,
        use_container_width=True,
        hide_index=True
    )

    nonempty_segments = segment_summary.dropna(
        subset=["Average_Predicted_Churn"]
    )
    if not nonempty_segments.empty:
        segment_fig = px.bar(
            nonempty_segments,
            x=segment_column,
            y="Average_Predicted_Churn",
            title=f"Average Predicted Churn by {segment_column}",
            labels={
                "Average_Predicted_Churn": "Average Predicted Churn (%)"
            },
            text_auto=".1f"
        )
        st.plotly_chart(segment_fig, use_container_width=True)

    st.divider()
    st.subheader("Suggested Retention Strategies")
    st.write(
        "These suggestions are based on observable customer attributes. "
        "They are business rules, not experimentally validated interventions."
    )

    if high_risk.empty:
        st.info("There are no high-risk customers to prioritise in this batch.")
    else:
        contract_risk = high_risk[
            high_risk["Contract"] == "Month-to-month"
        ]
        short_tenure_risk = high_risk[high_risk["Tenure"] <= 12]
        electronic_check_risk = high_risk[
            high_risk["Payment Method"] == "Electronic check"
        ]

        col1, col2, col3 = st.columns(3)
        col1.metric("Month-to-Month", len(contract_risk))
        col2.metric("Tenure ≤ 12 Months", len(short_tenure_risk))
        col3.metric("Electronic Check", len(electronic_check_risk))

        if not contract_risk.empty:
            st.markdown(
                "**Contract engagement:** Review whether month-to-month "
                "customers would benefit from a suitable longer-term plan."
            )
        if not short_tenure_risk.empty:
            st.markdown(
                "**Early customer engagement:** Consider onboarding check-ins "
                "and proactive support for newer customers."
            )
        if not electronic_check_risk.empty:
            st.markdown(
                "**Payment convenience:** Explain available automatic "
                "payment options where appropriate."
            )
        if (
            contract_risk.empty
            and short_tenure_risk.empty
            and electronic_check_risk.empty
        ):
            st.write(
                "Review high-risk customer feedback, service usage and support "
                "history before selecting a retention action."
            )


# ==========================================================
# 11. EXPLAINABLE AI
# ==========================================================

elif page == "Explainable AI":

    st.header("Explainable AI – SHAP Analysis")
    st.write(
        "SHAP (SHapley Additive exPlanations) helps explain which features "
        "influence the model's predictions."
    )

    importance_path = SHAP_DIR / "feature_importance.csv"
    importance_image = SHAP_DIR / "shap_feature_importance.png"
    beeswarm_image = SHAP_DIR / "shap_beeswarm.png"
    individual_image = SHAP_DIR / "individual_customer_explanation.png"

    st.subheader("Global Feature Importance")
    if importance_path.exists():
        importance_df = pd.read_csv(importance_path)
        st.dataframe(
            importance_df.head(15),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.warning("Feature importance CSV was not found.")

    st.subheader("SHAP Feature Importance")
    if importance_image.exists():
        st.image(str(importance_image), use_container_width=True)
    else:
        st.warning("SHAP feature-importance image was not found.")

    st.subheader("SHAP Beeswarm Plot")
    if beeswarm_image.exists():
        st.image(str(beeswarm_image), use_container_width=True)
    else:
        st.warning("SHAP beeswarm image was not found.")

    st.subheader("Individual Customer Explanation")
    if individual_image.exists():
        st.image(str(individual_image), use_container_width=True)
    else:
        st.warning("Individual customer explanation image was not found.")

    st.caption(
        "Mean absolute SHAP values represent feature-importance magnitude. "
        "The beeswarm plot provides additional information about the direction "
        "of feature contributions. SHAP explanations describe model behaviour; "
        "they do not establish causation."
    )


# ==========================================================
# 12. FOOTER
# ==========================================================

st.divider()
st.caption(
    "ChurnIQ | Customer Churn Prediction & Retention Analytics "
    "| Built with Python, XGBoost, SHAP and Streamlit"
)

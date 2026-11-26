
import pandas as pd
import plotly.express as px
from pathlib import Path

# Project paths
DATA_PATH = Path("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
OUTPUT_DIR = Path("reports/eda")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

# -------------------------------
# DATA CLEANING
# -------------------------------

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].astype(str).str.strip(),
    errors="coerce"
)

print("Missing TotalCharges:", df["TotalCharges"].isnull().sum())

# Check whether missing values belong to zero-tenure customers
print("\nMissing values by tenure:")
print(df[df["TotalCharges"].isnull()][["tenure", "Churn"]])

# Apply documented assumption for zero-tenure customers
df.loc[
    (df["TotalCharges"].isnull()) & (df["tenure"] == 0),
    "TotalCharges"
] = 0

if df["TotalCharges"].isnull().any():
    raise ValueError("Unexpected missing TotalCharges values found.")

print("\nRemaining missing TotalCharges:",
      df["TotalCharges"].isnull().sum())


# -------------------------------
# CHURN DISTRIBUTION
# -------------------------------

churn_counts = df["Churn"].value_counts().reset_index()
churn_counts.columns = ["Churn", "Customers"]

fig1 = px.pie(
    churn_counts,
    names="Churn",
    values="Customers",
    title="Customer Churn Distribution",
    hole=0.45
)

fig1.write_html(OUTPUT_DIR / "churn_distribution.html")


# -------------------------------
# CHURN BY CONTRACT
# -------------------------------

contract_data = (
    df.groupby("Contract", observed=True)["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
    .reset_index(name="ChurnRate")
)

fig2 = px.bar(
    contract_data,
    x="Contract",
    y="ChurnRate",
    title="Churn Rate by Contract Type",
    text_auto=".2f"
)

fig2.update_layout(
    yaxis_title="Churn Rate (%)",
    xaxis_title="Contract Type"
)

fig2.write_html(OUTPUT_DIR / "churn_by_contract.html")


# -------------------------------
# CHURN BY TENURE
# -------------------------------

df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["0-12 months", "13-24 months",
            "25-48 months", "49-72 months"]
)

tenure_data = (
    df.groupby("TenureGroup", observed=True)["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
    .reset_index(name="ChurnRate")
)

fig3 = px.bar(
    tenure_data,
    x="TenureGroup",
    y="ChurnRate",
    title="Churn Rate by Customer Tenure",
    text_auto=".2f"
)

fig3.update_layout(
    yaxis_title="Churn Rate (%)",
    xaxis_title="Customer Tenure"
)

fig3.write_html(OUTPUT_DIR / "churn_by_tenure.html")


# -------------------------------
# CHURN BY PAYMENT METHOD
# -------------------------------

payment_data = (
    df.groupby("PaymentMethod")["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
    .reset_index(name="ChurnRate")
    .sort_values("ChurnRate", ascending=False)
)

fig4 = px.bar(
    payment_data,
    x="PaymentMethod",
    y="ChurnRate",
    title="Churn Rate by Payment Method",
    text_auto=".2f"
)

fig4.update_layout(
    xaxis_title="Payment Method",
    yaxis_title="Churn Rate (%)"
)

fig4.write_html(OUTPUT_DIR / "churn_by_payment.html")


# -------------------------------
# MONTHLY CHARGES VS CHURN
# -------------------------------

fig5 = px.box(
    df,
    x="Churn",
    y="MonthlyCharges",
    color="Churn",
    title="Monthly Charges vs Customer Churn",
    points="outliers"
)

fig5.write_html(OUTPUT_DIR / "monthly_charges_vs_churn.html")


# -------------------------------
# TENURE DISTRIBUTION VS CHURN
# -------------------------------

fig6 = px.histogram(
    df,
    x="tenure",
    color="Churn",
    nbins=36,
    barmode="overlay",
    title="Customer Tenure Distribution by Churn"
)

fig6.update_layout(
    xaxis_title="Tenure (Months)",
    yaxis_title="Number of Customers"
)

fig6.write_html(OUTPUT_DIR / "tenure_distribution.html")


print("\nEDA COMPLETED SUCCESSFULLY!")
print(f"Charts saved inside: {OUTPUT_DIR}")

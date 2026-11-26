
import pandas as pd

# Load original dataset
df = pd.read_csv(
    "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

print("\n========== DATA QUALITY ANALYSIS ==========")

# 1. Check blank values in TotalCharges
df["TotalCharges"] = df["TotalCharges"].astype(str).str.strip()

blank_values = (df["TotalCharges"] == "").sum()

print("\nBlank TotalCharges values:", blank_values)

# 2. Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

print("Missing TotalCharges after conversion:",
      df["TotalCharges"].isnull().sum())

# 3. Investigate customers with zero tenure
zero_tenure = df[df["tenure"] == 0]

print("\nCustomers with zero tenure:")
print(zero_tenure[["customerID", "tenure", "TotalCharges", "Churn"]])

# 4. Calculate churn percentage
churn_percentage = (
    df["Churn"].value_counts(normalize=True) * 100
)

print("\nChurn percentage:")
print(churn_percentage.round(2))

# 5. Analyze churn by contract type
contract_churn = pd.crosstab(
    df["Contract"],
    df["Churn"],
    normalize="index"
) * 100

print("\nChurn percentage by contract:")
print(contract_churn.round(2))

# 6. Analyze churn by tenure
df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["0-12 months", "13-24 months",
            "25-48 months", "49-72 months"]
)

tenure_churn = pd.crosstab(
    df["TenureGroup"],
    df["Churn"],
    normalize="index"
) * 100

print("\nChurn percentage by tenure:")
print(tenure_churn.round(2))

print("\n========== ANALYSIS COMPLETED ==========")

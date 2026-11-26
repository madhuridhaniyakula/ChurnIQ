
import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy import sparse
from sklearn.model_selection import train_test_split

from preprocess import load_data, split_features_target


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

MODEL_PATH = Path("models/churniq_xgboost_pipeline.joblib")
OUTPUT_DIR = Path("reports/shap")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# --------------------------------------------------
# 2. Load model and dataset
# --------------------------------------------------

print("Loading saved XGBoost pipeline...")

pipeline = joblib.load(MODEL_PATH)

df = load_data()

X, y, categorical_features = split_features_target(df)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)


# --------------------------------------------------
# 3. Extract preprocessing and classifier
# --------------------------------------------------

preprocessor = pipeline.named_steps["preprocessor"]
classifier = pipeline.named_steps["classifier"]

# Transform the raw data using the fitted preprocessor
X_train_processed = preprocessor.transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Convert sparse matrices to dense arrays for SHAP
if sparse.issparse(X_train_processed):
    X_train_processed = X_train_processed.toarray()

if sparse.issparse(X_test_processed):
    X_test_processed = X_test_processed.toarray()

# Get names of transformed features
feature_names = preprocessor.get_feature_names_out()

print("Processed training shape:", X_train_processed.shape)
print("Processed testing shape:", X_test_processed.shape)
print("Number of features:", len(feature_names))


# --------------------------------------------------
# 4. Select background and explanation samples
# --------------------------------------------------

# Background data helps SHAP establish a reference
background = pd.DataFrame(
    X_train_processed[:100],
    columns=feature_names
)

# Explain a sample of test customers
explain_data = pd.DataFrame(
    X_test_processed[:300],
    columns=feature_names
)


# --------------------------------------------------
# 5. Generate SHAP explanations
# --------------------------------------------------

print("\nGenerating SHAP values...")

explainer = shap.TreeExplainer(
    classifier,
    data=background,
    feature_perturbation="interventional",
    model_output="raw"
)

shap_values = explainer.shap_values(explain_data)

# Handle SHAP versions that return an extra class dimension
if isinstance(shap_values, list):
    shap_values = shap_values[1]

if getattr(shap_values, "ndim", None) == 3:
    shap_values = shap_values[:, :, 1]

print("SHAP values generated successfully!")


# --------------------------------------------------
# 6. Global feature importance
# --------------------------------------------------

importance = pd.DataFrame({
    "Feature": feature_names,
    "Mean_Absolute_SHAP": abs(shap_values).mean(axis=0)
})

importance = importance.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
)

importance.to_csv(
    OUTPUT_DIR / "feature_importance.csv",
    index=False
)

print("\nTop 15 influential features:")
print(importance.head(15).to_string(index=False))


# --------------------------------------------------
# 7. Global SHAP bar plot
# --------------------------------------------------

plt.figure()

shap.summary_plot(
    shap_values,
    explain_data,
    plot_type="bar",
    max_display=15,
    show=False
)

plt.title("Top 15 Global Churn Drivers")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 8. SHAP beeswarm plot
# --------------------------------------------------

plt.figure()

shap.summary_plot(
    shap_values,
    explain_data,
    max_display=15,
    show=False
)

plt.title("SHAP Feature Impact on Churn Predictions")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "shap_beeswarm.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 9. Local explanation for one customer
# --------------------------------------------------

# Explain the first customer in our explanation sample
local_explanation = shap.Explanation(
    values=shap_values[0],
    base_values=explainer.expected_value,
    data=explain_data.iloc[0].values,
    feature_names=list(feature_names)
)

plt.figure()

shap.plots.waterfall(
    local_explanation,
    max_display=12,
    show=False
)

plt.title("Individual Customer Churn Explanation")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "individual_customer_explanation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 10. Display customer prediction
# --------------------------------------------------

customer_probability = pipeline.predict_proba(
    X_test.iloc[[0]]
)[0, 1]

print("\n========== CUSTOMER EXPLANATION ==========")

print("Customer churn probability:",
      round(customer_probability, 4))

print("Predicted risk:",
      "High" if customer_probability >= 0.55 else "Below high-risk threshold")

print("\nSHAP analysis completed successfully!")

print("Reports saved in:", OUTPUT_DIR)

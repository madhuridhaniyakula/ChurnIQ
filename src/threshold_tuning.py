
import joblib
import pandas as pd
import plotly.express as px

from pathlib import Path
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix
)
from xgboost import XGBClassifier

from preprocess import (
    load_data,
    split_features_target,
    build_preprocessor
)


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")
CHART_DIR = REPORT_DIR / "threshold_analysis"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# --------------------------------------------------
# 2. Load the original training data
# --------------------------------------------------

df = load_data()

X, y, categorical_features = split_features_target(df)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

# Split training data again to create validation data.
# The original test set is not used here.

X_subtrain, X_validation, y_subtrain, y_validation = (
    train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_train
    )
)

print("Model training records:", len(X_subtrain))
print("Validation records:", len(X_validation))
print("Original test records reserved:", len(X_test))


# --------------------------------------------------
# 3. Calculate class imbalance ratio
# --------------------------------------------------

negative_count = (y_subtrain == 0).sum()
positive_count = (y_subtrain == 1).sum()

scale_pos_weight = negative_count / positive_count


# --------------------------------------------------
# 4. Build XGBoost pipeline
# --------------------------------------------------

xgb_model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

pipeline = Pipeline(steps=[
    (
        "preprocessor",
        clone(build_preprocessor(categorical_features))
    ),
    ("classifier", xgb_model)
])


# --------------------------------------------------
# 5. Train using only the subtraining data
# --------------------------------------------------

print("\nTraining XGBoost...")

pipeline.fit(X_subtrain, y_subtrain)

# Obtain churn probabilities on validation data
y_prob = pipeline.predict_proba(X_validation)[:, 1]


# --------------------------------------------------
# 6. Evaluate different thresholds
# --------------------------------------------------

thresholds = [
    round(value, 2)
    for value in [0.20, 0.25, 0.30, 0.35, 0.40,
                  0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
]

results = []

for threshold in thresholds:

    y_pred = (y_prob >= threshold).astype(int)

    precision = precision_score(
        y_validation, y_pred, zero_division=0
    )

    recall = recall_score(
        y_validation, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_validation, y_pred, zero_division=0
    )

    accuracy = accuracy_score(
        y_validation, y_pred
    )

    tn, fp, fn, tp = confusion_matrix(
        y_validation, y_pred, labels=[0, 1]
    ).ravel()

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "True_Negatives": tn,
        "False_Positives": fp,
        "False_Negatives": fn,
        "True_Positives": tp
    })


# --------------------------------------------------
# 7. Create comparison report
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    REPORT_DIR / "threshold_comparison.csv",
    index=False
)

# Candidate threshold with the highest validation F1
best_index = results_df["F1_Score"].idxmax()
best_row = results_df.loc[best_index]

print("\n========== THRESHOLD COMPARISON ==========")

print(
    results_df[
        ["Threshold", "Accuracy", "Precision", "Recall", "F1_Score"]
    ].round(4).to_string(index=False)
)

print("\n========== BEST F1 CANDIDATE ==========")

print("Threshold:", best_row["Threshold"])
print("Precision:", round(best_row["Precision"], 4))
print("Recall:", round(best_row["Recall"], 4))
print("F1-score:", round(best_row["F1_Score"], 4))


# --------------------------------------------------
# 8. Visualize threshold performance
# --------------------------------------------------

chart_data = results_df.melt(
    id_vars="Threshold",
    value_vars=["Precision", "Recall", "F1_Score"],
    var_name="Metric",
    value_name="Score"
)

fig = px.line(
    chart_data,
    x="Threshold",
    y="Score",
    color="Metric",
    markers=True,
    title="XGBoost Performance Across Classification Thresholds"
)

fig.update_layout(
    xaxis_title="Classification Threshold",
    yaxis_title="Metric Score",
    yaxis_range=[0, 1]
)

fig.write_html(
    CHART_DIR / "threshold_performance.html"
)


# --------------------------------------------------
# 9. Save validation model for inspection
# --------------------------------------------------

joblib.dump(
    pipeline,
    MODEL_DIR / "xgboost_validation_pipeline.joblib"
)

print("\nThreshold analysis completed successfully!")
print("Report:", REPORT_DIR / "threshold_comparison.csv")
print("Chart:", CHART_DIR / "threshold_performance.html")

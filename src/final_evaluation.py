
import json
import joblib
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)
from xgboost import XGBClassifier

from preprocess import (
    load_data,
    split_features_target,
    build_preprocessor
)


# Configuration
THRESHOLD = 0.55
RANDOM_STATE = 42

MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)


# Load and split data
df = load_data()

X, y, categorical_features = split_features_target(df)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)


# Calculate class imbalance ratio
negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_pos_weight = negative_count / positive_count


# Build final XGBoost pipeline
pipeline = Pipeline(steps=[
    (
        "preprocessor",
        clone(build_preprocessor(categorical_features))
    ),
    (
        "classifier",
        XGBClassifier(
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
    )
])


# Train on all original training records
print("Training final XGBoost model...")

pipeline.fit(X_train, y_train)


# Evaluate on the test set
y_prob = pipeline.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= THRESHOLD).astype(int)


# Calculate metrics
metrics = {
    "threshold": THRESHOLD,
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(
        y_test, y_pred, zero_division=0
    ),
    "recall": recall_score(
        y_test, y_pred, zero_division=0
    ),
    "f1_score": f1_score(
        y_test, y_pred, zero_division=0
    ),
    "roc_auc": roc_auc_score(y_test, y_prob),
    "pr_auc": average_precision_score(y_test, y_prob)
}

print("\n========== FINAL EVALUATION ==========")

for name, value in metrics.items():
    print(f"{name}: {value:.4f}" if isinstance(value, float)
          else f"{name}: {value}")


print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Churn", "Churn"],
    zero_division=0
))


# Save model
joblib.dump(
    pipeline,
    MODEL_DIR / "churniq_xgboost_pipeline.joblib"
)

# Save threshold configuration
with open(MODEL_DIR / "model_config.json", "w") as file:
    json.dump({
        "model": "XGBoost",
        "threshold": THRESHOLD,
        "positive_class": "Churn",
        "random_state": RANDOM_STATE
    }, file, indent=4)

# Save metrics
pd.DataFrame([metrics]).to_csv(
    REPORT_DIR / "final_model_metrics.csv",
    index=False
)

print("\nFinal model and configuration saved successfully!")

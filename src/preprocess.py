
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DATA_PATH = Path("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

TARGET = "Churn"
ID_COLUMN = "customerID"

NUMERICAL_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]


# --------------------------------------------------
# 2. Load and clean the dataset
# --------------------------------------------------

def load_data():

    df = pd.read_csv(DATA_PATH)

    # Convert TotalCharges from string to numeric
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip(),
        errors="coerce"
    )

    # The missing values belong to zero-tenure customers
    df.loc[
        (df["TotalCharges"].isna()) & (df["tenure"] == 0),
        "TotalCharges"
    ] = 0

    # Check for unexpected missing values
    if df["TotalCharges"].isna().any():
        raise ValueError(
            "Unexpected missing values in TotalCharges."
        )

    # Encode target: No = 0, Yes = 1
    df[TARGET] = df[TARGET].map({
        "No": 0,
        "Yes": 1
    })

    if df[TARGET].isna().any():
        raise ValueError("Unexpected target labels found.")

    return df


# --------------------------------------------------
# 3. Separate input features and target
# --------------------------------------------------

def split_features_target(df):

    # Remove identifier and target from input features
    X = df.drop(columns=[ID_COLUMN, TARGET])

    # Target variable
    y = df[TARGET]

    # Identify categorical columns automatically
    categorical_features = [
        column for column in X.columns
        if column not in NUMERICAL_FEATURES
    ]

    return X, y, categorical_features


# --------------------------------------------------
# 4. Build preprocessing pipelines
# --------------------------------------------------

def build_preprocessor(categorical_features):

    # Numerical preprocessing
    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Apply different transformations to different columns
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, categorical_features)
        ]
    )

    return preprocessor


# --------------------------------------------------
# 5. Train-test split and preprocessing
# --------------------------------------------------

def prepare_data():

    df = load_data()

    X, y, categorical_features = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    preprocessor = build_preprocessor(categorical_features)

    # Fit transformations ONLY on training data
    X_train_processed = preprocessor.fit_transform(X_train)

    # Apply the already-learned transformations to test data
    X_test_processed = preprocessor.transform(X_test)

    return (
        X_train_processed,
        X_test_processed,
        y_train,
        y_test,
        preprocessor
    )


# --------------------------------------------------
# 6. Run preprocessing
# --------------------------------------------------

if __name__ == "__main__":

    X_train, X_test, y_train, y_test, preprocessor = (
        prepare_data()
    )

    print("\n========== CHURNIQ PREPROCESSING ==========")

    print("\nTraining data shape:", X_train.shape)
    print("Testing data shape:", X_test.shape)

    print("\nTraining target distribution:")
    print(y_train.value_counts())

    print("\nTesting target distribution:")
    print(y_test.value_counts())

    print("\nTotal processed features:", X_train.shape[1])

    print("\nPreprocessing completed successfully!")

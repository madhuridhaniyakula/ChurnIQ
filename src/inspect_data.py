
import pandas as pd

# Load dataset
file_path = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(file_path)

# 1. Dataset preview
print("\n--- FIRST FIVE RECORDS ---")
print(df.head())

# 2. Dataset dimensions
print("\n--- DATASET SHAPE ---")
print(df.shape)

# 3. Column names
print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

# 4. Data types
print("\n--- DATA TYPES ---")
print(df.dtypes)

# 5. Missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# 6. Duplicate records
print("\n--- DUPLICATE RECORDS ---")
print(df.duplicated().sum())

# 7. Target distribution
print("\n--- CHURN DISTRIBUTION ---")
print(df["Churn"].value_counts())

# 8. Statistical summary
print("\n--- STATISTICAL SUMMARY ---")
print(df.describe(include="all"))

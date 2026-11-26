# ChurnIQ – Customer Churn Prediction & Retention Analytics

**An end-to-end machine learning project that predicts customer churn, explains prediction factors, and helps businesses prioritize customer retention.**

ChurnIQ is an interactive customer churn prediction and retention analytics application built using Python, XGBoost, SHAP, and Streamlit.

The project analyzes customer data, identifies churn patterns, predicts the likelihood of customers leaving a service, and provides insights that can support data-driven retention decisions.

## Project Overview

Customer churn is a major challenge for subscription-based businesses. Losing existing customers can affect revenue, profitability, and long-term growth.

ChurnIQ addresses this problem through machine learning and interactive analytics. It combines predictive modeling with explainable AI to help understand which customer characteristics are associated with churn and identify customers who may require retention attention.

## 📸 Dashboard Gallery

Explore all 23 screenshots covering the six major sections of ChurnIQ:

**[View Complete Dashboard Gallery →](GALLERY.md)**

The gallery includes Business Overview, Churn Analytics, Individual Customer Prediction, Batch Prediction, Retention Priority, and Explainable AI.

## Key Features

- **Exploratory Data Analysis:** Interactive analysis of customer demographics, tenure, contracts, services, and churn patterns.
- **Model Comparison:** Train and compare Logistic Regression, Random Forest, and XGBoost.
- **Individual Customer Prediction:** Predict churn probability for an individual customer.
- **Batch Prediction:** Upload customer data through CSV and generate predictions for multiple customers.
- **Threshold Optimization:** Compare classification thresholds to balance churn precision and recall.
- **Retention Prioritization:** Identify high-priority customers based on predicted churn probability.
- **Explainable AI:** Use SHAP to understand global feature importance and individual predictions.
- **Interactive Dashboard:** Explore customer analytics and predictions through Streamlit.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Dashboard | Streamlit |
| Model Persistence | Joblib |
| Version Control | Git, GitHub |

## Dataset

**Dataset:** IBM Telco Customer Churn

The dataset contains customer information from a telecommunications service provider.

| Attribute | Details |
|---|---|
| Total Records | 7,043 |
| Total Features | 21 |
| Target Variable | `Churn` |
| Churned Customers | 1,869 (26.54%) |
| Non-Churned Customers | 5,174 (73.46%) |

Important features include:
- Customer tenure
- Monthly and total charges
- Contract type
- Internet service
- Payment method
- Online security
- Technical support

The `customerID` column is retained for customer identification but excluded from model training.

## Machine Learning Workflow

1. **Data Loading:** Load and inspect the Telco Customer Churn dataset.
2. **Data Cleaning:** Handle missing values and convert data types.
3. **Exploratory Data Analysis:** Identify churn patterns and customer segments.
4. **Preprocessing:** Apply numerical imputation, standardization, categorical imputation, and one-hot encoding.
5. **Data Splitting:** Perform stratified training and testing splits.
6. **Model Training:** Train Logistic Regression, Random Forest, and XGBoost pipelines.
7. **Model Comparison:** Evaluate models using classification and ranking metrics.
8. **Threshold Tuning:** Analyze different classification thresholds using validation data.
9. **Final Evaluation:** Evaluate the selected XGBoost model at the chosen threshold.
10. **Explainability:** Apply SHAP to interpret model predictions.
11. **Dashboard:** Integrate predictions and analytics into an interactive Streamlit application.

## Model Performance

The final XGBoost model was evaluated using a classification threshold of **0.55**.

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 76.15% |
| Churn Precision | 53.73% |
| Churn Recall | 73.26% |
| Churn F1-score | 61.99% |
| ROC-AUC | 0.8400 |
| PR-AUC | 0.6543 |

### Confusion Matrix

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| Actual No Churn | 799 | 236 |
| Actual Churn | 100 | 274 |

### Model Interpretation

- The model identified 274 actual churn customers correctly.
- It detected approximately 73% of actual churn customers.
- The selected threshold prioritizes identifying potential churn customers while balancing precision and recall.
- The predictions can support retention prioritization, but do not establish that a customer will definitely churn.

**Evaluation transparency:** The original test set was used during initial model comparison and subsequently for final evaluation. Therefore, the reported results are not from a completely untouched holdout set. A fresh holdout evaluation is a planned improvement.

## Threshold Optimization

The classification threshold determines when a customer is classified as likely to churn.

Instead of relying only on the default 0.50 threshold, multiple thresholds were evaluated on a validation set.

The threshold of **0.55** achieved the highest validation F1-score among the tested thresholds:

- Validation precision: 56.81%
- Validation recall: 73.91%
- Validation F1-score: 64.24%

This threshold was selected as a candidate operating point. The ideal business threshold may vary depending on retention campaign costs and the consequences of false positives and false negatives.

## Explainable AI with SHAP

ChurnIQ uses SHAP (SHapley Additive exPlanations) to interpret the trained XGBoost model.

Some of the most influential features by mean absolute SHAP value were:

1. Month-to-month contract
2. Customer tenure
3. Monthly charges
4. Total charges
5. Fiber optic internet service
6. Two-year contract
7. Online security
8. Technical support

SHAP visualizations are available in the `reports/shap/` directory.

These explanations describe model behavior and feature contributions; they should not be interpreted as proof of causation.

## Project Structure

```text
ChurnIQ/
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── src/
│   ├── eda.py
│   ├── preprocess.py
│   ├── train_models.py
│   ├── threshold_tuning.py
│   ├── final_evaluation.py
│   └── explain_model.py
│
├── models/
│   ├── logistic_regression.joblib
│   ├── random_forest.joblib
│   ├── xgboost.joblib
│   ├── xgboost_validation_pipeline.joblib
│   ├── churniq_xgboost_pipeline.joblib
│   └── model_config.json
│
├── dashboard/
│   └── app.py
│
├── reports/
│   ├── eda/
│   ├── threshold_analysis/
│   ├── shap/
│   ├── final_model_metrics.csv
│   └── threshold_comparison.csv
│
├── notebooks/
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/madhuridhaniyakula/ChurnIQ.git
cd ChurnIQ
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn plotly scikit-learn streamlit joblib xgboost shap jupyter
```

### 5. Run the dashboard

```bash
python -m streamlit run dashboard/app.py
```

The Streamlit application will open in your browser.

## Future Enhancements

- Evaluate the model on a completely untouched holdout dataset.
- Introduce cost-sensitive retention optimization.
- Add customer segmentation and retention campaign analytics.
- Explore probability calibration.
- Deploy the dashboard to a cloud platform.

## Project Objective

ChurnIQ demonstrates practical skills in machine learning, data preprocessing, model evaluation, threshold optimization, explainable AI, and interactive dashboard development.

**Built as a portfolio project to explore how predictive analytics can support customer retention decisions.**

# Intelligent Customer Churn Prediction & Business Decision Support System

## Project Overview

This project is an end-to-end machine learning solution that
predicts customer churn in the telecommunications industry,
explains factors influencing individual predictions, and
provides actionable customer retention recommendations.

The application is designed to support business decisions
rather than replace human judgment.

## Dataset

- Dataset: IBM Telco Customer Churn
- Records: 7,043
- Original columns: 21
- Target variable: Churn
- Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

The dataset is a publicly available sample representing a
fictional telecommunications company and is used for educational
and assessment purposes. Refer to the dataset publisher's usage
terms for redistribution.

## Technology Stack

- Python 3.10.6
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Jupyter Notebook

## Project Workflow

1. Problem understanding and dataset inspection
2. Data cleaning and validation
3. Exploratory Data Analysis
4. Feature engineering
5. Data preprocessing
6. Stratified train-test splitting
7. Model training and cross-validation
8. Model selection
9. Classification threshold optimization
10. Model evaluation and interpretation
11. Streamlit application development

## Data Preprocessing

- Converted TotalCharges from text to numerical values.
- Replaced missing TotalCharges with zero for customers
  whose tenure was zero.
- Checked duplicate records, missing values, invalid values
  and potential outliers.
- Removed customerID from model inputs.
- Encoded categorical features using OneHotEncoder.
- Standardized numerical features using StandardScaler.
- Encoded the target variable as 0 and 1.
- Created a TotalServices feature representing the number
  of selected subscribed services.

Preprocessing was integrated into a Scikit-learn pipeline
to prevent validation and test data from influencing fitted
preprocessing parameters.

## Model Development

Three classification models were trained and compared using
5-fold stratified cross-validation:

- Logistic Regression
- Random Forest
- Gradient Boosting

The dataset was divided into an 80% training set and a
20% testing set using stratified sampling.

## Cross-Validation Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8019 | 0.6521 | 0.5438 | 0.5924 | 0.8462 |
| Random Forest | 0.8025 | 0.6667 | 0.5130 | 0.5796 | 0.8426 |
| Gradient Boosting | 0.8032 | 0.6612 | 0.5298 | 0.5881 | 0.8485 |

## Final Model Selection

Logistic Regression was selected because of its:

- Highest cross-validation recall and F1 score.
- Competitive ROC-AUC.
- Smallest observed training-validation performance gap.
- Computational efficiency.
- Interpretable model coefficients.

## Threshold Optimization

The default classification threshold of 0.50 was optimized
to approximately 0.1658 using the F2 score and out-of-fold
training predictions.

F2 was selected because the project prioritizes identifying
potentially churning customers over minimizing false positives.

## Final Test Results

| Metric | Default Threshold | Optimized Threshold |
|---|---:|---:|
| Accuracy | 80.55% | 67.78% |
| Precision | 65.72% | 44.69% |
| Recall | 55.88% | 90.11% |
| F1 Score | 0.6040 | 0.5975 |
| F2 Score | 0.5761 | 0.7489 |
| ROC-AUC | 0.8421 | 0.8421 |

### Confusion Matrix - Optimized Threshold

- True Negatives: 618
- False Positives: 417
- False Negatives: 37
- True Positives: 337

The optimized threshold identified 337 out of 374 actual
churning customers. However, it also increased the number
of false positives, requiring human review.

## Model Explainability

The project implements:

- Logistic Regression coefficient analysis.
- Permutation feature importance.
- Individual feature contribution analysis.
- Preliminary demographic performance analysis.

Individual explanations show contributions to the model's
predicted log-odds, not causal effects or direct percentage
changes in probability.

## Key Business Insights

1. Customers with shorter tenure tend to churn more.
2. Month-to-month contracts have higher churn rates.
3. Churned customers have higher average monthly charges.
4. Electronic check users show higher churn rates.
5. Fiber optic customers show higher churn rates.
6. Customers without technical support show higher churn rates.

These findings support retention strategies involving
customer onboarding, service quality, subscription plans,
billing improvements and technical assistance.

## Application Features

The Streamlit application contains four sections:

1. Overview
   - Customer statistics and churn distribution.
   - Customer segment analysis.

2. Churn Prediction
   - Customer input interface.
   - Churn classification and estimated probability.
   - Individual prediction explanations.
   - Rule-based retention recommendations.

3. Model Performance
   - Model comparison.
   - Evaluation metrics.
   - Feature importance.
   - Demographic performance analysis.

4. Business Insights
   - Evidence-based findings.
   - Retention recommendations.
   - Model limitations.

## Project Structure

```text
customer-churn-prediction/
├── data/
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   └── 03_model_development.ipynb
├── models/
│   ├── churn_model.joblib
│   └── model_metadata.json
├── reports/
├── app.py
├── dashboard.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Execution

### Create a virtual environment

```powershell
python -m venv venv
```

### Activate the virtual environment

```powershell
.\venv\Scripts\activate
```

### Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### Reproduce the training workflow

Download the original dataset and place it inside the data
directory as WA_Fn-UseC_-Telco-Customer-Churn.csv.

Execute the notebooks in the following order:

1. 01_data_understanding.ipynb
2. 02_eda.ipynb
3. 03_model_development.ipynb

This regenerates the cleaned dataset, trained model,
metadata and evaluation reports.

### Start the application

```powershell
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Limitations

- The dataset represents a fictional telecommunications company.
- Initial exploratory analysis used the complete dataset.
- The optimized threshold produces additional false positives.
- Correlated and redundant features affect interpretation.
- Permutation importance may disrupt relationships between
  dependent features.
- The additional TotalServices feature has not been evaluated
  through a separate ablation study.
- Model probabilities are estimates and not guarantees.
- Correlation does not establish causation.
- Real-world deployment requires external validation,
  further fairness evaluation and human oversight.

## AI Assistance Disclosure

ChatGPT was used for learning support, implementation guidance,
code generation, debugging and documentation assistance.

The implementation was developed incrementally, reviewed and
executed by the author while studying the underlying machine
learning concepts and interpreting the generated results.

## Author

Mayur Chaudhari

Bachelor of Engineering - Computer Engineering

Developed as part of the AI/ML Internship Ability Assessment
for DevTech IT Solution.

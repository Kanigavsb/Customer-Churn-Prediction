# Customer Churn Prediction Using Machine Learning

## Project Overview

This project predicts whether a telecom customer is likely to leave the company using Machine Learning.

A Random Forest Classification model is developed using the IBM Telco Customer Churn dataset. The project includes data preprocessing, feature engineering, feature selection, hyperparameter tuning, model evaluation, and explainable AI using SHAP.

The trained model is saved as a Pickle file and used to predict churn for new customer data.
## Problem Statement

Customer churn is a major challenge for telecommunication companies. Losing customers can affect business revenue and growth.

The objective of this project is to build a Machine Learning model that identifies customers who are likely to leave the company. This helps businesses understand customer behavior and take preventive actions to improve customer retention.

## Dataset Description

- **Dataset:** IBM Telco Customer Churn
- **Total Records:** 7,043
- **Original Features:** 21
- **Target Variable:** Churn
- **Target Classes:** Yes and No

The dataset contains customer information such as:
- Customer demographics
- Internet and phone services
- Contract details
- Monthly charges
- Total charges
- Customer tenure

The target variable indicates whether a customer has left the company.
## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| Pandas | Data Processing |
| NumPy | Numerical Operations |
| Matplotlib | Data Visualization |
| Seaborn | Statistical Visualization |
| Scikit-learn | Machine Learning |
| SHAP | Model Explainability |
| Joblib | Model Serialization |
| VS Code | Development Environment |

## Project Workflow

1. Dataset Collection
2. Data Exploration and Analysis
3. Data Cleaning and Preprocessing
4. Feature Engineering
5. Feature Selection using SelectKBest
6. Train-Test Split
7. Random Forest Model Development
8. Hyperparameter Tuning using GridSearchCV
9. Stratified 5-Fold Cross-Validation
10. Model Evaluation
11. SHAP Global and Local Explainability
12. Model Saving using Pickle
13. Customer Churn Prediction Testing
## Data Preprocessing

The following preprocessing steps were performed:

- Removed the customerID column because it does not contribute to churn prediction.
- Converted TotalCharges into numeric format.
- Handled missing values by replacing them with 0.
- Converted the target variable Churn into numerical values:
  - No = 0
  - Yes = 1
- Applied One-Hot Encoding to categorical features.
- Applied StandardScaler to numerical features.

## Feature Engineering

Two new features were created to improve model learning:

**1. AverageMonthlySpend**

Calculated using TotalCharges divided by customer tenure.

**2. TenureGroup**

Customers were grouped based on their tenure:

- New: 0–12 months
- Regular: 13–24 months
- Loyal: 25–48 months
- LongTerm: 49–72 months

## Feature Selection

SelectKBest with ANOVA F-test (`f_classif`) was used to select the top 30 features from the transformed dataset.

Feature selection was included inside the Machine Learning Pipeline to avoid data leakage during cross-validation.
## Model Development

A Random Forest Classifier was selected for customer churn prediction.

The dataset was divided into:
- Training Data: 80%
- Testing Data: 20%

Stratified sampling was used to maintain the original class distribution in both datasets.

## Hyperparameter Tuning

GridSearchCV was used to identify the best hyperparameters for the Random Forest model.

The following parameters were tuned:

| Parameter | Values Tested |
|---|---|
| n_estimators | 100, 200 |
| max_depth | None, 10 |
| min_samples_split | 2, 5 |
| min_samples_leaf | 1, 2 |

**Best Hyperparameters:**

- n_estimators: 200
- max_depth: 10
- min_samples_split: 2
- min_samples_leaf: 2

## Cross-Validation

Stratified 5-Fold Cross-Validation was used during GridSearchCV.

- Number of folds: 5
- Scoring metric: F1-score
- Best Cross-Validation F1-score: 0.5843

All preprocessing and feature selection steps were included inside the pipeline to prevent data leakage.
## Model Explainability Using SHAP

SHAP (SHapley Additive exPlanations) was used to understand how different features influence the model's predictions.

### Global Explainability

Global SHAP analysis explains the overall impact of features on customer churn predictions.

Two visualizations were generated:

1. **SHAP Summary Plot (`shap_summary.png`)** – Shows how features influence model predictions.
2. **Feature Importance Plot (`shap_feature_importance.png`)** – Displays the overall importance of selected features.

### Local Explainability

A SHAP Waterfall Plot (`shap_local_explanation.png`) was generated to explain an individual customer's prediction.

It shows how each selected feature contributes towards increasing or decreasing the predicted churn probability.

### SHAP Output Files

- `shap_summary.png`
- `shap_feature_importance.png`
- `shap_local_explanation.png`
## Model Deployment

The trained Random Forest model was saved using Joblib in Pickle format.

**Model File:** `models/churn_model.pkl`

A separate Python script (`predict.py`) was created to load the saved model and perform predictions on new customer data.

### Prediction Testing

The deployed model was tested using a sample customer record.

**Sample Prediction Result:**

- Predicted Class: Not Churn
- Churn Probability: 49.79%

The model successfully loaded the saved artifact and generated a prediction for the sample customer.

## Conclusion

This project demonstrates an end-to-end Machine Learning workflow for customer churn prediction.

A Random Forest Classifier was developed using preprocessing, feature engineering, feature selection, GridSearchCV, and Stratified 5-Fold Cross-Validation.

SHAP was used to explain global and individual predictions. The trained model was saved and successfully tested using a separate prediction script.

The project provides a foundation for identifying customers at risk of leaving a telecommunications service.
## Project Structure

```text
Customer-Churn-Prediction/
│
├── dataset/
│   └── Telco-Customer-Churn.csv
│
├── models/
│   └── churn_model.pkl
│
├── venv/
│
├── explore_data.py
├── train_model.py
├── explainability.py
├── predict.py
├── shap_summary.png
├── shap_feature_importance.png
├── shap_local_explanation.png
├── requirements.txt
└── README.md
```

## Installation and Execution

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd Customer-Churn-Prediction
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the Model

```bash
python train_model.py
```

### 5. Generate SHAP Explanations

```bash
python explainability.py
```

### 6. Run Customer Churn Prediction

```bash
python predict.py
```

## Author

Developed as a Machine Learning project focusing on Customer Churn Prediction and Model Explainability.
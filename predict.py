
import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/churn_model.pkl")

# Sample customer data
customer = pd.DataFrame([{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 59.70
}])

# Feature engineering
customer["AverageMonthlySpend"] = (
    customer["TotalCharges"] / customer["tenure"].replace(0, 1)
)

customer["TenureGroup"] = pd.cut(
    customer["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["New", "Regular", "Loyal", "LongTerm"]
)

# Prediction
prediction = model.predict(customer)[0]
probability = model.predict_proba(customer)[0][1]

print("Customer Churn Prediction:")

if prediction == 1:
    print("Customer may Churn")
else:
    print("Customer may Not Churn")

print("Churn Probability:", round(probability * 100, 2), "%")

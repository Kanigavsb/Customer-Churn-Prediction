
import pandas as pd

# 1. Load Dataset
df = pd.read_csv("dataset/Telco-Customer-Churn.csv")

print("First 5 Records:")
print(df.head())

# 2. Dataset Overview
print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Information:")
df.info()

# 3. Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# 4. Duplicate Records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# 5. Churn Distribution
print("\nChurn Distribution:")
print(df["Churn"].value_counts())

# 6. Clean TotalCharges
print("\nEmpty TotalCharges:")
print(df["TotalCharges"].str.strip().eq("").sum())

total_charges = pd.to_numeric(
    df["TotalCharges"].str.strip(),
    errors="coerce"
)

print("\nInvalid TotalCharges:")
print(total_charges.isnull().sum())

df["TotalCharges"] = total_charges

print("\nMissing TotalCharges after conversion:")
print(df["TotalCharges"].isnull().sum())

df["TotalCharges"] = df["TotalCharges"].fillna(0)

print("\nTotalCharges Data Type:")
print(df["TotalCharges"].dtype)

print("\nFinal Missing Values:")
print(df.isnull().sum().sum())

# 7. Remove Unnecessary Column
df = df.drop("customerID", axis=1)

print("\nColumns after removing CustomerID:")
print(df.columns)

print("\nUpdated Dataset Shape:")
print(df.shape)

# 8. Feature Engineering
df["AverageMonthlySpend"] = (
    df["TotalCharges"] / df["tenure"].replace(0, 1)
)

df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["New", "Regular", "Loyal", "LongTerm"]
)

print("\nNew Features:")
print(df[["AverageMonthlySpend", "TenureGroup"]].head())

print("\nUpdated Dataset Shape:")
print(df.shape)

# 9. Separate Input Features and Target
X = df.drop("Churn", axis=1)
y = df["Churn"]

print("\nInput Features Shape:")
print(X.shape)

print("\nTarget Shape:")
print(y.shape)

# 10. Identify Categorical and Numerical Columns
categorical_columns = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

numerical_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

print("\nCategorical Columns:")
print(categorical_columns)

print("\nNumerical Columns:")
print(numerical_columns)

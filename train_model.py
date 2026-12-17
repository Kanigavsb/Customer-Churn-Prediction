
import pandas as pd
import os
import joblib
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif

from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load Dataset
df = pd.read_csv("dataset/Telco-Customer-Churn.csv")

print("Original Dataset Shape:", df.shape)

# 2. Clean TotalCharges
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].str.strip(),
    errors="coerce"
)

df["TotalCharges"] = df["TotalCharges"].fillna(0)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum().sum())

# 3. Remove Unnecessary Column
df = df.drop("customerID", axis=1)

# 4. Feature Engineering
df["AverageMonthlySpend"] = (
    df["TotalCharges"] / df["tenure"].replace(0, 1)
)

df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["New", "Regular", "Loyal", "LongTerm"]
)

print("\nDataset Shape After Feature Engineering:")
print(df.shape)

# 5. Separate Features and Target
X = df.drop("Churn", axis=1)
y = df["Churn"].map({"No": 0, "Yes": 1})

print("\nInput Features Shape:", X.shape)
print("Target Shape:", y.shape)

# 6. Identify Categorical and Numerical Columns
categorical_columns = X.select_dtypes(
    include=["str", "object", "category"]
).columns.tolist()

numerical_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

print("\nCategorical Columns:")
print(categorical_columns)

print("\nNumerical Columns:")
print(numerical_columns)

# 7. Split Training and Testing Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Features Shape:", X_train.shape)
print("Testing Features Shape:", X_test.shape)

# 8. Create Preprocessing Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        ),
        (
            "numerical",
            StandardScaler(),
            numerical_columns
        )
    ]
)

# 9. Create Complete Machine Learning Pipeline
model_pipeline = Pipeline([
    ("preprocessor", preprocessor),

    ("feature_selection", SelectKBest(
        score_func=f_classif,
        k=30
    )),

    ("classifier", RandomForestClassifier(
        random_state=42
    ))
])

# 10. Stratified K-Fold Cross Validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 11. Hyperparameter Grid
param_grid = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [None, 10],
    "classifier__min_samples_split": [2, 5],
    "classifier__min_samples_leaf": [1, 2]
}

# 12. GridSearchCV
grid_search = GridSearchCV(
    estimator=model_pipeline,
    param_grid=param_grid,
    cv=cv,
    scoring="f1",
    n_jobs=-1,
    verbose=1
)

# 13. Train Model
print("\nStarting GridSearchCV...")

grid_search.fit(X_train, y_train)

# 14. Get Best Model
best_model = grid_search.best_estimator_

print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest Cross Validation F1 Score:")
print(grid_search.best_score_)

# 15. Test Model
y_pred = best_model.predict(X_test)

print("\nTest Accuracy:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# 16. Save Best Model

os.makedirs("models", exist_ok=True)

joblib.dump(
    best_model,
    "models/churn_model.pkl"
)

print("\nModel Saved Successfully!")
print("Location: models/churn_model.pkl")
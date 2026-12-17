
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# Step 1: Load Dataset
print("Loading Dataset...")

df = pd.read_csv("dataset/Telco-Customer-Churn.csv")

# Step 2: Data Cleaning
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].str.strip(),
    errors="coerce"
).fillna(0)

df = df.drop("customerID", axis=1)

# Step 3: Feature Engineering
df["AverageMonthlySpend"] = (
    df["TotalCharges"] / df["tenure"].replace(0, 1)
)

df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["New", "Regular", "Loyal", "LongTerm"]
)

# Step 4: Prepare Features
X = df.drop("Churn", axis=1)

# Step 5: Load Trained Model
print("Loading Trained Model...")

model = joblib.load("models/churn_model.pkl")

preprocessor = model.named_steps["preprocessor"]
selector = model.named_steps["feature_selection"]
classifier = model.named_steps["classifier"]

# Step 6: Preprocessing
X_processed = preprocessor.transform(X)

X_selected = selector.transform(X_processed)

all_feature_names = preprocessor.get_feature_names_out()

selected_mask = selector.get_support()

selected_feature_names = all_feature_names[selected_mask]

X_selected_df = pd.DataFrame(
    X_selected,
    columns=selected_feature_names
)

# Step 7: SHAP Explainer
print("Calculating SHAP Values...")

explainer = shap.TreeExplainer(classifier)

shap_values = explainer.shap_values(X_selected_df)

# Step 8: Select Yes Churn Class
if isinstance(shap_values, list):
    shap_values = shap_values[1]

elif shap_values.ndim == 3:
    shap_values = shap_values[:, :, 1]

print("SHAP Values Shape:", shap_values.shape)

print("SHAP Analysis Completed!")

# Step 9: Global Feature Importance
print("\nGenerating Global Feature Importance...")

shap.summary_plot(
    shap_values,
    X_selected_df,
    show=False
)

plt.tight_layout()
plt.savefig("shap_summary.png", bbox_inches="tight")
plt.close()

# Step 10: Global Feature Importance Bar Plot
shap.summary_plot(
    shap_values,
    X_selected_df,
    plot_type="bar",
    show=False
)

plt.tight_layout()
plt.savefig("shap_feature_importance.png", bbox_inches="tight")
plt.close()

print("SHAP Global Plots Saved Successfully!")

# Step 11: Local SHAP Explanation
print("\nGenerating Local SHAP Explanation...")

customer_index = 0

expected_value = explainer.expected_value

if isinstance(expected_value, (list, tuple)):
    base_value = expected_value[1]
else:
    base_value = expected_value[1] if len(expected_value) > 1 else expected_value

shap_explanation = shap.Explanation(
    values=shap_values[customer_index],
    base_values=base_value,
    data=X_selected_df.iloc[customer_index].values,
    feature_names=selected_feature_names
)

shap.plots.waterfall(
    shap_explanation,
    show=False
)

plt.tight_layout()
plt.savefig(
    "shap_local_explanation.png",
    bbox_inches="tight"
)

plt.close()

print("Local SHAP Explanation Saved Successfully!")

print("\nAll SHAP Analysis Completed Successfully!")

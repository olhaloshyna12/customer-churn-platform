import os

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


# Create screenshots folder if it does not exist
os.makedirs("screenshots", exist_ok=True)


# Load the customer churn dataset
df = pd.read_csv("data/customer_churn.csv")


# Display dataset information
print("\nDATASET OVERVIEW")
print(df.head())

print("\nSHAPE")
print(df.shape)

print("\nCHURN RATE (%)")
print(round(df["churn"].mean() * 100, 2))

print("\nCONTRACT TYPES")
print(df["contract_type"].value_counts())

print("\nAVERAGE MONTHLY CHARGES")
print(round(df["monthly_charges"].mean(), 2))


# Churn distribution chart
plt.figure(figsize=(6, 4))

df["churn"].value_counts().sort_index().plot(kind="bar")

plt.title("Customer Churn Distribution")
plt.xlabel("Churn Status")
plt.ylabel("Number of Customers")
plt.xticks(
    ticks=[0, 1],
    labels=["Stayed", "Churned"],
    rotation=0,
)
plt.tight_layout()

plt.savefig(
    "screenshots/churn_distribution.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close()


# Contract type distribution chart
plt.figure(figsize=(7, 4))

df["contract_type"].value_counts().plot(kind="bar")

plt.title("Customers by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    "screenshots/contract_types.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close()


# Prepare data for feature importance analysis
X = df.drop(columns=["customer_id", "churn"])
y = df["churn"]

# Convert categorical columns into numeric dummy variables
X = pd.get_dummies(X, drop_first=True)


# Train Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
)

model.fit(X, y)


# Feature importance chart
feature_importance = pd.Series(
    model.feature_importances_,
    index=X.columns,
).sort_values(ascending=True)

plt.figure(figsize=(8, 5))

feature_importance.plot(kind="barh")

plt.title("Feature Importance for Customer Churn")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.tight_layout()

plt.savefig(
    "screenshots/feature_importance.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close()


print("\nCharts saved successfully:")
print("- screenshots/churn_distribution.png")
print("- screenshots/contract_types.png")
print("- screenshots/feature_importance.png")
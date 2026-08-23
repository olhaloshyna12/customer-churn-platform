import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load data
df = pd.read_csv("data/customer_churn.csv")

# Convert contract type to numbers
encoder = LabelEncoder()
df["contract_type"] = encoder.fit_transform(df["contract_type"])

# Features and target
X = df.drop(["customer_id", "churn"], axis=1)
y = df["churn"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", round(accuracy * 100, 2), "%")

# Save model
import os
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/churn_model.pkl")

print("Model saved successfully.")
import matplotlib.pyplot as plt

# Feature importance
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE")
print(feature_importance)

# Plot
plt.figure(figsize=(8, 5))

plt.bar(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.title("Customer Churn Drivers")
plt.xlabel("Features")
plt.ylabel("Importance")

plt.tight_layout()

plt.savefig(
    "screenshots/feature_importance.png"
)

plt.close()

print("\nFeature importance chart saved.")
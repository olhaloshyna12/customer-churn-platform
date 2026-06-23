import pandas as pd
import numpy as np

np.random.seed(42)

n = 5000

data = pd.DataFrame({
    "customer_id": range(1, n + 1),
    "tenure_months": np.random.randint(1, 72, n),
    "monthly_charges": np.random.uniform(20, 150, n).round(2),
    "support_tickets": np.random.randint(0, 10, n),
    "contract_type": np.random.choice(
        ["Month-to-Month", "One Year", "Two Year"],
        n,
        p=[0.6, 0.25, 0.15]
    )
})

# More realistic churn probability
risk_score = (
    (data["contract_type"] == "Month-to-Month").astype(int) * 0.35
    + (data["support_tickets"] / 10) * 0.30
    + (data["monthly_charges"] / 150) * 0.20
    + (data["tenure_months"] < 12).astype(int) * 0.25
)

# Add random noise so the model is not perfect
noise = np.random.normal(0, 0.12, n)
risk_score = risk_score + noise

data["churn"] = (risk_score > 0.55).astype(int)

data.to_csv("data/customer_churn.csv", index=False)

print("Realistic dataset created successfully!")
print(data.head())
print("\nChurn rate:", round(data["churn"].mean() * 100, 2), "%")
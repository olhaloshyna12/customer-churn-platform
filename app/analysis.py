import pandas as pd

# Load the customer churn dataset
df = pd.read_csv("data/customer_churn.csv")

# Show the first five rows
print("\nDATASET OVERVIEW")
print(df.head())

# Show number of rows and columns
print("\nSHAPE")
print(df.shape)

# Calculate churn rate
print("\nCHURN RATE (%)")
print(round(df["churn"].mean() * 100, 2))

# Count customers by contract type
print("\nCONTRACT TYPES")
print(df["contract_type"].value_counts())

# Show average monthly charge
print("\nAVERAGE MONTHLY CHARGES")
print(round(df["monthly_charges"].mean(), 2))
import matplotlib.pyplot as plt

# Churn distribution
df["churn"].value_counts().plot(kind="bar")

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")

plt.savefig("screenshots/churn_distribution.png")
plt.close()

# Contract type distribution
df["contract_type"].value_counts().plot(kind="bar")

plt.title("Customers by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")

plt.savefig("screenshots/contract_types.png")
plt.close()

print("\nCharts saved successfully.")
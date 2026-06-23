import streamlit as st
import pandas as pd
import joblib

# Load data and model
df = pd.read_csv("data/customer_churn.csv")
model = joblib.load("models/churn_model.pkl")

st.title("Customer Churn Analytics Dashboard")

# Business KPIs
total_customers = len(df)
churn_rate = round(df["churn"].mean() * 100, 2)
avg_revenue = round(df["monthly_charges"].mean(), 2)
revenue_at_risk = round(
    df[df["churn"] == 1]["monthly_charges"].sum(),
    2
)

# KPI cards
col1, col2 = st.columns(2)
col3, col4 = st.columns(2)

col1.metric("Total Customers", total_customers)
col2.metric("Churn Rate", f"{churn_rate}%")
col3.metric("Average Monthly Revenue", f"${avg_revenue}")
col4.metric("Revenue at Risk", f"${revenue_at_risk}")

st.divider()

# Data Preview
st.subheader("Customer Dataset")
st.dataframe(df.head(20))

# Charts
col1, col2 = st.columns(2)

with col1:
    st.subheader("Customers by Contract Type")
    st.bar_chart(df["contract_type"].value_counts())

with col2:
    st.subheader("Churn Distribution")
    st.bar_chart(df["churn"].value_counts())

st.divider()

# Prediction Tool
st.subheader("Customer Churn Risk Prediction")

tenure_months = st.slider("Tenure Months", 1, 72, 12)
monthly_charges = st.slider("Monthly Charges", 20.0, 150.0, 80.0)
support_tickets = st.slider("Support Tickets", 0, 9, 3)

contract_type = st.selectbox(
    "Contract Type",
    ["Month-to-Month", "One Year", "Two Year"]
)

contract_mapping = {
    "Month-to-Month": 0,
    "One Year": 1,
    "Two Year": 2
}

input_data = pd.DataFrame({
    "tenure_months": [tenure_months],
    "monthly_charges": [monthly_charges],
    "support_tickets": [support_tickets],
    "contract_type": [contract_mapping[contract_type]]
})

if st.button("Predict Churn Risk"):
    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.error("⚠️ High Risk of Churn")
    else:
        st.success("✅ Low Risk of Churn")
"""Customer Churn Intelligence Platform - interactive Streamlit dashboard.

Run locally with:  streamlit run app/dashboard.py
"""

import json

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import CONTRACT_MAPPING, CONTRACT_TYPES, FEATURE_COLUMNS
from config import DATA_PATH, FEATURE_IMPORTANCE_PATH, METRICS_PATH, MODEL_PATH

# --------------------------------------------------------------------------
# Page config + styling
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #f5f7fb; }

    .hero {
        background: linear-gradient(120deg, #4f46e5 0%, #7c3aed 55%, #ec4899 100%);
        padding: 2.2rem 2.5rem;
        border-radius: 18px;
        margin-bottom: 1.6rem;
        box-shadow: 0 10px 30px rgba(79, 70, 229, 0.25);
    }
    .hero h1 {
        color: white;
        font-size: 2.1rem;
        font-weight: 800;
        margin-bottom: 0.3rem;
    }
    .hero p {
        color: #e9e5ff;
        font-size: 1.02rem;
        margin: 0;
    }

    div[data-testid="stMetric"] {
        background: white;
        border-radius: 14px;
        padding: 1rem 1.2rem 0.8rem 1.2rem;
        box-shadow: 0 4px 14px rgba(30, 30, 60, 0.06);
        border: 1px solid #edeefb;
    }
    div[data-testid="stMetricLabel"] { font-weight: 600; color: #6b7280; }
    div[data-testid="stMetricValue"] {
        font-size: 1.65rem;
        white-space: nowrap;
        overflow: visible;
    }

    .risk-badge {
        display: inline-block;
        padding: 0.55rem 1.1rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 1.05rem;
    }
    .risk-high { background: #fee2e2; color: #b91c1c; }
    .risk-low { background: #d1fae5; color: #047857; }

    .insight-card {
        background: white;
        border-radius: 14px;
        padding: 1rem 1.3rem;
        border: 1px solid #edeefb;
        box-shadow: 0 4px 14px rgba(30, 30, 60, 0.05);
        margin-bottom: 0.7rem;
    }

    section[data-testid="stSidebar"] { background-color: #ffffff; }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Cached data / model loading
# --------------------------------------------------------------------------
@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    if not METRICS_PATH.exists():
        return None
    with open(METRICS_PATH) as f:
        return json.load(f)


@st.cache_data
def load_feature_importance():
    if not FEATURE_IMPORTANCE_PATH.exists():
        return None
    return pd.read_csv(FEATURE_IMPORTANCE_PATH)


try:
    df = load_data()
except FileNotFoundError:
    st.error(
        "Dataset not found at `data/customer_churn.csv`. "
        "Run `python data/generate_data.py` first."
    )
    st.stop()

try:
    model = load_model()
except FileNotFoundError:
    st.error(
        "No trained model found at `models/churn_model.pkl`. "
        "Run `python app/churn_model.py` first to train and save it."
    )
    st.stop()

metrics = load_metrics()
feature_importance = load_feature_importance()

# --------------------------------------------------------------------------
# Hero header
# --------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>📉 Customer Churn Intelligence Platform</h1>
        <p>Predict churn risk, understand its drivers, and spot revenue at risk before it walks out the door.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Sidebar filters
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("🔧 Filters")
    selected_contracts = st.multiselect(
        "Contract type", CONTRACT_TYPES, default=CONTRACT_TYPES
    )
    tenure_range = st.slider("Tenure (months)", 1, 72, (1, 72))
    charges_range = st.slider(
        "Monthly charges ($)",
        float(df["monthly_charges"].min()),
        float(df["monthly_charges"].max()),
        (float(df["monthly_charges"].min()), float(df["monthly_charges"].max())),
    )

    st.divider()
    with st.expander("ℹ️ About this project"):
        st.write(
            "Machine learning platform that predicts customer churn risk "
            "from tenure, billing, support activity, and contract type, "
            "built with scikit-learn and Streamlit."
        )
        if metrics:
            st.caption(
                f"Model accuracy: **{metrics['accuracy'] * 100:.1f}%** · "
                f"ROC-AUC: **{metrics['roc_auc']:.3f}**"
            )
        st.caption("Author: Olha Aloshyna")

if not selected_contracts:
    selected_contracts = CONTRACT_TYPES

filtered_df = df[
    df["contract_type"].isin(selected_contracts)
    & df["tenure_months"].between(*tenure_range)
    & df["monthly_charges"].between(*charges_range)
]

# --------------------------------------------------------------------------
# KPI row
# --------------------------------------------------------------------------
total_customers = len(filtered_df)
churn_rate = round(filtered_df["churn"].mean() * 100, 2) if total_customers else 0.0
avg_revenue = round(filtered_df["monthly_charges"].mean(), 2) if total_customers else 0.0
revenue_at_risk = round(
    filtered_df.loc[filtered_df["churn"] == 1, "monthly_charges"].sum(), 2
)

def format_compact_currency(value: float) -> str:
    if value >= 1_000_000:
        return f"${value / 1_000_000:.2f}M"
    if value >= 10_000:
        return f"${value / 1_000:.1f}K"
    return f"${value:,.2f}"


kpi_cols = st.columns(5)
kpi_cols[0].metric("Total Customers", f"{total_customers:,}")
kpi_cols[1].metric("Churn Rate", f"{churn_rate}%")
kpi_cols[2].metric("Avg Monthly Revenue", format_compact_currency(avg_revenue))
kpi_cols[3].metric("Monthly Revenue at Risk", format_compact_currency(revenue_at_risk))
kpi_cols[4].metric(
    "Model Accuracy", f"{metrics['accuracy'] * 100:.1f}%" if metrics else "N/A"
)

st.write("")

# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------
tab_overview, tab_explorer, tab_predict, tab_model = st.tabs(
    ["📊 Overview", "🔍 Customer Explorer", "🎯 Churn Predictor", "🧠 Model Insights"]
)

with tab_overview:
    if total_customers == 0:
        st.warning("No customers match the current filters. Try widening them in the sidebar.")
    else:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Churn Distribution")
            churn_counts = (
                filtered_df["churn"]
                .map({0: "Stayed", 1: "Churned"})
                .value_counts()
                .reset_index()
            )
            churn_counts.columns = ["Status", "Customers"]
            fig = px.pie(
                churn_counts,
                names="Status",
                values="Customers",
                hole=0.55,
                color="Status",
                color_discrete_map={"Stayed": "#6366f1", "Churned": "#ec4899"},
            )
            fig.update_layout(margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Customers by Contract Type")
            contract_counts = filtered_df["contract_type"].value_counts().reset_index()
            contract_counts.columns = ["Contract Type", "Customers"]
            fig = px.bar(
                contract_counts,
                x="Contract Type",
                y="Customers",
                color="Contract Type",
                color_discrete_sequence=px.colors.sequential.Purp,
            )
            fig.update_layout(showlegend=False, margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig, use_container_width=True)

        col3, col4 = st.columns(2)

        with col3:
            st.subheader("Tenure Distribution by Churn")
            fig = px.histogram(
                filtered_df,
                x="tenure_months",
                color=filtered_df["churn"].map({0: "Stayed", 1: "Churned"}),
                barmode="overlay",
                nbins=30,
                color_discrete_map={"Stayed": "#6366f1", "Churned": "#ec4899"},
                labels={"tenure_months": "Tenure (months)", "color": "Status"},
            )
            fig.update_layout(margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig, use_container_width=True)

        with col4:
            st.subheader("Monthly Charges by Churn")
            fig = px.box(
                filtered_df,
                x=filtered_df["churn"].map({0: "Stayed", 1: "Churned"}),
                y="monthly_charges",
                color=filtered_df["churn"].map({0: "Stayed", 1: "Churned"}),
                color_discrete_map={"Stayed": "#6366f1", "Churned": "#ec4899"},
                labels={"x": "Status", "monthly_charges": "Monthly Charges ($)"},
            )
            fig.update_layout(showlegend=False, margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig, use_container_width=True)

with tab_explorer:
    st.subheader("Customer Dataset")
    search_id = st.text_input("Search by Customer ID")
    table_df = filtered_df.copy()
    if search_id.strip():
        table_df = table_df[
            table_df["customer_id"].astype(str).str.contains(search_id.strip())
        ]
    st.dataframe(table_df, use_container_width=True, height=420)
    st.caption(f"Showing {len(table_df):,} of {len(df):,} total customers.")
    st.download_button(
        "⬇️ Download filtered data as CSV",
        data=table_df.to_csv(index=False).encode("utf-8"),
        file_name="filtered_customers.csv",
        mime="text/csv",
    )

with tab_predict:
    st.subheader("Predict Churn Risk for a Customer")

    with st.form("prediction_form"):
        c1, c2 = st.columns(2)
        with c1:
            tenure_months = st.slider("Tenure (months)", 1, 72, 12)
            monthly_charges = st.slider("Monthly Charges ($)", 20.0, 150.0, 80.0)
        with c2:
            support_tickets = st.slider("Support Tickets (last 12 months)", 0, 9, 3)
            contract_type = st.selectbox("Contract Type", CONTRACT_TYPES)
        submitted = st.form_submit_button("Predict Churn Risk", use_container_width=True)

    if submitted:
        input_data = pd.DataFrame(
            {
                "tenure_months": [tenure_months],
                "monthly_charges": [monthly_charges],
                "support_tickets": [support_tickets],
                "contract_type": [CONTRACT_MAPPING[contract_type]],
            }
        )[FEATURE_COLUMNS]

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        res_col1, res_col2 = st.columns([1, 1.4])

        with res_col1:
            if prediction == 1:
                st.markdown(
                    '<span class="risk-badge risk-high">⚠️ High Risk of Churn</span>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<span class="risk-badge risk-low">✅ Low Risk of Churn</span>',
                    unsafe_allow_html=True,
                )
            st.write("")
            st.metric("Churn Probability", f"{probability * 100:.1f}%")

            st.markdown("**Recommended actions**")
            actions = []
            if contract_type == "Month-to-Month":
                actions.append("Offer an incentive to switch to a 1- or 2-year contract.")
            if support_tickets >= 5:
                actions.append("Escalate to a support specialist for proactive outreach.")
            if tenure_months < 12:
                actions.append("Enroll in an early-tenure loyalty / onboarding program.")
            if monthly_charges > 100:
                actions.append("Review pricing plan fit or offer a loyalty discount.")
            if not actions:
                actions.append("No red flags detected — maintain standard engagement.")
            for action in actions:
                st.write(f"- {action}")

        with res_col2:
            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=probability * 100,
                    number={"suffix": "%"},
                    title={"text": "Churn Risk Score"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#4f46e5"},
                        "steps": [
                            {"range": [0, 40], "color": "#d1fae5"},
                            {"range": [40, 70], "color": "#fef3c7"},
                            {"range": [70, 100], "color": "#fee2e2"},
                        ],
                    },
                )
            )
            gauge.update_layout(height=300, margin=dict(t=40, b=10, l=20, r=20))
            st.plotly_chart(gauge, use_container_width=True)

with tab_model:
    st.subheader("Model Performance")
    if metrics:
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Accuracy", f"{metrics['accuracy'] * 100:.1f}%")
        m2.metric("Precision", f"{metrics['precision'] * 100:.1f}%")
        m3.metric("Recall", f"{metrics['recall'] * 100:.1f}%")
        m4.metric("F1 Score", f"{metrics['f1_score'] * 100:.1f}%")
        m5.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
        st.caption(
            f"Evaluated on {metrics['n_test']} held-out customers "
            f"(trained on {metrics['n_train']})."
        )
    else:
        st.info("No metrics found. Run `python app/churn_model.py` to train the model.")

    st.divider()
    st.subheader("What Drives Churn?")
    if feature_importance is not None:
        fi = feature_importance.sort_values("importance", ascending=True)
        fig = px.bar(
            fi,
            x="importance",
            y="feature",
            orientation="h",
            color="importance",
            color_continuous_scale="Purples",
        )
        fig.update_layout(
            showlegend=False,
            coloraxis_showscale=False,
            margin=dict(t=10, b=10, l=10, r=10),
            xaxis_title="Importance Score",
            yaxis_title="Feature",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No feature importance data found. Run `python app/churn_model.py` first.")

    st.caption("Model: Random Forest Classifier (scikit-learn)")

st.divider()
st.caption("Built by Olha Aloshyna · Python · scikit-learn · Streamlit · Plotly")

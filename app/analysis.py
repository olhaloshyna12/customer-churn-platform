"""Standalone exploratory data analysis script.

Prints dataset summary stats and regenerates the static PNG charts in
screenshots/. Model training lives in churn_model.py - this script only
reads the already-trained model's feature importances (via
models/feature_importance.csv) so figures stay consistent with the
model actually shipped in the dashboard.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

from config import DATA_PATH, FEATURE_IMPORTANCE_PATH

SCREENSHOTS_DIR = "screenshots"


def main() -> None:
    os.makedirs(SCREENSHOTS_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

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
    plt.xticks(ticks=[0, 1], labels=["Stayed", "Churned"], rotation=0)
    plt.tight_layout()
    plt.savefig(f"{SCREENSHOTS_DIR}/churn_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Contract type distribution chart
    plt.figure(figsize=(7, 4))
    df["contract_type"].value_counts().plot(kind="bar")
    plt.title("Customers by Contract Type")
    plt.xlabel("Contract Type")
    plt.ylabel("Number of Customers")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(f"{SCREENSHOTS_DIR}/contract_types.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Feature importance chart (reuses the trained model's importances,
    # so this figure always matches what the dashboard predicts with)
    if FEATURE_IMPORTANCE_PATH.exists():
        importance_df = pd.read_csv(FEATURE_IMPORTANCE_PATH).sort_values(
            "importance", ascending=True
        )
        plt.figure(figsize=(8, 5))
        plt.barh(importance_df["feature"], importance_df["importance"])
        plt.title("Feature Importance for Customer Churn")
        plt.xlabel("Importance Score")
        plt.ylabel("Feature")
        plt.tight_layout()
        plt.savefig(f"{SCREENSHOTS_DIR}/feature_importance.png", dpi=300, bbox_inches="tight")
        plt.close()
    else:
        print(
            "\nSkipped feature importance chart: run churn_model.py first "
            "to generate models/feature_importance.csv"
        )

    print("\nCharts saved successfully to", SCREENSHOTS_DIR)


if __name__ == "__main__":
    main()

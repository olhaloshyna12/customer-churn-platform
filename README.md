# 📉 Customer Churn Intelligence Platform

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=olhaloshyna12/customer-churn-platform&branch=main&mainModule=app/dashboard.py)

An end-to-end machine learning platform that predicts customer churn, quantifies the
revenue at risk, and gives business users an interactive dashboard to explore drivers
of churn and score individual customers in real time.

## Live Demo

Click the **"Open in Streamlit"** badge above to deploy your own live copy in a couple
of clicks — no terminal required. See [Deployment](#deployment-no-terminal-required)
below for the full walkthrough. Once deployed, replace this line with your app's URL,
e.g. `https://customer-churn-platform.streamlit.app`.

## Features

* 🎯 Real-time churn risk prediction with probability score and a visual risk gauge
* 💡 Actionable, rule-based retention recommendations per prediction
* 📊 Interactive Plotly charts: churn distribution, contract mix, tenure and billing patterns
* 🔍 Filterable/searchable customer explorer with CSV export
* 🧠 Model insights tab: accuracy, precision, recall, F1, ROC-AUC, and feature importance
* 🧭 Sidebar filters (contract type, tenure, monthly charges) that drive every KPI and chart
* ⚡ Cached data/model loading for a fast, responsive UI

## Screenshots

### Dashboard Overview
![Dashboard overview](screenshots/dashboard_overview.png)

### Churn Distribution
![Churn distribution](screenshots/churn_distribution.png)

### Contract Types
![Contract types](screenshots/contract_types.png)

### Feature Importance
![Feature importance](screenshots/feature_importance.png)

### High-Risk Customer Prediction
![High risk prediction](screenshots/high_risk_prediction.png)

### Low-Risk Customer Prediction
![Low risk prediction](screenshots/low_risk_prediction.png)

## Technologies Used

* Python
* Pandas / NumPy
* Scikit-learn (Random Forest Classifier)
* Streamlit
* Plotly
* Matplotlib

## Project Structure

```
customer-churn-platform/
├── app/
│   ├── config.py         # shared constants (paths, feature/contract-type encoding)
│   ├── churn_model.py     # trains the model, saves it + metrics + feature importance
│   ├── analysis.py        # standalone EDA script, regenerates static PNG charts
│   └── dashboard.py        # the Streamlit app
├── data/
│   ├── generate_data.py    # synthetic dataset generator
│   └── customer_churn.csv
├── models/
│   ├── churn_model.pkl
│   ├── metrics.json
│   └── feature_importance.csv
├── screenshots/
├── requirements.txt
└── .streamlit/config.toml  # dashboard theme
```

## Model Performance

The Random Forest classifier is evaluated on a held-out 20% test split
(stratified by churn) each time it's trained. Latest run:

| Metric    | Score |
|-----------|-------|
| Accuracy  | 84.0% |
| Precision | 78.9% |
| Recall    | 86.5% |
| F1 Score  | 82.5% |
| ROC-AUC   | 0.931 |

Top churn driver: **contract type** (month-to-month customers churn far more than
annual/biennial ones), followed by support ticket volume, tenure, and monthly charges.

## Running Locally

```bash
git clone https://github.com/olhaloshyna12/customer-churn-platform.git
cd customer-churn-platform
pip install -r requirements.txt

python data/generate_data.py   # generate the synthetic dataset
python app/churn_model.py      # train the model + save metrics/feature importance
streamlit run app/dashboard.py # launch the dashboard at http://localhost:8501
```

## Deployment (no terminal required)

This app deploys to **[Streamlit Community Cloud](https://streamlit.io/cloud)** for
free, directly from this GitHub repository — no server, Docker, or terminal needed
once it's live:

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **"New app"**, choose this repository and branch, and set the main file
   path to `app/dashboard.py` (or just click the **"Open in Streamlit"** badge at
   the top of this README, which pre-fills all of that for you).
3. Click **Deploy**. Streamlit Cloud installs `requirements.txt` and starts the app
   automatically — you'll get a public `https://<your-app>.streamlit.app` URL.
4. Any future `git push` to the deployed branch automatically redeploys the app.

The repo already includes everything the platform needs: pinned `requirements.txt`,
a committed trained model (`models/churn_model.pkl`), and a `.streamlit/config.toml`
theme — so the first deploy just works with no extra configuration.

## Results

The model analyses customer tenure, billing, support activity, and contract type to
predict churn likelihood. The dashboard turns those predictions into a self-service
tool: business users can filter the customer base, see revenue at risk in real time,
score any individual customer, and get a starting point for retention action —
without touching a line of code.

## Author

Olha Aloshyna

## References

Pedregosa, F. et al. (2011) 'Scikit-learn: Machine Learning in Python', Journal of Machine Learning Research, 12, pp. 2825–2830.

McKinney, W. (2022) Python for Data Analysis. 3rd edn. Sebastopol, CA: O'Reilly Media.

Hunter, J.D. (2007) 'Matplotlib: A 2D graphics environment', Computing in Science & Engineering, 9(3), pp. 90–95.

The Streamlit Team (2025) Streamlit Documentation. Available at: https://docs.streamlit.io (Accessed: 23 June 2026).

Pandas Development Team (2025) Pandas Documentation. Available at: https://pandas.pydata.org/docs/ (Accessed: 23 June 2026).

Plotly Technologies Inc. (2025) Plotly Python Open Source Graphing Library. Available at: https://plotly.com/python/ (Accessed: 8 September 2026).

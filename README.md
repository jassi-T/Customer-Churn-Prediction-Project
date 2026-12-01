# Customer Churn Prediction Dashboard

A Streamlit web app that trains a Random Forest classifier to predict customer churn.

## Features
- Included sample customer dataset (`customer_churn.csv`)
- Upload your own CSV file
- Data cleaning and preprocessing
- Random Forest model with out-of-bag (OOB) score
- Accuracy, confusion matrix, classification report, and feature importance
- Interactive single-customer churn prediction

## Required CSV columns
Your CSV must contain these columns:

| Column | Description |
|---|---|
| `age` | Customer age |
| `tenure_months` | Number of months as a customer |
| `contract` | `month-to-month`, `one-year`, or `two-year` |
| `monthly_charges` | Monthly bill; values may include the ₹ symbol |
| `support_calls` | Number of support calls |
| `internet_type` | `fiber`, `DSL`, or `cable` |
| `churn` | Target label: `Yes` or `No` |

The included CSV is synthetic demonstration data, not real customer records.

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this project folder.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the app:

   ```bash
   streamlit run streamlit_app.py
   ```

## Deploy from GitHub with Streamlit Community Cloud
1. Create a new public GitHub repository, for example `customer-churn-prediction`.
2. Upload all files in this folder to the repository root.
3. Open [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with GitHub.
4. Choose **Create app**, select your repository and branch.
5. Set the main file path to `streamlit_app.py`.
6. Click **Deploy**.

## Project structure

```text
customer-churn-prediction/
├── streamlit_app.py
├── customer_churn.csv
├── requirements.txt
├── README.md
└── .gitignore
```

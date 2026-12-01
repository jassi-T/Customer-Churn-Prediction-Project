# Customer Churn Prediction using Random Forest

## Project Description

This project builds a machine learning model to predict whether a customer
will **Stay (No)** or **Leave (Yes)**. It uses a Random Forest Classifier
with a customer churn dataset.

The notebook demonstrates the complete workflow, including data
exploration, cleaning, preprocessing, feature encoding, model training,
evaluation, feature importance analysis, and prediction for a new customer.

## Project Workflow

1. Load the customer churn dataset using Pandas.
2. Explore the dataset's shape, data types, missing values, duplicates,
   and value distributions.
3. Clean the data:
   - Remove duplicate rows.
   - Remove the rupee symbol and convert monthly charges to numeric format.
   - Treat ages above 100 as invalid values.
   - Fill missing age and tenure values using their median values.
   - Standardize contract, internet type, and churn labels.
4. Encode contract type:
   - Month-to-month = `0`
   - One year = `1`
   - Two year = `2`
5. Convert internet type into numerical dummy features using one-hot encoding.
6. Compare average customer details by churn status.
7. Examine churn counts across contract and internet types.
8. Split the data into training and testing sets (80:20), using stratification.
9. Train a Random Forest classifier with 100 decision trees and out-of-bag
   evaluation enabled.
10. Evaluate the model, inspect feature importance, and predict churn for
    a new customer.

## Features Used

The model uses these eight input features:

| Feature | Description |
| --- | --- |
| `age` | Customer's age |
| `tenure_months` | Number of months the customer has stayed |
| `contract` | Contract type (Month-to-month = 0, One year = 1, Two year = 2) |
| `monthly_charges` | Customer's monthly charges |
| `support_calls` | Number of customer support calls |
| `internet_type_cable` | 1 if Cable internet, otherwise 0 |
| `internet_type_dsl` | 1 if DSL internet, otherwise 0 |
| `internet_type_fiber` | 1 if Fiber internet, otherwise 0 |

**Target:** `churn` (`Yes` = customer leaves, `No` = customer stays)

## Model

- Algorithm: Random Forest Classifier
- Classifier: `sklearn.ensemble.RandomForestClassifier`
- Number of trees (`n_estimators`): `100`
- Out-of-bag score: Enabled (`oob_score=True`)
- Train/test split: 80% / 20%
- Random state: `42`
- Stratification: Enabled

## Results

The notebook's recorded evaluation results are:

| Metric | Result |
| --- | ---: |
| Training accuracy | 100% |
| Testing accuracy | 85% |
| Out-of-bag (OOB) score | 80.8% |

### Confusion Matrix

| Actual \\ Predicted | No | Yes |
| --- | ---: | ---: |
| No | 26 | 3 |
| Yes | 6 | 25 |

The test set contains 60 records. These results are from the dataset and
notebook run included in this project; performance on other data may differ.
The difference between training and testing accuracy may indicate overfitting.

### Feature Importance

The notebook's recorded feature importance values are:

| Feature | Importance |
| --- | ---: |
| `support_calls` | 0.250 |
| `tenure_months` | 0.196 |
| `monthly_charges` | 0.180 |
| `contract` | 0.171 |
| `age` | 0.150 |
| `internet_type_fiber` | 0.023 |
| `internet_type_dsl` | 0.019 |
| `internet_type_cable` | 0.011 |

## Example Prediction

The notebook tests a sample customer with the following details:

- Age: `28`
- Tenure: `3` months
- Contract: `0` (Month-to-month)
- Monthly charges: `1200`
- Support calls: `4`
- Internet type: Fiber

**Recorded prediction:** `Yes` (the customer is predicted to leave).

**Predicted probabilities:**
- Stay (`No`): `6%`
- Leave (`Yes`): `94%`

## Requirements

Install the required Python libraries:

```bash
pip install pandas scikit-learn jupyter
```

## How to Run

1. Download or clone this repository.
2. Keep `random(3).ipynb` and `customer_churn.csv` in the same folder.
3. Install the required libraries.
4. Open Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

5. Open `random(3).ipynb` and run the cells from top to bottom.

## Dataset

The notebook loads a CSV file named `customer_churn.csv`:

```python
df = pd.read_csv("customer_churn.csv")
```

Make sure this file is included in the repository or update the path in
the notebook. The notebook uses these original columns:

`age`, `tenure_months`, `contract`, `internet_type`, `monthly_charges`,
`support_calls`, and `churn`.

## Project Structure

```text
customer-churn-prediction/
├── random(3).ipynb
├── customer_churn.csv
└── README.md
```

## Limitations

- The model's performance depends on the quality and representativeness
  of the dataset.
- The training accuracy is higher than the testing accuracy, which may
  indicate overfitting.
- The notebook's internet-type cleaning does not fully standardize the
  value `Fibre`; ensure category labels are consistently cleaned before
  using the model with other datasets.
- The recorded test accuracy is not a guarantee of real-world customer
  behaviour.
- This is an educational machine learning project, not a production
  customer-retention system.

## Live Demo

https://customer-churn-prediction-project-24b6pvnqzaknqmeydwchj5.streamlit.app/

## Author

Harpreet Singh



import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊", layout="wide")

st.title("📊 Customer Churn Prediction Dashboard")
st.caption("Random Forest model • Customer analytics • Churn risk prediction")

REQUIRED = ["age", "tenure_months", "contract", "monthly_charges", "support_calls", "internet_type", "churn"]

@st.cache_data
def load_demo_data():
    return pd.read_csv("customer_churn.csv")

def prepare_data(raw):
    df = raw.copy()
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    df = df.drop_duplicates()
    df["monthly_charges"] = (
        df["monthly_charges"].astype(str)
        .str.replace("₹", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["monthly_charges"] = pd.to_numeric(df["monthly_charges"], errors="coerce")

    for col in ["age", "tenure_months", "support_calls"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.loc[df["age"] > 100, "age"] = np.nan
    for col in ["age", "tenure_months", "monthly_charges", "support_calls"]:
        df[col] = df[col].fillna(df[col].median())

    contract_map = {
        "month to month": "month-to-month",
        "month-to-month": "month-to-month",
        "one year": "one-year",
        "one-year": "one-year",
        "two year": "two-year",
        "two-year": "two-year"
    }
    df["contract"] = df["contract"].astype(str).str.strip().str.lower().map(contract_map)
    if df["contract"].isna().any():
        raise ValueError("Contract values must be Month-to-month, One-year, or Two-year.")

    df["internet_type"] = df["internet_type"].astype(str).str.strip().str.lower()
    df["internet_type"] = df["internet_type"].replace({"fibre": "fiber"})
    df["churn"] = df["churn"].astype(str).str.strip().str.capitalize()
    df = df[df["churn"].isin(["Yes", "No"])].copy()
    if df.empty or df["churn"].nunique() < 2:
        raise ValueError("The churn column must contain both Yes and No records.")

    df["contract"] = df["contract"].map({"month-to-month": 0, "one-year": 1, "two-year": 2})
    df = pd.get_dummies(df, columns=["internet_type"], dtype=int)
    return df

def build_model(raw):
    df = prepare_data(raw)
    x = df.drop(columns="churn")
    y = df["churn"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=200, max_features="sqrt", oob_score=True,
        random_state=42, class_weight="balanced"
    )
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    return model, x, x_train, x_test, y_train, y_test, pred

with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Upload customer churn CSV", type=["csv"])
    st.info("Required columns: age, tenure_months, contract, monthly_charges, support_calls, internet_type, churn")
    st.caption("No file uploaded? The included sample dataset will be used.")

try:
    raw = pd.read_csv(uploaded) if uploaded is not None else load_demo_data()
    model, x, x_train, x_test, y_train, y_test, y_pred = build_model(raw)

    st.success(f"Model trained successfully using {'uploaded' if uploaded is not None else 'sample'} data.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total customers", f"{len(raw):,}")
    c2.metric("Test accuracy", f"{accuracy_score(y_test, y_pred):.1%}")
    c3.metric("OOB score", f"{model.oob_score_:.1%}")
    c4.metric("Churn rate", f"{(prepare_data(raw)['churn'] == 'Yes').mean():.1%}")

    tab1, tab2, tab3 = st.tabs(["📈 Overview", "🧠 Model performance", "🔮 Predict a customer"])

    with tab1:
        st.subheader("Dataset preview")
        st.dataframe(raw.head(10), use_container_width=True)
        cleaned = prepare_data(raw)
        a, b = st.columns(2)
        with a:
            st.subheader("Churn distribution")
            counts = cleaned["churn"].value_counts()
            fig, ax = plt.subplots()
            ax.bar(counts.index, counts.values)
            ax.set_ylabel("Customers")
            st.pyplot(fig)
            plt.close(fig)
        with b:
            st.subheader("Average customer metrics by churn")
            summary = cleaned.groupby("churn")[["tenure_months", "monthly_charges", "support_calls", "age"]].mean().round(1)
            st.dataframe(summary, use_container_width=True)

    with tab2:
        st.subheader("Evaluation on held-out test data")
        m1, m2 = st.columns(2)
        with m1:
            st.write("**Confusion matrix**")
            cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
            st.dataframe(pd.DataFrame(cm, index=model.classes_, columns=model.classes_), use_container_width=True)
        with m2:
            st.write("**Classification report**")
            report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)
        st.subheader("Feature importance")
        importance = pd.Series(model.feature_importances_, index=x.columns).sort_values()
        fig, ax = plt.subplots()
        importance.plot(kind="barh", ax=ax)
        ax.set_xlabel("Importance")
        st.pyplot(fig)
        plt.close(fig)

    with tab3:
        st.subheader("Enter customer details")
        p1, p2, p3 = st.columns(3)
        with p1:
            age = st.number_input("Age", min_value=18, max_value=100, value=28)
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, value=3)
            contract = st.selectbox("Contract", ["Month-to-month", "One-year", "Two-year"])
        with p2:
            charges = st.number_input("Monthly charges (₹)", min_value=0.0, value=1200.0, step=50.0)
            calls = st.number_input("Support calls", min_value=0, max_value=30, value=4)
            internet = st.selectbox("Internet type", ["fiber", "DSL", "cable"])
        with p3:
            st.write(" ")
            st.write(" ")
            predict = st.button("Predict churn risk", type="primary", use_container_width=True)

        if predict:
            contract_value = {"Month-to-month": 0, "One-year": 1, "Two-year": 2}[contract]
            customer = pd.DataFrame([{
                "age": age,
                "tenure_months": tenure,
                "contract": contract_value,
                "monthly_charges": charges,
                "support_calls": calls,
                "internet_type_cable": int(internet == "cable"),
                "internet_type_dsl": int(internet == "dsl"),
                "internet_type_fiber": int(internet == "fiber")
            }])
            customer = customer.reindex(columns=x.columns, fill_value=0)
            prediction = model.predict(customer)[0]
            probabilities = model.predict_proba(customer)[0]
            yes_index = list(model.classes_).index("Yes")
            risk = probabilities[yes_index]
            if prediction == "Yes":
                st.error(f"⚠️ Model prediction: Likely to churn — estimated risk {risk:.1%}")
            else:
                st.success(f"✅ Model prediction: Likely to stay — estimated churn risk {risk:.1%}")
            st.progress(float(risk))
            st.caption("Probability is a model estimate, not a guarantee.")

except Exception as e:
    st.error(f"Could not process the dataset: {e}")
    st.markdown("Check that your CSV includes all seven required columns and both churn labels (Yes and No).")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Prediction Dashboard")
st.caption("Random Forest Classifier | Customer Analytics | Churn Risk Prediction")

DATA_FILE = "customer_churn_new_data.csv"


@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE)


def prepare_data(raw):
    df = raw.copy()

    required = [
        "age", "tenure_months", "contract", "monthly_charges",
        "support_calls", "internet_type", "churn"
    ]

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError("Dataset is missing columns: " + ", ".join(missing))

    df = df.drop_duplicates().copy()

    if "customer_id" in df.columns:
        df = df.drop(columns=["customer_id"])

    numeric_columns = [
        "age", "tenure_months", "monthly_charges", "support_calls"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column].astype(str).str.replace("₹", "", regex=False).str.replace(",", "", regex=False),
            errors="coerce"
        )

        df[column] = df[column].fillna(df[column].median())

    df["contract"] = df["contract"].astype(str).str.strip().str.lower()

    contract_map = {
        "month-to-month": 0,
        "month to month": 0,
        "one-year": 1,
        "one year": 1,
        "two-year": 2,
        "two year": 2
    }

    df["contract"] = df["contract"].map(contract_map)

    if df["contract"].isna().any():
        raise ValueError("Invalid contract values.")

    df["internet_type"] = (
        df["internet_type"].astype(str).str.strip().str.lower()
        .replace({"fibre": "fiber"})
    )

    df["churn"] = df["churn"].astype(str).str.strip().str.capitalize()

    df = df[df["churn"].isin(["Yes", "No"])].copy()

    if df.empty or df["churn"].nunique() < 2:
        raise ValueError("The churn column must contain both Yes and No.")

    df = pd.get_dummies(df, columns=["internet_type"], dtype=int)

    return df


@st.cache_resource
def train_model(data):

    clean = prepare_data(data)

    X = clean.drop(columns="churn")
    y = clean["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        oob_score=True,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    return model, X, X_test, y_test, predictions, clean


try:

    raw_data = load_data()

    model, X, X_test, y_test, predictions, clean_data = train_model(raw_data)

    st.success("Default customer churn dataset loaded and model trained successfully.")

    total = len(clean_data)

    churn_rate = (clean_data["churn"] == "Yes").mean()

    accuracy = accuracy_score(y_test, predictions)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", f"{total:,}")
    col2.metric("Model Accuracy", f"{accuracy:.1%}")
    col3.metric("OOB Score", f"{model.oob_score_:.1%}")
    col4.metric("Churn Rate", f"{churn_rate:.1%}")

    overview_tab, performance_tab, prediction_tab = st.tabs([
        "📈 Overview",
        "🧠 Model Performance",
        "🔮 Predict Customer"
    ])

    with overview_tab:

        st.subheader("Dataset Preview")

        st.dataframe(raw_data.head(10), use_container_width=True)

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:

            st.subheader("Customer Churn Distribution")

            churn_counts = clean_data["churn"].value_counts().reindex(
                ["No", "Yes"], fill_value=0
            )

            fig, ax = plt.subplots()

            ax.bar(churn_counts.index, churn_counts.values)

            ax.set_xlabel("Churn")
            ax.set_ylabel("Number of Customers")

            st.pyplot(fig)

            plt.close(fig)

        with chart_col2:

            st.subheader("Average Customer Metrics")

            summary = clean_data.groupby("churn")[
                ["age", "tenure_months", "monthly_charges", "support_calls"]
            ].mean().round(2)

            st.dataframe(summary, use_container_width=True)

    with performance_tab:

        st.subheader("Model Evaluation")

        left, right = st.columns(2)

        with left:

            st.write("**Confusion Matrix**")

            matrix = confusion_matrix(
                y_test,
                predictions,
                labels=model.classes_
            )

            st.dataframe(
                pd.DataFrame(
                    matrix,
                    index=model.classes_,
                    columns=model.classes_
                ),
                use_container_width=True
            )

        with right:

            st.write("**Classification Report**")

            report = classification_report(
                y_test,
                predictions,
                output_dict=True,
                zero_division=0
            )

            st.dataframe(
                pd.DataFrame(report).transpose().round(3),
                use_container_width=True
            )

        st.subheader("Feature Importance")

        importance = pd.Series(
            model.feature_importances_,
            index=X.columns
        ).sort_values()

        fig, ax = plt.subplots()

        importance.plot(kind="barh", ax=ax)

        ax.set_xlabel("Importance")

        st.pyplot(fig)

        plt.close(fig)

    with prediction_tab:

        st.subheader("Enter Customer Details")

        input_col1, input_col2, input_col3 = st.columns(3)

        with input_col1:

            customer_age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=30
            )

            tenure = st.number_input(
                "Tenure (months)",
                min_value=0,
                max_value=120,
                value=12
            )

            contract_label = st.selectbox(
                "Contract Type",
                ["month-to-month", "one-year", "two-year"]
            )

        with input_col2:

            monthly_charges = st.number_input(
                "Monthly Charges (₹)",
                min_value=0.0,
                value=850.0,
                step=50.0
            )

            support_calls = st.number_input(
                "Support Calls",
                min_value=0,
                max_value=30,
                value=2
            )

            internet_type = st.selectbox(
                "Internet Type",
                ["fiber", "DSL", "cable"]
            )

        with input_col3:

            st.write("")
            st.write("")

            predict_button = st.button(
                "Predict Churn Risk",
                type="primary",
                use_container_width=True
            )

        if predict_button:

            contract_value = {
                "month-to-month": 0,
                "one-year": 1,
                "two-year": 2
            }[contract_label]

            customer = pd.DataFrame([{
                "age": customer_age,
                "tenure_months": tenure,
                "contract": contract_value,
                "monthly_charges": monthly_charges,
                "support_calls": support_calls,
                "internet_type_cable": int(internet_type == "cable"),
                "internet_type_dsl": int(internet_type.lower() == "dsl"),
                "internet_type_fiber": int(internet_type == "fiber")
            }])

            customer = customer.reindex(
                columns=X.columns,
                fill_value=0
            )

            prediction = model.predict(customer)[0]

            probabilities = model.predict_proba(customer)[0]

            churn_index = list(model.classes_).index("Yes")

            risk = probabilities[churn_index]

            if prediction == "Yes":

                st.error(
                    f"⚠️ Prediction: Customer is likely to churn. "
                    f"Estimated risk: {risk:.1%}"
                )

            else:

                st.success(
                    f"✅ Prediction: Customer is likely to stay. "
                    f"Estimated churn risk: {risk:.1%}"
                )

            st.progress(float(risk))

            st.caption(
                "This is a model estimate based on the training dataset, not a guarantee."
            )


except FileNotFoundError:

    st.error(
        f"Dataset file '{DATA_FILE}' was not found. "
        "Make sure it is uploaded in the same GitHub repository folder as streamlit_app.py."
    )

except Exception as error:

    st.error(f"Application error: {error}")

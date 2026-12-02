import streamlit as st
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title="Customer Churn AI", page_icon="📊", layout="wide")

st.markdown("""
<style>

/* Main background */
.stApp {
    background: #f5f7fb;
    color: #172033;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #101827;
}

[data-testid="stSidebar"] * {
    color: white !important;
    font-size: 20px !important;
}

/* Main container */
.block-container {
    padding-top: 2rem;
    max-width: 1450px;
}

/* Hero section */
.hero {
    background: linear-gradient(115deg, #101827, #263d60);
    color: white;
    padding: 26px 30px;
    border-radius: 18px;
    margin-bottom: 22px;
}

.hero h1 {
    color: white !important;
    font-size: 34px !important;
    font-weight: 700 !important;
}

.hero p {
    color: #d8e2f1;
    font-size: 16px !important;
    margin-bottom: 0;
}

/* Main headings */
h1 {
    font-size: 32px !important;
}

h2 {
    font-size: 27px !important;
}

h3 {
    font-size: 23px !important;
}

/* Subheadings */
h4 {
    font-size: 22px !important;
}

/* Normal text */
.stApp p,
.stApp li {
    font-size: 18px;
}

/* Labels */
.stApp label {
    font-size: 20px !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: white;
    padding: 18px 20px;
    border-radius: 14px;
    border: 1px solid #e8edf5;
    box-shadow: 0 3px 14px rgba(20,35,60,.07);
}

[data-testid="stMetricLabel"] {
    font-size: 20px !important;
}

[data-testid="stMetricValue"] {
    font-size: 30px !important;
    font-weight: 700 !important;
}

/* Buttons */
.stButton button {
    font-size: 19px !important;
    font-weight: 600;
    border-radius: 10px;
    padding: 10px 18px;
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    font-size: 20px !important;
    font-weight: 600;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    font-size: 17px !important;
}

/* Input fields */
.stTextInput input,
.stNumberInput input,
/* Match dropdown text size with number inputs */
[data-testid="stSelectbox"] [data-baseweb="select"] {
    font-size: 22px !important;
}

[data-testid="stSelectbox"] [data-baseweb="select"] * {
    font-size: 22px !important;
}

/* Dropdown options */
[data-baseweb="popover"] * {
    font-size: 19px !important;
}

/* Captions */
.stCaption,
[data-testid="stCaptionContainer"] {
    font-size: 16px !important;
}
/* Contract and Internet Type selected text */
div[data-baseweb="select"] > div {
    font-size: 22px !important;
}

div[data-baseweb="select"] div {
    font-size: 22px !important;
}

div[data-baseweb="select"] span {
    font-size: 22px !important;
}

/* Dropdown menu options */
div[data-baseweb="popover"] div {
    font-size: 19px !important;
}

/* Dropdown input height */
div[data-baseweb="select"] {
    min-height: 50px !important;
}

</style>
""", unsafe_allow_html=True)
with st.sidebar:
    st.title("⚙️ Control Panel")
    st.caption("Required columns: age, tenure_months, contract, monthly_charges, support_calls, internet_type, churn")
    st.divider()
    st.subheader("Model settings")
    trees = st.slider("Number of trees", 50, 500, 100, 50)
    test_size = st.slider("Test data (%)", 10, 40, 20, 5) / 100
    st.caption("The dashboard automatically uses the included customer_churn.csv dataset.")

default_csv_path = Path(__file__).parent / "customer_churn.csv"

if not default_csv_path.exists():
    st.error("customer_churn.csv was not found. Keep it in the same folder as streamlit_app.py.")
    st.stop()

raw = pd.read_csv(default_csv_path)
st.caption("Dataset source: Built-in customer_churn.csv")

try:
    required = {"age", "tenure_months", "contract", "monthly_charges", "support_calls", "internet_type", "churn"}
    missing = required - set(raw.columns)
    if missing:
        st.error("Missing required columns: " + ", ".join(sorted(missing)))
        st.stop()

    df = raw.copy().drop_duplicates()
    df["monthly_charges"] = pd.to_numeric(
        df["monthly_charges"].astype(str).str.replace("₹", "", regex=False).str.strip(),
        errors="coerce"
    )
    for col in ["age", "tenure_months", "monthly_charges", "support_calls"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())
    df.loc[df["age"] > 100, "age"] = df["age"].median()

    df["contract"] = df["contract"].astype(str).str.strip().str.lower().replace({
        "month to month": "month-to-month", "one year": "one-year", "two year": "two-year"
    })
    contract_map = {"month-to-month": 0, "one-year": 1, "two-year": 2}
    df["contract"] = df["contract"].map(contract_map)

    df["internet_type"] = df["internet_type"].astype(str).str.strip().str.lower().replace({"fibre": "fiber"})
    df["churn"] = df["churn"].astype(str).str.strip().str.capitalize()
    df = df.dropna(subset=["contract", "churn"])
    if df["churn"].nunique() < 2:
        st.error("The churn column must contain at least two classes (for example, Yes and No).")
        st.stop()

    features = df.drop(columns="churn")
    features = pd.get_dummies(features, columns=["internet_type"], dtype=int)
    target = df["churn"]

    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=test_size, random_state=42, stratify=target
    )
    model = RandomForestClassifier(n_estimators=trees, oob_score=True, random_state=42)
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    train_acc = accuracy_score(y_train, model.predict(x_train))
    test_acc = accuracy_score(y_test, predictions)

    st.subheader("Business overview")
    total = len(df)
    churn_count = int((df["churn"].str.lower() == "yes").sum())
    churn_rate = churn_count / total * 100 if total else 0
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total customers", f"{total:,}")
    m2.metric("Customers churned", f"{churn_count:,}")
    m3.metric("Churn rate", f"{churn_rate:.1f}%")
    m4.metric("Test accuracy", f"{test_acc:.1%}")

    predict_tab, analysis_tab, model_tab, overview_tab, data_tab = st.tabs(
        ["🔮 Predict churn", "📈 Customer analysis", "🤖 Model performance", "📌 Overview", "🗂️ Dataset"]
    )

    with overview_tab:
        left, right = st.columns(2)
        with left:
            st.markdown("#### Churn distribution")
            counts = df["churn"].value_counts()
            fig, ax = plt.subplots()
            ax.pie(counts.values, labels=counts.index, autopct="%1.1f%%", startangle=90)
            ax.axis("equal")
            st.pyplot(fig)
            plt.close(fig)
        with right:
            st.markdown("#### Average customer profile")
            st.dataframe(df.groupby("churn")[["age", "tenure_months", "monthly_charges", "support_calls"]].mean().round(1), use_container_width=True)

    with analysis_tab:
        st.markdown("#### Churn by contract")
        contract_churn = pd.crosstab(df["contract"].map({0:"Month-to-month",1:"One-year",2:"Two-year"}), df["churn"])
        st.bar_chart(contract_churn)
        st.markdown("#### Customer tenure vs monthly charges")
        fig, ax = plt.subplots()
        for label, group in df.groupby("churn"):
            ax.scatter(group["tenure_months"], group["monthly_charges"], alpha=.55, label=label)
        ax.set_xlabel("Tenure (months)")
        ax.set_ylabel("Monthly charges")
        ax.legend(title="Churn")
        st.pyplot(fig)
        plt.close(fig)

    with model_tab:
        p1, p2, p3 = st.columns(3)
        p1.metric("Training accuracy", f"{train_acc:.1%}")
        p2.metric("Testing accuracy", f"{test_acc:.1%}")
        p3.metric("Out-of-bag score", f"{model.oob_score_:.1%}")
        st.markdown("#### Confusion matrix")
        labels = model.classes_
        cm = confusion_matrix(y_test, predictions, labels=labels)
        st.dataframe(pd.DataFrame(cm, index=[f"Actual {v}" for v in labels],
                                  columns=[f"Predicted {v}" for v in labels]), use_container_width=True)
        st.markdown("#### Classification report")
        report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
        st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)
        st.markdown("#### Feature importance")
        importance = pd.Series(model.feature_importances_, index=features.columns).sort_values()
        st.bar_chart(importance.tail(12))

    with predict_tab:
        st.markdown("#### Enter customer details")
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age", 18, 100, 28)
            tenure = st.number_input("Tenure (months)", 0, 120, 3)
        with c2:
            contract_label = st.selectbox("Contract", ["Month-to-month", "One-year", "Two-year"])
            charges = st.number_input("Monthly charges (₹)", min_value=0.0, value=1200.0, step=50.0)
        with c3:
            support = st.number_input("Support calls", 0, 50, 4)
            internet = st.selectbox("Internet type", sorted(df["internet_type"].dropna().unique().tolist()))
        if st.button("Predict churn risk", type="primary", use_container_width=True):
            row = pd.DataFrame(0, index=[0], columns=features.columns)
            row["age"] = age
            row["tenure_months"] = tenure
            row["contract"] = contract_map[contract_label.lower()]
            row["monthly_charges"] = charges
            row["support_calls"] = support
            internet_col = "internet_type_" + str(internet)
            if internet_col in row.columns:
                row[internet_col] = 1
            prediction = model.predict(row)[0]
            probabilities = model.predict_proba(row)[0]
            positive_index = next((i for i, label in enumerate(model.classes_) if str(label).lower() == "yes"), int(np.argmax(probabilities)))
            risk = probabilities[positive_index]
            st.success(f"Predicted outcome: **{prediction}**")
            st.metric("Estimated churn probability", f"{risk:.1%}")
            st.progress(float(risk))
            st.caption("This is a model estimate based on the uploaded dataset, not a guarantee.")

    with data_tab:
        st.markdown("#### Cleaned dataset")
        st.dataframe(df, use_container_width=True)
        st.download_button("⬇️ Download cleaned CSV", df.to_csv(index=False).encode("utf-8"),
                           "cleaned_customer_churn.csv", "text/csv")
        st.markdown("#### Data quality")
        st.dataframe(pd.DataFrame({"Missing values": df.isna().sum(), "Data type": df.dtypes.astype(str)}),
                     use_container_width=True)

except Exception as e:
    st.error(f"Could not build the dashboard: {e}")
    st.info("Check that the CSV has the required columns and both churn classes (Yes and No).")

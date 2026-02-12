import streamlit as st
import pandas as pd
import os
import joblib

# ---------------------------
# Page Config
# ---------------------------
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📉",
    layout="wide"
)

st.title("📉 Customer Churn Prediction Dashboard")
st.write("Predict whether a customer is likely to churn.")

# ---------------------------
# Load model + preprocessors
# ---------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model = joblib.load(os.path.join(BASE_DIR, "models", "churn_model.pkl"))
encoder = joblib.load(os.path.join(BASE_DIR, "models", "encoder.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "models", "scaler.pkl"))
feature_cols = joblib.load(os.path.join(BASE_DIR, "models", "features.pkl"))

# ---------------------------
# Sidebar Inputs
# ---------------------------
st.sidebar.header("Customer Inputs")

tenure = st.sidebar.slider("Tenure (Months)", 1, 72, 12)
monthly = st.sidebar.slider("Monthly Charges", 20, 150, 70)
total = st.sidebar.number_input("Total Charges", 100.0, 10000.0, 1000.0)

contract = st.sidebar.selectbox(
    "Contract Type",
    ["Month-to-month", "One year", "Two year"]
)

internet = st.sidebar.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

security = st.sidebar.selectbox("Online Security", ["Yes", "No"])
support = st.sidebar.selectbox("Tech Support", ["Yes", "No"])
support_calls = st.sidebar.slider("Support Calls", 0, 10, 2)
stream_usage = st.sidebar.slider("Streaming Usage", 0, 200, 50)
data_usage = st.sidebar.slider("Data Usage", 5, 500, 100)

payment = st.sidebar.selectbox(
    "Payment Method",
    ["Electronic check", "Mailed check", "Bank transfer", "Credit card"]
)

# ---------------------------
# Input dataframe
# ---------------------------
input_df = pd.DataFrame({
    "tenure": [tenure],
    "MonthlyCharges": [monthly],
    "TotalCharges": [total],
    "Contract": [contract],
    "InternetService": [internet],
    "OnlineSecurity": [security],
    "TechSupport": [support],
    "SupportCalls": [support_calls],
    "StreamingUsage": [stream_usage],
    "DataUsage": [data_usage],
    "PaymentMethod": [payment],
})

# ---------------------------
# Prediction button
# ---------------------------
if st.sidebar.button("Predict Churn"):

    cat_cols = input_df.select_dtypes(include="object").columns
    num_cols = input_df.select_dtypes(exclude="object").columns

    X_cat = encoder.transform(input_df[cat_cols])
    X_cat = pd.DataFrame(
        X_cat,
        columns=encoder.get_feature_names_out(cat_cols)
    )

    X_num = pd.DataFrame(
        scaler.transform(input_df[num_cols]),
        columns=num_cols
    )

    X_final = pd.concat([X_num, X_cat], axis=1)

    for col in feature_cols:
        if col not in X_final.columns:
            X_final[col] = 0

    X_final = X_final[feature_cols]

    pred = model.predict(X_final)[0]
    prob = model.predict_proba(X_final)[0][1]

    # ---------------------------
    # UI Output
    # ---------------------------
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Prediction Result")

        if pred:
            st.error("⚠ Customer likely to CHURN")
        else:
            st.success("✅ Customer likely to STAY")

    with col2:
        st.subheader("Churn Probability")
        st.progress(float(prob))
        st.write(f"Risk Score: **{prob:.2%}**")

    # Risk meter text
    if prob > 0.7:
        st.warning("High churn risk — retention action recommended.")
    elif prob > 0.4:
        st.info("Medium churn risk — monitor customer.")
    else:
        st.success("Low churn risk.")

# Footer
st.markdown("---")
st.caption("Customer Churn Prediction System")

import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Telco Customer Churn Predictor",
    page_icon="📡",
    layout="centered"
)

# Load trained model and feature columns
@st.cache_resource
def load_artifacts():
    model = joblib.load("models/xgb_churn_model.pkl")
    feature_columns = joblib.load("models/feature_columns.pkl")
    return model, feature_columns

model, feature_columns = load_artifacts()

# Header
st.title("📡 Telco Customer Churn Prediction")
st.markdown(
    "Enter customer profile details below to predict the probability of churn "
    "using our tuned **XGBoost** model (ROC-AUC: `0.839`, Recall: `80.2%`)."
)
st.divider()

# Input form organized into two columns
col1, col2 = st.columns(2)

with col1:
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])

with col2:
    tenure = st.slider("Tenure (Months)", min_value=1, max_value=72, value=12)
    monthly_charges = st.number_input(
        "Monthly Charges ($)", min_value=18.0, max_value=120.0, value=75.0, step=1.0
    )
    total_charges = st.number_input(
        "Total Charges ($)",
        min_value=0.0,
        max_value=10000.0,
        value=float(tenure * monthly_charges),
        step=10.0
    )
    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])

# Build raw input DataFrame
input_data = pd.DataFrame([{
    "tenure": tenure,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
    "Contract": contract,
    "InternetService": internet_service,
    "PaymentMethod": payment_method,
    "PaperlessBilling": paperless_billing,
    "OnlineSecurity": online_security
}])

# One-Hot Encode and align with training feature columns
input_encoded = pd.get_dummies(input_data)
input_aligned = input_encoded.reindex(columns=feature_columns, fill_value=0)

st.divider()

# Prediction button
if st.button("🔍 Predict Churn Risk", type="primary", use_container_width=True):
    churn_prob = model.predict_proba(input_aligned)[0][1]
    churn_pred = model.predict(input_aligned)[0]

    st.subheader("Prediction Result")
    st.metric(label="Churn Probability", value=f"{churn_prob * 100:.1f}%")
    st.progress(float(churn_prob))

    if churn_pred == 1:
        st.error("⚠️ **High Churn Risk**: This customer is likely to leave.")
        st.markdown(
            "**Recommended Retention Actions:**\n"
            "- Offer a discounted 1-year or 2-year contract upgrade.\n"
            "- Provide a temporary monthly bill discount or complimentary Online Security add-on.\n"
            "- Encourage switching from Electronic Check to automatic payment."
        )
    else:
        st.success("✅ **Low Churn Risk**: This customer is likely to stay.")
        st.markdown(
            "**Recommended Action:**\n"
            "- Maintain standard engagement and consider upselling loyalty perks."
        )
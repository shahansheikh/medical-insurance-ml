import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Medical Insurance Cost Predictor", page_icon="🏥", layout="centered")

model = joblib.load("insurance_model.pkl")

st.title("🏥 Medical Insurance Cost Prediction")
st.write("Enter beneficiary details below to estimate annual medical insurance charges.")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", min_value=18, max_value=64, value=30)
    bmi = st.number_input("BMI (Body Mass Index)", min_value=15.0, max_value=55.0, value=25.0, step=0.1)
    children = st.selectbox("Number of Children / Dependents", options=[0, 1, 2, 3, 4, 5])

with col2:
    sex = st.selectbox("Sex", options=["male", "female"])
    smoker = st.selectbox("Smoker", options=["no", "yes"])
    region = st.selectbox("Residential Region", options=["southwest", "southeast", "northwest", "northeast"])

if st.button("Predict Insurance Cost", type="primary"):
    input_df = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region
    }])

    prediction = model.predict(input_df)[0]

    st.success(f"### Estimated Annual Medical Charges: **${prediction:,.2f}**")

    if smoker == "yes" and bmi >= 30:
        st.warning("High-Risk Factor Alert: Smoking combined with BMI >= 30 significantly increases predicted charges.")
    elif smoker == "yes":
        st.info("Note: Smoking status is the strongest driver of higher insurance premiums in this model.")

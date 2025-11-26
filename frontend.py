import streamlit as st
import requests

st.title("Credit Card Approval Prediction System")

age = st.number_input("Age")
income = st.number_input("Income")
credit_score = st.number_input("Credit Score")
debt = st.number_input("Debt")
employment = st.selectbox("Employment Status", [0,1,2])
marital = st.selectbox("Marital Status", [0,1])

features = [age, income, credit_score, debt, employment, marital]

if st.button("Predict"):
    response = requests.post("http://127.0.0.1:8000/predict",
                             json={"features": features})
    result = response.json()
    st.success(f"Result: {result['status']}")

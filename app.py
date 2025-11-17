import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

st.title("🏦 Bank Loan Approval Prediction (KNN Model)")

# Load dataset
df = pd.read_csv("bank_loan_dataset.csv")

X = df.drop("loan_approved", axis=1)
y = df["loan_approved"]

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train model
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_scaled, y)

st.subheader("Enter Applicant Details:")

age = st.number_input("Age", 18, 70, 30)
income = st.number_input("Annual Income", 10000, 200000, 50000)
loan_amount = st.number_input("Loan Amount", 1000, 1000000, 50000)
credit_score = st.number_input("Credit Score", 300, 850, 650)
existing_debt = st.number_input("Existing Debt", 0, 500000, 20000)
employment_years = st.number_input("Employment Years", 0, 40, 5)

input_data = np.array([[age, income, loan_amount, credit_score, existing_debt, employment_years]])
input_scaled = scaler.transform(input_data)

if st.button("Predict Loan Approval"):
    pred = knn.predict(input_scaled)[0]
    if pred == 1:
        st.success("✅ Loan Approved!")
    else:
        st.error("❌ Loan Rejected")
st.caption("Done by SUPRAJA ")
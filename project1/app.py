
import streamlit as st
import pandas as pd
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

st.title("Loan Approval Prediction System")

# Dataset
data = {
    'Applicant Income': [45, 25, 60, 30, 75, 35, 55, 28,
                         80, 40, 65, 32, 70, 48, 27, 58],

    'Credit Score': [750, 580, 780, 620, 810, 590, 720, 560,
                     830, 650, 790, 610, 800, 690, 570, 760],

    'Loan Amount': [200, 300, 250, 350, 300, 250, 200, 400,
                    350, 300, 250, 280, 320, 220, 360, 280],

    'Employment Years': [5, 2, 8, 3, 10, 1, 6, 2,
                         12, 4, 9, 2, 11, 5, 1, 7],

    'Loan Status': [
        'Approved', 'Rejected', 'Approved', 'Rejected',
        'Approved', 'Rejected', 'Approved', 'Rejected',
        'Approved', 'Rejected', 'Approved', 'Rejected',
        'Approved', 'Approved', 'Rejected', 'Approved'
    ]
}

df = pd.DataFrame(data)


X = df.drop('Loan Status', axis=1)
y = df['Loan Status']

model = None

if os.path.exists('loan_model.pkl'):
    try:
        with open('loan_model.pkl', 'rb') as file:
            model = pickle.load(file)

        st.success("Existing model loaded successfully!")

    except (TypeError, ValueError, AttributeError, EOFError, pickle.UnpicklingError):
        st.warning("")

if model is None:

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    
    with open('loan_model.pkl', 'wb') as file:
        pickle.dump(model, file)

    st.success("New model trained and saved successfully!")

st.subheader("Enter Applicant Details")

income = st.number_input(
    "Applicant Income (₹'000/month)", min_value=0.0
)

credit = st.number_input(
    "Credit Score", min_value=0
)

loan = st.number_input(
    "Loan Amount (₹'000)", min_value=0.0
)

employment = st.number_input(
    "Employment Years", min_value=0
)


if st.button("Predict Loan Status"):

    input_data = pd.DataFrame(
        [[income, credit, loan, employment]],
        columns=[
            'Applicant Income',
            'Credit Score',
            'Loan Amount',
            'Employment Years'
        ]
    )

    prediction = model.predict(input_data)

    if prediction[0] == "Approved":
        st.success("Loan Approved!")
    else:
        st.error("Loan Rejected!")

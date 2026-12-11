
import streamlit as st
import pandas as pd
import pickle

with open('customer_knn_model.pkl', 'rb') as file:
    model = pickle.load(file)

st.title("Customer Spending Category Prediction")

st.write("Enter Customer Details")

income = st.number_input(
    "Annual Income (₹ Lakhs)", min_value=0.0
)

score = st.number_input(
    "Spending Score", min_value=0.0, max_value=100.0
)

if st.button("Predict Customer Category"):

    input_data = pd.DataFrame(
        [[income, score]],
        columns=['Annual Income', 'Spending Score']
    )

    prediction = model.predict(input_data)

    st.success(
        "Predicted Customer Category: " + prediction[0]
    )

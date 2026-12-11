
# Project 2: Customer Category Prediction using KNN

# Step 1: Import required libraries
import streamlit as st
import pandas as pd
import pickle
import os

# Step 2: Configure Streamlit page
st.set_page_config(
    page_title="Customer Category Prediction",
    page_icon="📊",
    layout="centered"
)

# Step 3: Load the saved KNN model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    'customer_knn_model.pkl'
)

st.title("Customer Spending Category Prediction")

st.write(
    "Predict customer spending categories based on "
    "annual income and spending score."
)

# Step 4: Check and load model
try:
    with open(MODEL_PATH, 'rb') as file:
        model = pickle.load(file)

    st.success("KNN Model Loaded Successfully!")

except FileNotFoundError:
    st.error(
        "Model file not found! "
        "Please ensure customer_knn_model.pkl "
        "is uploaded inside the project2 folder on GitHub."
    )
    st.stop()

except (pickle.UnpicklingError, EOFError, AttributeError, TypeError, ValueError) as e:
    st.error(f"Unable to load the model: {e}")
    st.stop()

# Step 5: Customer input section
st.subheader("Enter Customer Details")

income = st.number_input(
    "Annual Income (₹ Lakhs)",
    min_value=0.0,
    max_value=1000.0,
    value=8.5,
    step=0.5
)

score = st.number_input(
    "Spending Score",
    min_value=0.0,
    max_value=100.0,
    value=58.0,
    step=1.0
)

# Step 6: Predict customer category
if st.button("Predict Customer Category", use_container_width=True):

    # Create input DataFrame using the same feature names
    # and order used during model training
    input_data = pd.DataFrame(
        [[income, score]],
        columns=[
            'Annual Income',
            'Spending Score'
        ]
    )

    # Make prediction
    prediction = model.predict(input_data)

    category = prediction[0]

    # Display prediction
    st.subheader("Prediction Result")

    if category == "Low":
        st.info("Customer Spending Category: LOW")

    elif category == "Medium":
        st.warning("Customer Spending Category: MEDIUM")

    else:
        st.success("Customer Spending Category: HIGH")

    st.write(
        f"Annual Income: ₹{income} Lakhs"
    )

    st.write(
        f"Spending Score: {score}"
    )

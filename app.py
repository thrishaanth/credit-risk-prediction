import streamlit as st
import pickle
import pandas as pd

# Load model
model = pickle.load(open("model.pkl", "rb"))

st.title("Credit Risk Prediction System")

age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=30
)

amount = st.number_input(
    "Credit Amount",
    min_value=100,
    value=5000
)

duration = st.number_input(
    "Duration (Months)",
    min_value=1,
    value=12
)

housing = st.selectbox(
    "Housing",
    ["own", "rent", "free"]
)

saving_accounts = st.selectbox(
    "Saving Accounts",
    ["little", "moderate", "rich", "quite rich"]
)

checking_account = st.selectbox(
    "Checking Account",
    ["little", "moderate", "rich"]
)

job = st.number_input(
    "Job Category",
    min_value=0,
    max_value=3,
    value=1
)

if st.button("Predict Risk"):

    input_df = pd.DataFrame({
        "Age": [age],
        "Sex": ["male"],
        "Job": [job],
        "Housing": [housing],
        "Saving accounts": [saving_accounts],
        "Checking account": [checking_account],
        "Credit amount": [amount],
        "Duration": [duration],
        "Purpose": ["radio/TV"]
    })

    prediction = model.predict(input_df)

    if prediction[0] == "good":
        st.success("Low Credit Risk")
    else:
        st.error("High Credit Risk")
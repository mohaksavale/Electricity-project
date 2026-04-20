import streamlit as st
import pickle
import numpy as np

st.title("⚡ Electricity Usage Prediction")

try:
    model = pickle.load(open("electricity_model.pkl", "rb"))
    le = pickle.load(open("label_encoder.pkl", "rb"))

    city = st.selectbox("Select City", le.classes_)
    population = st.number_input("Population", value=5000000)
    households = st.number_input("Households", value=1000000)
    industries = st.number_input("Industries", value=5000)
    temp = st.slider("Temperature", 20, 45)
    month = st.slider("Month", 1, 12)

    city_encoded = le.transform([city])[0]

    if st.button("Predict Electricity Usage"):
        input_data = np.array([[city_encoded, population, households, industries, temp, month]])
        prediction = model.predict(input_data)

        st.success(f"Estimated Electricity Usage: {int(prediction[0])} MWh")

except Exception as e:
    st.error(f"Error: {e}")
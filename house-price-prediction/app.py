import streamlit as st
import pandas as pd
import numpy as np
import pickle


model = pickle.load(open("house_price_model.pkl",'rb'))
features = pickle.load(open("features.pkl",'rb'))

st.set_page_config(page_title='California House price prediction ',layout='centered')
st.title("-California House price Prediction-")

input_data = {}
for feature in features:
    input_data[feature] = st.number_input(f"{feature}",step = 0.1)
if st.button("predict House Price"):
    input_df = pd.DataFrame([input_data])
    prediction = model.predict(input_df)[0]
    st.success(f"Predicted House Price: ${prediction * 100000:,.2f}")
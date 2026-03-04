import streamlit as st
import pandas as pd
import pickle
import base64



st.set_page_config(page_title="Flight Price Predictor", page_icon="✈️", layout="centered")
import base64

def add_bg(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()

    st.markdown(f"""
    <style>
    .stApp {{
        background-image: url("data:image/jpg;base64,{encoded}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}
    </style>
    """, unsafe_allow_html=True)
add_bg("flight2.jpeg")

with open("flight_price_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("model_columns.pkl", "rb") as f:
    model_columns = pickle.load(f)


st.markdown("<h1 style='text-align:center;'>✈️ Flight Price Prediction</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:purple;'>Flight Price Estimates Instantly</p>", unsafe_allow_html=True)
st.markdown('<div class="main-card">', unsafe_allow_html=True)

airline = st.selectbox("Airline", ["Vistara", "Air_India", "Indigo", "SpiceJet", "GO_FIRST"])
source_city = st.selectbox("Source City", ["Chennai", "Delhi", "Mumbai", "Bangalore", "Hyderabad", "Kolkata"])
destination_city = st.selectbox("Destination City", ["Chennai", "Delhi", "Mumbai", "Bangalore", "Hyderabad", "Kolkata"])
departure_time = st.selectbox("Departure Time", ["Early_Morning", "Morning", "Afternoon", "Evening", "Night"])
arrival_time = st.selectbox("Arrival Time", ["Early_Morning", "Morning", "Afternoon", "Evening", "Night"])
travel_class = st.selectbox("Class", ["Economy", "Business"])
predict_button = st.button("💰 Predict Price")

st.markdown('</div>', unsafe_allow_html=True)


if predict_button:
    new_data = pd.DataFrame([{'airline': airline,'source_city': source_city,'departure_time': departure_time,'arrival_time': arrival_time,'destination_city': destination_city,'class': travel_class}])
    new_data = pd.get_dummies(new_data)
    new_data = new_data.reindex(columns=model_columns, fill_value=0)
    prediction = model.predict(new_data)
    
    st.markdown("""
<style>
.success-box {
    background-color:white;   /* Change this color */
    color: Purple;                /* Text color */
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    font-size: 28px;
    font-weight: bold;
    margin-top: 20px;
    box-shadow: 0px 6px 20px rgba(0,0,0,0.3);
}
</style>
""", unsafe_allow_html=True)

    
    st.markdown(
        f'<div class="success-box">✈️ Estimated Flight Price: ₹ {int(prediction[0]):,}</div>',
        unsafe_allow_html=True
    )

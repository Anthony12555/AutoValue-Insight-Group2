import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title="AutoValue Insight | Group 2", page_icon="🚘", layout="wide")

# Load the exact Group 2 model bundle. No model is trained in this app.
BUNDLE_PATH = Path(__file__).parent / "multiple_linear_regression_Group2.joblib"
bundle = joblib.load(BUNDLE_PATH)
model = bundle["model"]
scaler = bundle["scaler"]
model_features = bundle["features"]

# These category choices are exported from the same cleaned CarDekho dataset.
CATEGORY_OPTIONS = {'fuel': ['CNG', 'Diesel', 'LPG', 'Petrol'], 'seller_type': ['Dealer', 'Individual', 'Trustmark Dealer'], 'transmission': ['Automatic', 'Manual'], 'owner': ['First Owner', 'Fourth & Above Owner', 'Second Owner', 'Test Drive Car', 'Third Owner']}
NUMERIC_DEFAULTS = {'year_min': 1983, 'year_max': 2020, 'year_default': 2015, 'km_driven_default': 60000, 'mileage_default': 19.3, 'engine_default': 1248.0, 'max_power_default': 82.0, 'seats_default': 5}

st.markdown("""
<style>
.stApp {background: linear-gradient(135deg,#f4f7fb 0%,#eaf0f8 100%);}
.block-container {padding-top:2rem; max-width:1150px;}
.hero {background:linear-gradient(115deg,#10243e,#176b87);padding:28px 32px;border-radius:18px;color:white;margin-bottom:20px;}
.hero h1 {color:white;margin:0;font-size:2.1rem;}
.hero p {color:#d9edf4;margin:8px 0 0 0;}
.metric-card {background:white;border:1px solid #dce5ef;border-radius:16px;padding:20px;}
.small-note {color:#536579;font-size:0.9rem;}
</style>
<div class="hero">
  <h1>🚘 AutoValue Insight</h1>
  <p>Group 2 · CarDekho dataset · Multiple Linear Regression</p>
</div>
""", unsafe_allow_html=True)

st.write("### Estimate a used car's selling price")
st.caption("Enter the vehicle details below. The estimate is produced by the saved Group 2 model.")

with st.form("vehicle_details"):
    st.subheader("Vehicle profile")
    c1, c2, c3 = st.columns(3)
    with c1:
        year = st.number_input("Manufacturing year", min_value=int(NUMERIC_DEFAULTS["year_min"]), max_value=int(NUMERIC_DEFAULTS["year_max"]), value=int(NUMERIC_DEFAULTS["year_default"]), step=1)
        km_driven = st.number_input("Kilometres driven", min_value=0, value=int(NUMERIC_DEFAULTS["km_driven_default"]), step=1000)
        mileage = st.number_input("Mileage (km/ltr/kg)", min_value=0.0, value=float(NUMERIC_DEFAULTS["mileage_default"]), step=0.1)
    with c2:
        engine = st.number_input("Engine capacity (cc)", min_value=0.0, value=float(NUMERIC_DEFAULTS["engine_default"]), step=10.0)
        max_power = st.number_input("Maximum power (bhp)", min_value=0.1, value=float(NUMERIC_DEFAULTS["max_power_default"]), step=1.0)
        seats = st.number_input("Number of seats", min_value=1, value=int(NUMERIC_DEFAULTS["seats_default"]), step=1)
    with c3:
        fuel = st.selectbox("Fuel type", CATEGORY_OPTIONS["fuel"])
        seller_type = st.selectbox("Seller type", CATEGORY_OPTIONS["seller_type"])
        transmission = st.selectbox("Transmission", CATEGORY_OPTIONS["transmission"])
        owner = st.selectbox("Owner category", CATEGORY_OPTIONS["owner"])
    submitted = st.form_submit_button("Estimate selling price", type="primary", use_container_width=True)

if submitted:
    # Recreate the same raw feature structure used in Group 2's notebook.
    row = pd.DataFrame([{
        "year": year,
        "km_driven": km_driven,
        "mileage(km/ltr/kg)": mileage,
        "engine": engine,
        "max_power": max_power,
        "seats": seats,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner
    }])

    # Match the notebook's one-hot encoding and saved model feature order.
    encoded = pd.get_dummies(
        row,
        columns=["fuel", "seller_type", "transmission", "owner"],
        drop_first=True,
        dtype=int
    )
    encoded = encoded.reindex(columns=model_features, fill_value=0)
    scaled = scaler.transform(encoded)
    estimate = float(model.predict(scaled)[0])

    st.markdown("### Your estimate")
    left, right = st.columns([1.3, 1])
    with left:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.caption("MODEL-PREDICTED SELLING PRICE")
        st.markdown(f"<h1 style='color:#126782;margin:0'>{estimate:,.2f}</h1>", unsafe_allow_html=True)
        st.caption("Displayed in the dataset's original price units; the dataset does not specify a currency.")
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.markdown("**Prediction profile**")
        st.write(f"**Year:** {year}")
        st.write(f"**Distance:** {km_driven:,} km")
        st.write(f"**Fuel:** {fuel}")
        st.write(f"**Transmission:** {transmission}")
        st.markdown("</div>", unsafe_allow_html=True)

    st.info("This is a statistical estimate based on patterns in the Group 2 CarDekho dataset, not a guaranteed market price.")
    with st.expander("See the complete input record"):
        st.dataframe(row, use_container_width=True, hide_index=True)

st.divider()
st.caption("Academic demonstration · GENML801 Machine Learning · Group 2")

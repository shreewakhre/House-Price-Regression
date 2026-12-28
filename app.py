from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="House Price Estimator", page_icon="🏠", layout="centered")

CURRENCY = "$"  # change this if your training prices were in another currency

# ---------- Design: an architect's blueprint ----------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Josefin+Sans:wght@600;700&family=Nunito+Sans:wght@400;600&display=swap');

.stApp {
    background-color: #12355B;
    background-image:
        linear-gradient(rgba(255,255,255,.06) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255,255,255,.06) 1px, transparent 1px);
    background-size: 28px 28px;
}
.stApp p, .stApp label { font-family: 'Nunito Sans', sans-serif; }
h1, h3 { font-family: 'Josefin Sans', sans-serif !important; }

[data-testid="stForm"] {
    background: #163F69;
    border: 2px solid #9CC4E8;
    border-radius: 4px;
    padding: 1.5rem;
}
.stFormSubmitButton button {
    width: 100%;
    background: #FFC857;
    color: #12355B;
    border: none;
    border-radius: 4px;
}
.stFormSubmitButton button p { font-weight: 600; font-size: 1.05rem; }
.stFormSubmitButton button:hover { background: #FFD980; color: #12355B; }

.result {
    margin-top: 1.5rem;
    border: 2px solid #FFC857;
    outline: 1px solid #FFC857;
    outline-offset: 5px;
    padding: 1.4rem;
    text-align: center;
}
.result .price {
    font-family: 'Josefin Sans', sans-serif;
    font-size: clamp(2rem, 8vw, 3.2rem);
    font-weight: 700;
    color: #FFC857;
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "Linear.pkl")


model = load_model()

st.title("🏠 House Price Estimator")
st.write("Enter the details of a house to estimate its price.")

with st.form("house"):
    left, right = st.columns(2)
    with left:
        sqft = st.number_input("Area (square feet)", 500, 5000, 2000, step=50)
        bedrooms = st.number_input("Bedrooms", 1, 5, 3)
        bathrooms = st.number_input("Bathrooms", 1, 3, 2)
        year = st.number_input("Year built", 1950, 2022, 2000)
    with right:
        lot = st.number_input("Lot size (acres)", 0.5, 5.0, 2.0, step=0.1)
        garage = st.number_input("Garage (number of cars)", 0, 2, 1)
        quality = st.slider("Neighbourhood quality", 1, 10, 5)
    submitted = st.form_submit_button("Estimate price")

if submitted:
    # Column names and order must match the training data
    row = pd.DataFrame(
        [[sqft, bedrooms, bathrooms, year, lot, garage, quality]],
        columns=model.feature_names_in_,
    )
    price = model.predict(row)[0]

    if price > 0:
        st.markdown(
            f'<div class="result">Estimated price'
            f'<div class="price">{CURRENCY}{price:,.0f}</div></div>',
            unsafe_allow_html=True,
        )
    else:
        st.warning("The model can't estimate this combination. Try a larger area or a newer year.")

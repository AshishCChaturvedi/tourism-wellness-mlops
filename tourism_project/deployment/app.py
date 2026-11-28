"""
Streamlit front-end for the Visit with Us - Wellness Tourism Package predictor.

The app loads the trained pipeline (preprocessing + model) that the GitHub
Actions workflow committed to this same folder, collects the customer details
from the form, stores them in a pandas DataFrame and shows the predicted
purchase probability.
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "best_tourism_model_v1.joblib"
DECISION_THRESHOLD = 0.50   # probability at or above this is flagged "likely to buy"

st.set_page_config(page_title="Wellness Package Predictor", page_icon="🧳", layout="centered")


@st.cache_resource
def load_model():
    """Load the model once and reuse it across reruns."""
    return joblib.load(MODEL_PATH)


st.title("🧳 Wellness Tourism Package Predictor")
st.write(
    "Enter a customer's profile and pitch details to estimate how likely they are "
    "to purchase the **Wellness Tourism Package**. Use it to decide who to call first."
)

if not MODEL_PATH.exists():
    st.error(
        "The trained model file was not found in this folder. Run the GitHub Actions "
        "pipeline first - it trains the model and commits it to the repository."
    )
    st.stop()

model = load_model()

# ----------------------------------------------------------------------------
# Input form
# ----------------------------------------------------------------------------
st.subheader("Customer details")
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=90, value=36, step=1)
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital status", ["Single", "Married", "Divorced"])
    occupation = st.selectbox(
        "Occupation", ["Salaried", "Small Business", "Large Business", "Freelancer"]
    )
    designation = st.selectbox(
        "Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"]
    )
    monthly_income = st.number_input(
        "Monthly income", min_value=1000, max_value=200000, value=22000, step=500
    )
    city_tier = st.selectbox("City tier (1 = most developed)", [1, 2, 3])
    passport = st.selectbox("Holds a valid passport?", ["No", "Yes"])
    own_car = st.selectbox("Owns a car?", ["Yes", "No"])

with col2:
    num_persons = st.number_input(
        "Number of people visiting", min_value=1, max_value=10, value=3, step=1
    )
    num_children = st.number_input(
        "Children (under 5) visiting", min_value=0, max_value=5, value=1, step=1
    )
    num_trips = st.number_input(
        "Average trips per year", min_value=1, max_value=30, value=3, step=1
    )
    property_star = st.selectbox("Preferred hotel star rating", [3, 4, 5])
    type_of_contact = st.selectbox("How was the customer contacted?",
                                   ["Self Enquiry", "Company Invited"])
    product_pitched = st.selectbox(
        "Product pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"]
    )
    pitch_duration = st.number_input(
        "Pitch duration (minutes)", min_value=1, max_value=150, value=14, step=1
    )
    num_followups = st.number_input(
        "Number of follow-ups", min_value=1, max_value=10, value=4, step=1
    )
    pitch_score = st.slider("Pitch satisfaction score", min_value=1, max_value=5, value=3)

# Collect every input into a single-row DataFrame whose columns match training data.
input_df = pd.DataFrame([{
    "Age": float(age),
    "TypeofContact": type_of_contact,
    "CityTier": int(city_tier),
    "DurationOfPitch": float(pitch_duration),
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": int(num_persons),
    "NumberOfFollowups": float(num_followups),
    "ProductPitched": product_pitched,
    "PreferredPropertyStar": float(property_star),
    "MaritalStatus": marital_status,
    "NumberOfTrips": float(num_trips),
    "Passport": 1 if passport == "Yes" else 0,
    "PitchSatisfactionScore": int(pitch_score),
    "OwnCar": 1 if own_car == "Yes" else 0,
    "NumberOfChildrenVisiting": float(num_children),
    "Designation": designation,
    "MonthlyIncome": float(monthly_income),
}])

st.subheader("Input summary")
st.dataframe(input_df)

# ----------------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------------
if st.button("Predict purchase likelihood", type="primary"):
    probability = float(model.predict_proba(input_df)[0, 1])
    st.metric("Probability of purchasing the package", f"{probability:.1%}")
    st.progress(min(max(probability, 0.0), 1.0))
    if probability >= DECISION_THRESHOLD:
        st.success("✅ Likely to purchase - prioritise this customer for outreach.")
    else:
        st.warning("⚠️ Unlikely to purchase - lower priority for this campaign.")

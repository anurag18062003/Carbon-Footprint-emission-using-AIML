import streamlit as st
from src.predict import predict_emission, get_user_contribution

import matplotlib.pyplot as plt


st.set_page_config(page_title="Carbon Footprint Estimator", layout="centered")

st.title("🌱Co² Footprint Estimator (ML)")
st.write("Dataset-aligned carbon emission estimation system")

# ---------------- PERSONAL ----------------
st.header("Personal Information")

body_type = st.selectbox(
    "Body Type",
    ["underweight", "normal", "overweight", "obese"]
)

sex = st.selectbox(
    "Sex",
    ["male", "female"]
)

diet = st.selectbox(
    "Diet",
    ["omnivore", "vegetarian", "vegan", "pescatarian"]
)

# ---------------- DAILY HABITS ----------------
st.header("Daily Habits")

shower = st.selectbox(
    "How Often Shower",
    ["daily", "twice a day", "more frequently", "less frequently"]
)

social_activity = st.selectbox(
    "Social Activity",
    ["never", "sometimes", "often"]
)

tv_pc_hours = st.slider(
    "How Long TV/PC Daily (Hours)",
    0, 12, 2
)

internet_hours = st.slider(
    "How Long Internet Daily (Hours)",
    0, 12, 3
)

# ---------------- ENERGY ----------------
st.header("Energy & Cooking")

heating_source = st.selectbox(
    "Heating Energy Source",
    ["electricity", "natural gas", "coal", "wood"]
)

energy_efficiency = st.selectbox(
    "Energy Efficiency",
    ["Yes", "No", "Sometimes"]
)

cooking_with = st.multiselect(
    "Cooking With",
    ["Stove", "Oven", "Microwave", "Grill", "Airfryer"],
    default=["Stove"]
)

# ---------------- TRANSPORT ----------------
st.header("Transportation")

transport = st.selectbox(
    "Transport",
    ["public", "private", "walk/bicycle"]
)

vehicle_type = st.selectbox(
    "Vehicle Type",
    ["petrol", "diesel", "electric", "hybrid", "None"]
)

vehicle_distance = st.number_input(
    "Vehicle Monthly Distance (Km)",
    min_value=0, value=0
)

air_travel = st.selectbox(
    "Frequency of Traveling by Air",
    ["never", "rarely", "frequently"]
)

# ---------------- CONSUMPTION & WASTE ----------------
st.header("Consumption & Waste")

grocery_bill = st.number_input(
    "Monthly Grocery Bill",
    min_value=0, value=300
)

clothes = st.number_input(
    "How Many New Clothes Monthly",
    min_value=0, value=1
)

waste_bag_size = st.selectbox(
    "Waste Bag Size",
    ["small", "medium", "large"]
)

waste_bag_count = st.number_input(
    "Waste Bag Weekly Count",
    min_value=0, value=2
)

recycling = st.multiselect(
    "Recycling",
    ["Paper", "Plastic", "Glass", "Metal"],
    default=["Paper"]
)

# ---------------- INPUT DICTIONARY ----------------
user_input = {
    "Body Type": body_type,
    "Sex": sex,
    "Diet": diet,
    "How Often Shower": shower,
    "Heating Energy Source": heating_source,
    "Transport": transport,
    "Vehicle Type": vehicle_type,
    "Vehicle Monthly Distance Km": vehicle_distance,
    "Frequency of Traveling by Air": air_travel,
    "Social Activity": social_activity,
    "Monthly Grocery Bill": grocery_bill,
    "How Many New Clothes Monthly": clothes,
    "Waste Bag Size": waste_bag_size,
    "Waste Bag Weekly Count": waste_bag_count,
    "How Long TV PC Daily Hour": tv_pc_hours,
    "How Long Internet Daily Hour": internet_hours,
    "Energy efficiency": energy_efficiency,
    "Cooking_With": ",".join(cooking_with),
    "Recycling": ",".join(recycling)
}

# ---------------- PREDICTION ----------------
if st.button("Estimate Carbon Emission"):
    emission = predict_emission(user_input)

    st.success(f"Estimated Carbon Emission: **{emission} kg CO₂ / year**")

    if emission > 4000:
        st.error("High carbon footprint")
    elif emission > 2500:
        st.warning("Moderate carbon footprint")
    else:
        st.info("Low carbon footprint")


st.subheader("Carbon Emission Contribution Breakdown")

st.subheader("Carbon Emission Contribution (User Specific)")

user_contribution = get_user_contribution(user_input)

fig, ax = plt.subplots()
user_contribution.plot(kind="bar", ax=ax)
ax.set_ylabel("Contribution Percentage")
ax.set_xlabel("Category")
ax.set_title("User-Specific Carbon Emission Contribution")

st.pyplot(fig)
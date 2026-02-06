import joblib
import pandas as pd
import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "carbon_model.pkl")

ALL_COLUMNS = [
    "Body Type",
    "Sex",
    "Diet",
    "How Often Shower",
    "Heating Energy Source",
    "Transport",
    "Vehicle Type",
    "Vehicle Monthly Distance Km",
    "Frequency of Traveling by Air",
    "Social Activity",
    "Monthly Grocery Bill",
    "How Many New Clothes Monthly",
    "Waste Bag Size",
    "Waste Bag Weekly Count",
    "How Long TV PC Daily Hour",
    "How Long Internet Daily Hour",
    "Energy efficiency",
    "Cooking_With",
    "Recycling"
]

def predict_emission(user_input):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model file not found. Train the model first.")

    # DATASET-ALIGNED default values
    default_data = {
        "Body Type": "normal",
        "Sex": "male",
        "Diet": "omnivore",
        "How Often Shower": "daily",
        "Heating Energy Source": "electricity",
        "Transport": "public",
        "Vehicle Type": "None",
        "Vehicle Monthly Distance Km": 0,
        "Frequency of Traveling by Air": "rarely",
        "Social Activity": "sometimes",
        "Monthly Grocery Bill": 300,
        "How Many New Clothes Monthly": 1,
        "Waste Bag Size": "medium",
        "Waste Bag Weekly Count": 2,
        "How Long TV PC Daily Hour": 2,
        "How Long Internet Daily Hour": 3,
        "Energy efficiency": "Sometimes",
        "Cooking_With": "Stove",
        "Recycling": "Paper"
    }

    # Override defaults with UI input
    default_data.update(user_input)

    input_df = pd.DataFrame([default_data], columns=ALL_COLUMNS)

    model = joblib.load(MODEL_PATH)
    prediction = model.predict(input_df)

    return round(prediction[0], 2)


import numpy as np

def get_user_contribution(user_input):
    model = joblib.load(MODEL_PATH)

    preprocessor = model.named_steps["preprocessor"]
    regressor = model.named_steps["model"]

    # Prepare user input
    X_user = pd.DataFrame([user_input])

    # Transform user input
    X_transformed = preprocessor.transform(X_user)

    # ✅ FORCE dense array (THIS FIXES THE ERROR)
    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()

    X_transformed = X_transformed.flatten()

    feature_names = preprocessor.get_feature_names_out()
    importances = regressor.feature_importances_

    # Safety alignment
    min_len = min(len(feature_names), len(importances), len(X_transformed))
    feature_names = feature_names[:min_len]
    importances = importances[:min_len]
    X_transformed = X_transformed[:min_len]

    # Contribution calculation
    contributions = np.abs(X_transformed * importances)

    df = pd.DataFrame({
        "feature": feature_names,
        "contribution": contributions
    })

    # Group mapping
    def map_group(feature):
        if "Transport" in feature or "Vehicle" in feature or "Air" in feature:
            return "Transport"
        if "Heating" in feature or "Energy" in feature or "Cooking" in feature:
            return "Energy"
        if "Diet" in feature or "Body" in feature or "Shower" in feature or "Social" in feature:
            return "Lifestyle"
        if "Grocery" in feature or "Clothes" in feature or "Internet" in feature or "TV" in feature:
            return "Consumption"
        if "Waste" in feature or "Recycling" in feature:
            return "Waste"
        return "Other"

    df["group"] = df["feature"].apply(map_group)

    result = df.groupby("group")["contribution"].sum()

    # ✅ SAFE normalization
    total = result.sum()
    if total != 0:
        result = result / total

    return result.sort_values(ascending=False)

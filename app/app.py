import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

# Page Config
st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🩺",
    layout="wide"
)

# Load Assets
BASE_DIR = Path(__file__).resolve().parent.parent

model = joblib.load(BASE_DIR / "models" / "final_model.pkl")
scaler = joblib.load(BASE_DIR / "models" / "scaler.pkl")
feature_names = joblib.load(BASE_DIR / "models" / "feature_names.pkl")
feature_ranges = joblib.load(BASE_DIR / "models" / "feature_ranges.pkl")

# App Title
st.title("🩺 Breast Cancer Prediction System")

st.markdown(
    """
    Predict whether a breast tumor is *Benign* or *Malignant*
    using a trained machine learning model.
    """ )

# Layout
col1, col2, col3 = st.columns([2, 1.5, 1])

# Feature Inputs
user_input = {}

with col1:
    st.subheader("Patient Features")
    for feature in feature_names:
        user_input[feature] = st.slider(
        feature,
        min_value=float(feature_ranges[feature]["min"]),
        max_value=float(feature_ranges[feature]["max"]),
        value=float(feature_ranges[feature]["mean"])
    )

# Convert Input
input_df = pd.DataFrame([user_input])

# Prediction
scaled_input = scaler.transform(input_df)

prediction = model.predict(scaled_input)[0]

prediction_prob = model.predict_proba(scaled_input)[0]

malignant_probability = prediction_prob[1] * 100

# Top Features Comparison
with col2:
    st.subheader("Top Features Comparison")
    if hasattr(model, "feature_importances_"):
        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": model.feature_importances_})
        top_features = (importance_df.sort_values("Importance", ascending=False).head(5))
        fig, ax = plt.subplots(figsize=(6,4))
        ax.barh(top_features["Feature"],top_features["Importance"])
        ax.set_title("Most Important Features")
        st.pyplot(fig)
    else:
        st.info("Feature importance is only available for tree-based models.")
         
    
    

# Prediction Results
with col3:
    st.subheader("Prediction Result")
    if prediction == 1:
         st.error("Malignant")
    else:
        st.success("Benign")
    st.metric(label="Malignant Probability", value=f"{malignant_probability:.2f}%")
    st.markdown("---")
    st.write("Model Confidence")
    st.progress(min(int(malignant_probability), 100))

    

          
    
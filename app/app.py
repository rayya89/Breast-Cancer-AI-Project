import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

# Page Config
st.set_page_config(
    page_title="AI Breast Cancer Prediction",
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
st.title("🩺 AI Breast Cancer Risk Assessment")

st.markdown(
    """
    This application uses a trained Random Forest model to assess
    the likelihood of breast cancer based on cell nucleus measurements.
    """ )

# Feature Inputs
user_input = {}

# Features Sidebar
with st.sidebar:
    st.header("Patient Measurements")
    for feature in feature_names:
        user_input[feature] = st.slider(
            feature,
            min_value=float(feature_ranges[feature]["min"]),
            max_value=float(feature_ranges[feature]["max"]),
            value=float(feature_ranges[feature]["mean"]))
    st.sidebar.info("Adjust the patient measurements and review the predicted malignancy risk.")

# Create DataFrame
input_df = pd.DataFrame([user_input])

# Apply Scaling
scaled_input = scaler.transform(input_df)

# Prediction
prediction = model.predict(scaled_input)[0]

prediction_prob = model.predict_proba(scaled_input)[0]

malignant_probability = prediction_prob[1] * 100

# Risk Level
if malignant_probability < 30:
    risk_level = "Low Risk"
    bg_color = "#d4edda"

elif malignant_probability < 70:
    risk_level = "Moderate Risk"
    bg_color = "#fff3cd"

else:
    risk_level = "High Risk"
    bg_color = "#f8d7da"

# Tabs
tab1, tab2, tab3 = st.tabs(["Clinical Assessment","Diagnostic Feature Analysis","Model Information"])

# TAB 1 - Clinical Assessment
with tab1:
    st.subheader("Clinical Risk Assessment")
    st.markdown( f"""
        <div style="
            padding:25px;
            border-radius:15px;
            background-color:{bg_color};
            text-align:center;
        ">
            <h2>{risk_level}</h2>
            <h3>Estimated Malignancy Risk</h3>
            <h1>{malignant_probability:.1f}%</h1>
        </div>
        """,
        unsafe_allow_html=True)
    st.write("")
    if prediction == 1:
        st.error("🔴 Predicted Diagnosis: Malignant")
    else:
        st.success("🟢 Predicted Diagnosis: Benign")
    st.metric(label="Malignant Probability",value=f"{malignant_probability:.2f}%")
    st.progress(int(malignant_probability))
    st.info("""
        This prediction is generated using a trained Random Forest
        machine learning model based on breast cancer diagnostic features.
        """)
    
# TAB 2 - Diagnostic Feature Analysis
with tab2:
    st.subheader("Diagnostic Feature Analysis")
    st.write("""
        This section explains which diagnostic features have the
        greatest influence on the model and shows the current
        patient values for the most important features.
        """)
    # Feature Importance
    importance_df = pd.DataFrame({"Feature": feature_names, "Importance": model.feature_importances_})
    importance_df = (importance_df.sort_values(by="Importance", ascending=False))
    top_features = importance_df.head(10)
    st.markdown("### Model Feature Importance")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top_features["Feature"][::-1],top_features["Importance"][::-1])
    ax.set_title("Top Features Influencing the Model")
    ax.set_xlabel("Importance Score")
    st.pyplot(fig)

    # Patient-Specific Analysis
    st.markdown("### Patient-Specific Analysis")
    patient_df = pd.DataFrame({
        "Feature": top_features["Feature"],
        "Patient Value": [user_input[f] for f in top_features["Feature"]]})
    st.dataframe( patient_df, use_container_width=True)

    # Top Features Comparison
    st.markdown("### Top Features Comparison")
    comparison_df = pd.DataFrame({
        "Feature": top_features["Feature"],
        "Patient Value": [
            user_input[f]
            for f in top_features["Feature"]],
        "Average Value": [
            feature_ranges[f]["mean"]
            for f in top_features["Feature"]]})
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    x = np.arange(len(comparison_df))
    width = 0.4
    ax2.bar( x - width/2, comparison_df["Patient Value"], width, label="Patient")
    ax2.bar( x + width/2, comparison_df["Average Value"], width, label="Dataset Average")
    ax2.set_xticks(x)
    ax2.set_xticklabels( comparison_df["Feature"], rotation=45, ha="right")
    ax2.set_ylabel("Value")
    ax2.set_title("Patient Measurements vs Dataset Average")
    ax2.legend()
    plt.tight_layout()
    st.pyplot(fig2)

    # Clinical Interpretation
    st.markdown("### Clinical Interpretation")
    st.info(f"""
        The model identified the above features as the most influential
        variables in the prediction process. The comparison chart shows
        how the current patient measurements differ from the average
        values observed in the dataset.

        Current estimated malignancy risk: {malignant_probability:.1f}%.
        """)
    

# TAB 3 - Model Information
with tab3:
    st.subheader("Model Overview")
    st.markdown(
        """
        **Model Type:** Random Forest Classifier

        **Purpose:** Breast Cancer Risk Assessment

        **Input Features:** 30 Diagnostic Features

        **Preprocessing:** StandardScaler

        **Output:** Benign or Malignant Prediction
        """)
    st.subheader("Feature Summary")
    st.write(f"The model evaluates {len(feature_names)} diagnostic features extracted from breast cancer measurements.")
    feature_df = pd.DataFrame({"Feature Name": feature_names})
    st.dataframe(feature_df, use_container_width=True)

# Footer
st.markdown("---")

st.caption(
    """
    Disclaimer: This application is intended for educational purposes only.
    Predictions are generated by a machine learning model and should not be used
    as a substitute for professional medical advice, diagnosis, or treatment.
    """
)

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
model_metrics = joblib.load(BASE_DIR / "models" / "model_metrics.pkl")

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
    #Feature Impact Ranking (Top 5 + Cumulative %)
    st.markdown("## 📊 Feature Impact Ranking")
    st.write("""
        This section highlights the diagnostic features that contribute
        most strongly to the model's decision-making process.
        """)
    # Compute feature importance as percentage
    importances = model.feature_importances_
    # Normalize to percentage
    importances_percent = (importances / importances.sum()) * 100
    importance_df = pd.DataFrame({"Feature": feature_names,"Importance (%)": importances_percent})
    top_features = (importance_df.sort_values(by="Importance (%)", ascending=False).head(10))
    # Sort and take Top 5
    top5 = importance_df.sort_values(by="Importance (%)", ascending=False).head(5).reset_index(drop=True)
    # Bar Chart (Top 5 Importance)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(top5["Feature"],top5["Importance (%)"],color="royalblue")
    ax.set_title("Top 5 Feature Importance (Normalized)")
    ax.set_ylabel("Importance (%)")
    ax.set_xlabel("Feature")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    st.pyplot(fig)
    st.markdown("---")

   # Top Features Comparison - Normalized Bar Chart
    st.markdown("## 📈 Diagnostic Feature Comparison")
    # Create comparison dataframe
    comparison_df = pd.DataFrame({
    "Feature": top_features["Feature"],
    "Patient Value": [ user_input[f] for f in top_features["Feature"]],
    "Average Value": [ feature_ranges[f]["mean"] for f in top_features["Feature"]]})
    # Avoid division errors
    comparison_df["Relative (%)"] = (comparison_df["Patient Value"] / comparison_df["Average Value"]) * 100
    # Bar Chart Visualization
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(comparison_df))
    width = 0.5
    # Patient values
    ax.bar(x,comparison_df["Relative (%)"],width,label="Patient (% of Average)",color="royalblue")
    # Dataset average reference line (100%)
    ax.axhline(y=100,linestyle="--",color="red",label="Dataset Average (100%)")
    # Labels
    ax.set_xticks(x)
    ax.set_xticklabels(comparison_df["Feature"],rotation=45,ha="right")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Patient vs Dataset Average (Normalized Comparison)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    st.markdown("---")

    # Final AI Medical Summary
    st.markdown("## 🧠 AI Medical Summary Report")
    # Collect deviations
    deviations = []
    for _, row in comparison_df.iterrows():
        feature = row["Feature"]
        patient = row["Patient Value"]
        avg = row["Average Value"]
        if avg != 0:
            diff_percent = ((patient - avg) / avg) * 100
        else:
            diff_percent = 0
        deviations.append((feature, diff_percent))
    # Sort by strongest influence
    deviations.sort(key=lambda x: abs(x[1]), reverse=True)
    # Top 3 contributing features
    top_3 = deviations[:3]
    high_risk_features = [f"{f} ({d:.1f}%)" for f, d in top_3 if d > 0]
    low_risk_features = [f"{f} ({d:.1f}%)" for f, d in top_3 if d <= 0]
    # Prediction label
    if prediction == 1:
        diagnosis = "Malignant"
        risk_text = "high risk of malignancy"
    else:
        diagnosis = "Benign"
        risk_text = "low risk of malignancy"
    # malignant_probability assumed already calculated
    risk_score = malignant_probability
    # Build summary text
    summary_text = f"""
The AI model predicts that the tumor is **{diagnosis}**, indicating a {risk_text}.

Estimated malignancy probability: **{risk_score:.1f}%**.
"""

    # Add contributing factors
    summary_text += "\n\n#### Key Contributing Features:\n"
    summary_text += f"""

The prediction was primarily influenced by deviations in the diagnostic features listed above. Features with larger deviations from the dataset average may contribute more strongly to the model's assessment.
"""
    if high_risk_features or low_risk_features:
        for f in high_risk_features:
            summary_text += f"- 🔴 {f} (above average)\n"
        for f in low_risk_features:
            summary_text += f"- 🟢 {f} (below average)\n"
    else:
        summary_text += "- All features are within normal range compared to the dataset.\n"
    st.markdown(summary_text)
    

# TAB 3 - Model Information
with tab3:
    st.markdown("## ℹ️ Model Information")
    st.write("""
    This section provides an overview of the machine learning model,
    preprocessing pipeline, and diagnostic features used in the prediction process.
    """)
    # Model Metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Model Type", "Random Forest")
    with col2:
        st.metric("Number of Features", len(feature_names))
    with col3:
        st.metric("Prediction Classes", "2")
    col4, col5 = st.columns(2)
    with col4:
        st.metric("Accuracy",f"{model_metrics['accuracy'] * 100:.1f}%")
    with col5:
        st.metric("ROC-AUC",f"{model_metrics['roc_auc']:.3f}")
    st.markdown("---")
    # Model Overview
    st.markdown("### Model Overview")
    st.markdown("""
    - **Purpose:** Breast Cancer Risk Assessment
    - **Algorithm:** Random Forest Classifier
    - **Preprocessing:** StandardScaler
    - **Input:** Diagnostic cell nucleus measurements
    - **Output:** Benign or Malignant prediction
    - **Prediction Output:** Probability score and risk assessment
    """)

    st.markdown("---")
    # Feature Information
    st.markdown("### Diagnostic Features")

    st.write(
        f"The model evaluates **{len(feature_names)} diagnostic features** "
        "derived from breast cancer cell nucleus measurements."
    )

    feature_df = pd.DataFrame({
        "Feature Name": feature_names
    })

    st.dataframe(feature_df, use_container_width=True)

    st.markdown("---")
    # Model Notes
    st.markdown("### Model Notes")

    st.info("""
    The prediction is generated using a supervised machine learning model
    trained on historical breast cancer diagnostic data.

    Feature importance values indicate which variables generally have the
    greatest influence on the model's decision-making process.

    This tool is intended for educational and demonstration purposes only
    and should not be used as a substitute for professional medical diagnosis.
    """)

# Footer
st.markdown("---")

st.caption(
    """
    Disclaimer: This application is intended for educational purposes only.
    Predictions are generated by a machine learning model and should not be used
    as a substitute for professional medical advice, diagnosis, or treatment.
    """
)

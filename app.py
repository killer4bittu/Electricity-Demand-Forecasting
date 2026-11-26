
import streamlit as st
import pandas as pd
import joblib
import os
from datetime import date

# Page configuration
st.set_page_config(
    page_title="Electricity Demand Forecasting",
    page_icon="⚡",
    layout="wide"
)

# Load trained model
MODEL_PATH = "models/best_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# Dashboard heading
st.title("⚡ Electricity Demand Forecasting System")
st.write(
    "Machine Learning Based Electricity Demand Prediction "
    "Using Random Forest"
)

st.divider()

# Model information
st.subheader("Model Performance")

c1, c2, c3 = st.columns(3)

c1.metric("Best Model", "Random Forest")
c2.metric("R² Score", "0.9751")
c3.metric("MAE", "1815.76")

st.divider()

# Prediction section
st.header("Electricity Demand Prediction")

st.write("Enter the required information below.")

col1, col2 = st.columns(2)

with col1:
    selected_date = st.date_input(
        "Select Prediction Date",
        value=date.today()
    )

    hour = st.slider(
        "Hour of Day",
        min_value=0,
        max_value=23,
        value=12
    )

    max_temp = st.number_input(
        "Maximum Temperature",
        value=30.0,
        step=0.5
    )

with col2:
    demand_lag_1 = st.number_input(
        "Previous Hour Demand",
        min_value=0.0,
        value=130000.0
    )

    demand_lag_24 = st.number_input(
        "Demand 24 Hours Ago",
        min_value=0.0,
        value=125000.0
    )

    rolling_mean = st.number_input(
        "24-Hour Rolling Average Demand",
        min_value=0.0,
        value=128000.0
    )

# Calculate date features
day_of_week = selected_date.weekday()
is_weekend = 1 if day_of_week >= 5 else 0

# Prepare model input
input_data = pd.DataFrame([{
    "Year": selected_date.year,
    "Month": selected_date.month,
    "Hour": hour,
    "Day": selected_date.day,
    "DayOfWeek": day_of_week,
    "IsWeekend": is_weekend,
    "max_temp": max_temp,
    "Demand_Lag_1": demand_lag_1,
    "Demand_Lag_24": demand_lag_24,
    "Rolling_Mean_24": rolling_mean
}])

st.divider()

# Prediction button
if st.button("Predict Electricity Demand", type="primary"):

    try:
        prediction = model.predict(input_data)[0]

        st.success("Prediction Generated Successfully!")

        st.subheader("Predicted Electricity Demand")

        st.metric(
            "Predicted Demand",
            f"{prediction:,.2f}"
        )

        st.write("Input features used for prediction:")
        st.dataframe(input_data, use_container_width=True)

    except Exception as e:
        st.error(f"Prediction error: {e}")

# Results section
st.divider()

st.header("Project Results and Visualizations")

graphs = [
    ("actual_vs_predicted.png", "Actual vs Predicted"),
    ("model_comparison.png", "Model Comparison"),
    ("feature_importance.png", "Feature Importance"),
    ("prediction_errors.png", "Prediction Errors")
]

for filename, title in graphs:

    filepath = os.path.join("results", filename)

    if os.path.exists(filepath):
        st.subheader(title)
        st.image(filepath, use_container_width=True)

st.divider()

st.caption(
    "Electricity Demand Forecasting | "
    "Machine Learning Project | Random Forest"
)

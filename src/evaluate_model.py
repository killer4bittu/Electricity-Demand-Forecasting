
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load data and trained model
data = pd.read_csv(
    os.path.join(BASE_DIR, "results", "processed_electricity.csv")
)

model = joblib.load(
    os.path.join(BASE_DIR, "models", "best_model.pkl")
)

# Features and target
features = [
    "Year", "Month", "Hour", "Day",
    "DayOfWeek", "IsWeekend", "max_temp",
    "Demand_Lag_1", "Demand_Lag_24",
    "Rolling_Mean_24"
]

target = "National Hourly Demand"

X = data[features]
y = data[target]

# Same chronological test split used during training
split_index = int(len(data) * 0.8)

X_test = X.iloc[split_index:]
y_test = y.iloc[split_index:]

# Predictions
predictions = model.predict(X_test)

# Evaluation metrics
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("FINAL MODEL EVALUATION")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# Create results folder
results_folder = os.path.join(BASE_DIR, "results")
os.makedirs(results_folder, exist_ok=True)

# Save predictions
prediction_data = pd.DataFrame({
    "Actual Demand": y_test.values,
    "Predicted Demand": predictions
})

prediction_data.to_csv(
    os.path.join(results_folder, "test_predictions.csv"),
    index=False
)

# Graph 1: Actual vs Predicted
plt.figure(figsize=(12, 5))

plt.plot(
    y_test.values[:200],
    label="Actual Demand"
)

plt.plot(
    predictions[:200],
    label="Predicted Demand"
)

plt.title("Actual vs Predicted Electricity Demand")
plt.xlabel("Test Data Hours")
plt.ylabel("Electricity Demand")
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(results_folder, "actual_vs_predicted.png")
)
plt.close()

# Graph 2: Model Comparison
comparison = pd.read_csv(
    os.path.join(results_folder, "model_comparison.csv")
)

plt.figure(figsize=(9, 5))

plt.bar(comparison["Model"], comparison["MAE"])

plt.title("Comparison of Machine Learning Models")
plt.xlabel("Models")
plt.ylabel("Mean Absolute Error")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    os.path.join(results_folder, "model_comparison.png")
)
plt.close()

# Graph 3: Feature Importance
if hasattr(model, "feature_importances_"):

    importance = pd.Series(
        model.feature_importances_,
        index=features
    ).sort_values()

    plt.figure(figsize=(9, 6))

    importance.plot(kind="barh")

    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance")
    plt.tight_layout()

    plt.savefig(
        os.path.join(results_folder, "feature_importance.png")
    )

    plt.close()

# Graph 4: Prediction Error Distribution
errors = y_test.values - predictions

plt.figure(figsize=(9, 5))

plt.hist(errors, bins=50)

plt.title("Prediction Error Distribution")
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(
    os.path.join(results_folder, "prediction_errors.png")
)

plt.close()

print("\nALL GRAPHS CREATED SUCCESSFULLY!")
print("Check the results folder.")

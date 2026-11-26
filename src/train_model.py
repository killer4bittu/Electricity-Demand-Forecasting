
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("ELECTRICITY DEMAND FORECASTING")
print("MACHINE LEARNING MODEL TRAINING STARTED")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

data_path = os.path.join(
    BASE_DIR, "results", "processed_electricity.csv"
)

data = pd.read_csv(data_path)

# Select input features
features = [
    "Year",
    "Month",
    "Hour",
    "Day",
    "DayOfWeek",
    "IsWeekend",
    "max_temp",
    "Demand_Lag_1",
    "Demand_Lag_24",
    "Rolling_Mean_24"
]

target = "National Hourly Demand"

X = data[features]
y = data[target]

# Split chronologically: earlier data for training,
# later data for testing.
split_index = int(len(data) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))

# Define models
models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=20,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=80,
        max_depth=20,
        random_state=42,
        n_jobs=-1
    )
}

results = []
trained_models = {}

# Train and evaluate each model
for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    trained_models[name] = model

    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

# Compare models
results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

# Select model with lowest MAE
best_model_name = results_df.loc[
    results_df["MAE"].idxmin(), "Model"
]

best_model = trained_models[best_model_name]

# Save best model
model_folder = os.path.join(BASE_DIR, "models")
os.makedirs(model_folder, exist_ok=True)

joblib.dump(
    best_model,
    os.path.join(model_folder, "best_model.pkl")
)

# Save evaluation results
results_folder = os.path.join(BASE_DIR, "results")

results_df.to_csv(
    os.path.join(results_folder, "model_comparison.csv"),
    index=False
)

print("\nBEST MODEL:", best_model_name)
print("Best model saved successfully!")
print("MODEL TRAINING COMPLETED!")

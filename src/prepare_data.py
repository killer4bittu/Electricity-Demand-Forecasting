
import pandas as pd
import os

print("ELECTRICITY DEMAND FORECASTING")
print("DATA PREPROCESSING STARTED")

# Project folder
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load datasets
electricity_path = os.path.join(
    BASE_DIR, "dataset", "hourlyLoadDataIndia.xlsx"
)

temperature_path = os.path.join(
    BASE_DIR, "dataset", "monthly_temp.xlsx"
)

electricity = pd.read_excel(electricity_path)
temperature = pd.read_excel(temperature_path)

# Clean column names
electricity.columns = electricity.columns.str.strip()
temperature.columns = temperature.columns.str.strip()

# Convert datetime
electricity["datetime"] = pd.to_datetime(
    electricity["datetime"]
)

# Extract time features
electricity["Year"] = electricity["datetime"].dt.year
electricity["Month"] = electricity["datetime"].dt.month
electricity["Hour"] = electricity["datetime"].dt.hour
electricity["Day"] = electricity["datetime"].dt.day
electricity["DayOfWeek"] = electricity["datetime"].dt.dayofweek
electricity["IsWeekend"] = (
    electricity["DayOfWeek"] >= 5
).astype(int)

# Convert temperature month names to numbers
month_map = {
    "Jan": 1, "Feb": 2, "Mar": 3,
    "Apr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Aug": 8, "Sep": 9,
    "Oct": 10, "Nov": 11, "Dec": 12
}

temperature["Month"] = (
    temperature["Month"].astype(str).str.strip().str[:3].str.title()
)
temperature["Month"] = temperature["Month"].map(month_map)

# Merge temperature with electricity data
data = pd.merge(
    electricity,
    temperature[["Year", "Month", "max_temp"]],
    on=["Year", "Month"],
    how="left"
)

# Select prediction target
target = "National Hourly Demand"

# Sort by date
data = data.sort_values("datetime").reset_index(drop=True)

# Create historical demand features
data["Demand_Lag_1"] = data[target].shift(1)
data["Demand_Lag_24"] = data[target].shift(24)

data["Rolling_Mean_24"] = (
    data[target].shift(1).rolling(window=24).mean()
)

# Remove rows with missing feature values
data = data.dropna().reset_index(drop=True)

# Save processed dataset
output_folder = os.path.join(BASE_DIR, "results")
os.makedirs(output_folder, exist_ok=True)

output_path = os.path.join(
    output_folder, "processed_electricity.csv"
)

data.to_csv(output_path, index=False)

print("\nDATA PREPROCESSING COMPLETED!")
print("Dataset shape:", data.shape)
print("\nFirst five rows:")
print(data.head())

print("\nProcessed dataset saved at:")
print(output_path)

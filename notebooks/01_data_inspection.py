
import pandas as pd

print("======================================")
print(" ELECTRICITY DEMAND FORECASTING")
print(" DATASET INSPECTION")
print("======================================")

# Load electricity demand dataset
electricity = pd.read_excel(
    "dataset/hourlyLoadDataIndia.xlsx"
)

# Load temperature dataset
temperature = pd.read_excel(
    "dataset/monthly_temp.xlsx"
)

# Display electricity dataset information
print("\n--- ELECTRICITY DATA ---")

print("\nFirst 5 rows:")
print(electricity.head())

print("\nDataset shape:")
print(electricity.shape)

print("\nColumn names:")
print(electricity.columns.tolist())

print("\nMissing values:")
print(electricity.isnull().sum())

# Display temperature dataset information
print("\n--- TEMPERATURE DATA ---")

print(temperature.head())

print("\nTemperature columns:")
print(temperature.columns.tolist())

print("\n======================================")
print(" DATA INSPECTION COMPLETED")
print("======================================")


import pandas as pd

# Load dataset
df = pd.read_csv("data/sales.csv")

# Convert date column
df["date"] = pd.to_datetime(df["date"])

# Sort data
df = df.sort_values(
    ["product", "date"]
).reset_index(drop=True)

# Previous day's sales
df["lag_1"] = df.groupby(
    "product"
)["units_sold"].shift(1)

# Sales from 7 days ago
df["lag_7"] = df.groupby(
    "product"
)["units_sold"].shift(7)

# Previous 7-day average
df["rolling_avg_7"] = df.groupby(
    "product"
)["units_sold"].transform(
    lambda x: x.shift(1).rolling(7).mean()
)

# Remove missing values
df = df.dropna().reset_index(drop=True)
df = df.sort_values("date").reset_index(drop=True)

# Display results
print("\nFeature Engineering Results")

print(
    df[
        [
            "date",
            "product",
            "units_sold",
            "lag_1",
            "lag_7",
            "rolling_avg_7"
        ]
    ].head(15)
)

# Save new dataset
df.to_csv(
    "data/sales_features.csv",
    index=False
)

print("\nFeature engineering completed!")
print("New dataset saved successfully!")
print("\nDataset Columns:")
print(df.columns.tolist())

print("\nDataset Preview:")
print(df.head())

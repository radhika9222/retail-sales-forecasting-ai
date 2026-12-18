import pandas as pd
import numpy as np

# Generate reproducible random values
np.random.seed(42)

# Create 365 dates
dates = pd.date_range(
    start="2025-01-01",
    periods=365,
    freq="D"
)

products = ["Laptop", "Mobile"]

all_data = []

for product in products:

    for i, date in enumerate(dates):

        # Product base sales
        if product == "Laptop":
            base_sales = 10
            price = 45000
        else:
            base_sales = 20
            price = 15000

        # Weekly sales pattern
        weekly_pattern = 3 * np.sin(2 * np.pi * i / 7)

        # Gradual sales growth
        trend = i * 0.02

        # Random promotion
        promotion = np.random.choice([0, 1], p=[0.7, 0.3])

        promotion_effect = promotion * 5

        # Random variation
        noise = np.random.normal(0, 2)

        # Calculate sales
        units_sold = (
            base_sales
            + weekly_pattern
            + trend
            + promotion_effect
            + noise
        )

        units_sold = max(0, round(units_sold))

        all_data.append({
            "date": date,
            "product": product,
            "units_sold": units_sold,
            "price": price,
            "promotion": promotion
        })

# Convert records into DataFrame
df = pd.DataFrame(all_data)

# Save dataset
df.to_csv("data/sales.csv", index=False)

print("New sales dataset created!")
print(df.head())

print("\nTotal records:", len(df))
print("\nProduct-wise sales:")
print(df.groupby("product")["units_sold"].sum())

import pandas as pd
import numpy as np

# Load existing sales data
df = pd.read_csv("data/sales.csv")

df["date"] = pd.to_datetime(df["date"])

# Reproducible random numbers
np.random.seed(42)

new_records = []

products = {
    "Laptop": {
        "base_sales": 15,
        "price": 45000
    },
    "Mobile": {
        "base_sales": 25,
        "price": 15000
    }
}

# Generate synthetic 2026 sales
dates = pd.date_range(
    start="2026-01-01",
    end="2026-12-17",
    freq="D"
)

for product, details in products.items():

    for date in dates:

        promotion = np.random.choice([0, 1])

        sales = (
            details["base_sales"]
            + np.random.randint(-4, 5)
            + (promotion * 3)
        )

        sales = max(1, sales)

        new_records.append({
            "date": date,
            "product": product,
            "units_sold": sales,
            "price": details["price"],
            "promotion": promotion
        })

# Convert to DataFrame
new_df = pd.DataFrame(new_records)

# Combine old and new data
combined_df = pd.concat(
    [df, new_df],
    ignore_index=True
)

# Sort data
combined_df = combined_df.sort_values(
    ["date", "product"]
).reset_index(drop=True)

# Save updated dataset
combined_df.to_csv(
    "data/sales.csv",
    index=False
)

print("Synthetic 2026 sales data generated!")

print("\nUpdated dataset:")
print(combined_df.groupby("product").agg(
    records=("units_sold", "count"),
    first_date=("date", "min"),
    last_date=("date", "max")
))


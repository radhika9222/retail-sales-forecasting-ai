import pandas as pd
import matplotlib.pyplot as plt

# Load sales dataset
df = pd.read_csv("data/sales.csv")

# Convert date column
df["date"] = pd.to_datetime(df["date"])

# Sort data
df = df.sort_values("date")

# Display first five records
print("\nFirst five records:")
print(df.head())

# Total sales
total_sales = df["units_sold"].sum()

print("\nTotal units sold:", total_sales)

# Average sales
average_sales = df["units_sold"].mean()

print("Average daily record sales:", average_sales)

# Product-wise sales
product_sales = df.groupby(
    "product"
)["units_sold"].sum()

print("\nProduct-wise sales:")
print(product_sales)

# Monthly sales
df["month"] = df["date"].dt.month

monthly_sales = df.groupby(
    "month"
)["units_sold"].sum()

print("\nMonthly sales:")
print(monthly_sales)

# Visualize product sales
product_sales.plot(
    kind="bar",
    title="Product-wise Sales Analysis"
)

plt.xlabel("Product")
plt.ylabel("Units Sold")

plt.tight_layout()
plt.show()
print("\nSales Statistics by Product:")

print(
    df.groupby("product")["units_sold"].agg(
        ["count", "mean", "min", "max", "std"]
    )
)

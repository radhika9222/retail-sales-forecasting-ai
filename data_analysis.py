
import pandas as pd

# Load sales dataset
df = pd.read_csv("data/sales.csv")

# Display complete dataset
print("SALES DATA:")
print(df)

# Display first 5 records
print("\nFIRST 5 RECORDS:")
print(df.head())

# Display dataset information
print("\nDATASET INFORMATION:")
print(df.info())

# Display statistical summary
print("\nSTATISTICAL SUMMARY:")
print(df.describe())

# Calculate total units sold
total_sales = df["units_sold"].sum()
print("\nTotal units sold:", total_sales)

# Calculate product-wise sales
product_sales = df.groupby("product")["units_sold"].sum()
print("\nProduct-wise sales:")
print(product_sales)
# df["units_sold"].mean()
# df["units_sold"].max()
# df["units_sold"].min()
# Calculate average units sold
average_sales = df["units_sold"].mean()
print("\nAverage sales:", average_sales)

# Find maximum units sold
maximum_sales = df["units_sold"].max()
print("Maximum sales:", maximum_sales)

# Find minimum units sold
minimum_sales = df["units_sold"].min()
print("Minimum sales:", minimum_sales)
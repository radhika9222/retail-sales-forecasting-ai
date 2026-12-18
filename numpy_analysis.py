import pandas as pd
import numpy as np

# Load sales dataset
df = pd.read_csv("data/sales.csv")

# Convert sales column into NumPy array
sales = np.array(df["units_sold"])

print("Sales Array:")
print(sales)

# Calculate total sales
print("\nTotal Sales:", np.sum(sales))

# Calculate average sales
print("Average Sales:", np.mean(sales))

# Find maximum sales
print("Maximum Sales:", np.max(sales))

# Find minimum sales
print("Minimum Sales:", np.min(sales))

# Calculate sales after increasing each value by 10%
increased_sales = sales * 1.10

print("\nSales after 10% increase:")
print(increased_sales)

# Check array dimensions
print("\nArray Shape:", sales.shape)
print("Array Dimensions:", sales.ndim)
sales = np.array([5, 6, 8, 7, 10])

print(sales * 2)
# Exercise 1
print(sales * 2)

# Exercise 2
print(np.sum(sales > 10))

# Exercise 3
print(np.sum(sales[sales > 10]))
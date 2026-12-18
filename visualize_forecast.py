import pandas as pd
import matplotlib.pyplot as plt

# Load forecast data
df = pd.read_csv("data/seven_day_forecast.csv")

# Convert date column
df["date"] = pd.to_datetime(df["date"])

# Separate products
laptop = df[df["product"] == "Laptop"]
mobile = df[df["product"] == "Mobile"]

# Create chart
plt.figure(figsize=(10, 5))

# Plot Laptop sales
plt.plot(
    laptop["date"],
    laptop["predicted_sales"],
    marker="o",
    label="Laptop Sales"
)

# Plot Mobile sales
plt.plot(
    mobile["date"],
    mobile["predicted_sales"],
    marker="o",
    label="Mobile Sales"
)

# Add chart details
plt.title("Seven-Day Sales Forecast")
plt.xlabel("Date")
plt.ylabel("Predicted Units Sold")

plt.legend()
plt.grid(True)

plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig("data/seven_day_forecast.png")
# Display chart
plt.show()


import pandas as pd
import numpy as np
import torch

from train import SalesPredictionModel

# Load sales dataset
df = pd.read_csv("data/sales.csv")

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date")

# Load trained model
model = SalesPredictionModel()

model.load_state_dict(
    torch.load(
        "models/sales_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

# Load saved scaler
scaler = np.load("models/scaler.npz")

mean = scaler["mean"]
std = scaler["std"]

# Find latest date
last_date = df["date"].max()

# Generate next seven dates
future_dates = pd.date_range(
    start=last_date + pd.Timedelta(days=1),
    periods=7
)

# Product mapping
products = {
    "Laptop": 0,
    "Mobile": 1
}

forecast_results = []

# Generate predictions
for product, product_id in products.items():

    # Get latest product information
    product_data = df[df["product"] == product]

    latest_price = product_data["price"].iloc[-1]
    latest_promotion = product_data["promotion"].iloc[-1]

    for future_date in future_dates:

        day_of_week = future_date.dayofweek
        day_of_year = future_date.dayofyear

        # Prepare model input
        input_data = np.array([[
            product_id,
            latest_price,
            latest_promotion,
            day_of_week,
            day_of_year
        ]], dtype=np.float32)

        # Normalize input
        input_data = (input_data - mean) / std

        # Convert to PyTorch tensor
        input_tensor = torch.tensor(input_data)

        # Predict sales
        with torch.no_grad():
            prediction = model(input_tensor)

        predicted_sales = prediction.item()

        forecast_results.append({
            "date": future_date.date(),
            "product": product,
            "predicted_sales": round(
                max(0, predicted_sales), 2
            )
        })

# Create DataFrame
forecast_df = pd.DataFrame(forecast_results)

print("\n7-DAY SALES FORECAST")
print("====================")
print(forecast_df)

# Save forecast
forecast_df.to_csv(
    "data/seven_day_forecast.csv",
    index=False
)

print("\nForecast saved successfully!")


import pandas as pd
import numpy as np
import torch
import torch.nn as nn


# 1. Define the advanced neural network
class AdvancedSalesModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(8, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.network(x)


# 2. Load the trained model
model = AdvancedSalesModel()

model.load_state_dict(
    torch.load(
        "models/advanced_sales_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()


# 3. Load the feature scaler
scaler = np.load("models/advanced_scaler.npz")

mean = scaler["mean"]
std = scaler["std"]


# 4. Load historical sales data
df = pd.read_csv("data/sales.csv")

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(["product", "date"])


# 5. Product encoding
product_mapping = {
    "Laptop": 0,
    "Mobile": 1
}


# 6. Prepare forecasting
forecast_results = []


last_date = df["date"].max()
last_date = pd.to_datetime(df["date"]).max()

print("Latest historical date:", last_date)

future_dates = pd.date_range(
    start=last_date + pd.Timedelta(days=1),
    periods=7
)
print("LATEST HISTORICAL DATE:", last_date)

print("\nLatest historical sales date:", last_date)
print("Latest historical sales date:", last_date)

for product, product_id in product_mapping.items():

    product_df = df[
        df["product"] == product
    ].sort_values("date")

    history = product_df["units_sold"].tolist()

    last_price = product_df["price"].iloc[-1]

    # Assume no promotion in future
    future_promotion = 0

    # Predict the next seven days
    for day in range(1, 8):

        forecast_date = last_date + pd.Timedelta(days=day)

        lag_1 = history[-1]
        lag_7 = history[-7]

        rolling_avg_7 = np.mean(history[-7:])

        features = np.array([[
            product_id,
            last_price,
            future_promotion,
            forecast_date.day_of_week,
            forecast_date.day_of_year,
            lag_1,
            lag_7,
            rolling_avg_7
        ]], dtype=np.float32)

        # Normalize features
        features = (features - mean) / std

        input_tensor = torch.tensor(
            features,
            dtype=torch.float32
        )

        # Predict sales
        with torch.no_grad():
            prediction = model(input_tensor).item()

        prediction = max(0, prediction)

        # Store forecast
        forecast_results.append({
            "date": forecast_date,
            "product": product,
            "predicted_sales": round(prediction, 2)
        })

        # Update history for next prediction
        history.append(prediction)


# 7. Save forecast results
forecast_df = pd.DataFrame(forecast_results)

forecast_df.to_csv(
    "data/advanced_seven_day_forecast.csv",
    index=False
)

print("\nAdvanced Seven-Day Sales Forecast")

print(forecast_df)

print("\nForecast saved successfully!")

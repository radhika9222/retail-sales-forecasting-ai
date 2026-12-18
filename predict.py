import torch
import torch.nn as nn
import numpy as np
import pandas as pd

from pathlib import Path

# Get project directory
BASE_DIR = Path(__file__).resolve().parent

# Define the same neural network architecture
class SalesPredictionModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(5, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.network(x)


# Create model
model = SalesPredictionModel()

# Load saved model weights
model.load_state_dict(
    torch.load(
        BASE_DIR / "models" / "sales_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

# Load dataset to calculate training normalization values
df = pd.read_csv(BASE_DIR / "data" / "sales.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

df["product_id"] = df["product"].map({
    "Laptop": 0,
    "Mobile": 1
})

df["day_of_week"] = df["date"].dt.dayofweek
df["day_of_year"] = df["date"].dt.dayofyear

features = df[
    ["product_id", "price", "promotion",
     "day_of_week", "day_of_year"]
].to_numpy(dtype=np.float32)

# Reproduce the training split and normalization
split_index = int(len(df) * 0.8)
X_train = features[:split_index]

mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
std[std == 0] = 1

# Create new prediction input for laptop
new_data = np.array([[
    0,       # Laptop
    45000,   # Price
    1,       # Promotion
    0,       # Monday
    366      # Day of year
]], dtype=np.float32)

# Normalize new input
new_data = (new_data - mean) / std

# Convert to PyTorch tensor
input_tensor = torch.tensor(new_data)

# Predict sales
with torch.no_grad():
    prediction = model(input_tensor)

predicted_sales = max(0, round(prediction.item()))

print("AI Retail Sales Prediction")
print("--------------------------")
print("Product: Laptop")
print("Promotion: Yes")
print("Predicted units sold:", predicted_sales)

# Create new prediction input for mobile
new_data = np.array([[
    1,
    15000,
    0,
    2,
    366
]], dtype=np.float32)

# Normalize new input
new_data = (new_data - mean) / std

# Convert to PyTorch tensor
input_tensor = torch.tensor(new_data)

# Predict sales
with torch.no_grad():
    prediction = model(input_tensor)

predicted_sales = max(0, round(prediction.item()))

print("AI Retail Sales Prediction")
print("--------------------------")
print("Product: Mobile")
print("Promotion: Yes")
print("Predicted units sold:", predicted_sales)


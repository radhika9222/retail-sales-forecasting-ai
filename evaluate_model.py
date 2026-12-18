
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Define the same neural network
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


# Load dataset
df = pd.read_csv("data/sales.csv")

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# Convert product into numerical values
df["product_id"] = df["product"].map({
    "Laptop": 0,
    "Mobile": 1
})

# Extract date features
df["day_of_week"] = df["date"].dt.dayofweek
df["day_of_year"] = df["date"].dt.dayofyear

# Select input features
X = df[
    ["product_id", "price", "promotion",
     "day_of_week", "day_of_year"]
].to_numpy(dtype=np.float32)

y = df["units_sold"].to_numpy(dtype=np.float32)

# Split dataset
split_index = int(len(df) * 0.8)

X_train = X[:split_index]
X_test = X[split_index:]
y_test = y[split_index:]

# Normalize using training data only
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
std[std == 0] = 1

X_test = (X_test - mean) / std

# Convert to PyTorch tensor
X_test_tensor = torch.tensor(X_test)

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

# Generate predictions
with torch.no_grad():
    predictions = model(X_test_tensor).numpy().flatten()

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

print("MODEL EVALUATION RESULTS")
print("------------------------")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# Plot actual vs predicted sales
plt.figure(figsize=(12, 5))

plt.plot(
    y_test[:50],
    label="Actual Sales"
)

plt.plot(
    predictions[:50],
    label="Predicted Sales"
)

plt.title("Actual vs Predicted Retail Sales")
plt.xlabel("Test Record")
plt.ylabel("Units Sold")

plt.legend()
plt.tight_layout()
plt.show()

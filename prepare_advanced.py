
import pandas as pd
import numpy as np
import torch

# Load feature dataset
df = pd.read_csv("data/sales_features.csv")

df["date"] = pd.to_datetime(df["date"])
# Sort data chronologically
df = df.sort_values(
    ["date", "product"]
).reset_index(drop=True)
# Encode products
df["product_id"] = df["product"].map({
    "Laptop": 0,
    "Mobile": 1
})

# Extract date features
df["day_of_week"] = df["date"].dt.dayofweek
df["day_of_year"] = df["date"].dt.dayofyear

# Select 8 input features
features = [
    "product_id",
    "price",
    "promotion",
    "day_of_week",
    "day_of_year",
    "lag_1",
    "lag_7",
    "rolling_avg_7"
]

X = df[features].to_numpy(dtype=np.float32)

y = df["units_sold"].to_numpy(
    dtype=np.float32
).reshape(-1, 1)

# Chronological split
train_index = int(len(df) * 0.70)
val_index = int(len(df) * 0.85)
# Save exact test records for prediction comparison
test_rows = df.iloc[val_index:].copy()

test_rows.to_csv(
    "data/test_rows.csv",
    index=False
)

print("Test records saved successfully!")
X_train = X[:train_index]
X_val = X[train_index:val_index]
X_test = X[val_index:]

y_train = y[:train_index]
y_val = y[train_index:val_index]
y_test = y[val_index:]

# Normalize features
# Normalize features
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)

std[std == 0] = 1

X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std
# Save scaler
np.savez(
    "models/advanced_scaler.npz",
    mean=mean,
    std=std
)

# Convert to tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

print("Advanced data preparation completed!")

print("Training shape:", X_train_tensor.shape)
print("Testing shape:", X_test_tensor.shape)

print("Number of features:", X_train_tensor.shape[1])
print("Training shape:", X_train_tensor.shape)
print("Validation shape:", X_val_tensor.shape)
print("Testing shape:", X_test_tensor.shape)

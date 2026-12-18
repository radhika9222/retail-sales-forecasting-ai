import pandas as pd
import numpy as np
import torch

# Load dataset
df = pd.read_csv("data/sales.csv")

# Convert date column into datetime
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# Convert product names into numbers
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

# Select target
y = df["units_sold"].to_numpy(
    dtype=np.float32
).reshape(-1, 1)

# Split training and testing data chronologically
split_index = int(len(df) * 0.8)

X_train = X[:split_index]
X_test = X[split_index:]

y_train = y[:split_index]
y_test = y[split_index:]

# Normalize input features using training data only
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
std[std == 0] = 1

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std
# Save normalization values for future predictions
np.savez(
    "models/scaler.npz",
    mean=mean,
    std=std
)

print("Scaler saved successfully!")

# Convert NumPy arrays into PyTorch tensors
X_train_tensor = torch.tensor(X_train)
X_test_tensor = torch.tensor(X_test)

y_train_tensor = torch.tensor(y_train)
y_test_tensor = torch.tensor(y_test)

print("Training data shape:", X_train_tensor.shape)
print("Testing data shape:", X_test_tensor.shape)

print("Target training shape:", y_train_tensor.shape)
print("Target testing shape:", y_test_tensor.shape)
print("\nData preparation completed!")



import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from prepare_advanced import (
    X_train_tensor,
    y_train_tensor,
    X_val_tensor,
    y_val_tensor,
    X_test_tensor,
    y_test_tensor
)

torch.manual_seed(42)


# 1. Build advanced neural network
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


# 2. Create model
model = AdvancedSalesModel()

# 3. Loss function
loss_function = nn.MSELoss()

# 4. Optimizer
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)


# 5. Early stopping settings
epochs = 500
patience = 30

best_val_loss = float("inf")
counter = 0

loss_history = []
val_loss_history = []


# 6. Training loop
for epoch in range(epochs):

    # Training phase
    model.train()

    predictions = model(X_train_tensor)

    loss = loss_function(
        predictions,
        y_train_tensor
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    loss_history.append(loss.item())


    # Validation phase
    model.eval()

    with torch.no_grad():

        val_predictions = model(X_val_tensor)

        val_loss = loss_function(
            val_predictions,
            y_val_tensor
        )

    val_loss_history.append(val_loss.item())


    # Early stopping
    if val_loss.item() < best_val_loss:

        best_val_loss = val_loss.item()
        counter = 0

        torch.save(
            model.state_dict(),
            "models/best_advanced_sales_model.pth"
        )

    else:
        counter += 1

    # Display progress
    if (epoch + 1) % 50 == 0:

        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Training Loss: {loss.item():.4f}, "
            f"Validation Loss: {val_loss.item():.4f}"
        )

    # Stop if validation does not improve
    if counter >= patience:

        print("Early stopping triggered!")
        break


# 7. Plot training and validation loss
plt.plot(loss_history, label="Training Loss")
plt.plot(val_loss_history, label="Validation Loss")

plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.grid(True)

plt.show()


# 8. Load the best model
model.load_state_dict(
    torch.load(
        "models/best_advanced_sales_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()


# 9. Evaluate on test data
# 10. Save best model as final advanced model

torch.save(
    model.state_dict(),
    "models/advanced_sales_model.pth"
)

print("\nAdvanced model saved successfully!")
with torch.no_grad():

    test_predictions = model(X_test_tensor)

    test_loss = loss_function(
        test_predictions,
        y_test_tensor
    )

    mae = torch.mean(
        torch.abs(test_predictions - y_test_tensor)
    )

    rmse = torch.sqrt(test_loss)


print("\nBest Advanced Model Evaluation")

print("Best Validation Loss:", round(best_val_loss, 4))
print("Test MSE:", round(test_loss.item(), 4))
print("Test MAE:", round(mae.item(), 4))
print("Test RMSE:", round(rmse.item(), 4))


# --------------------------------------------------
# 10. ACTUAL VS PREDICTED SALES COMPARISON
# --------------------------------------------------

# Load the exact test records saved during data preparation
test_df = pd.read_csv("data/test_rows.csv")

test_df["date"] = pd.to_datetime(test_df["date"])

# Convert PyTorch predictions and actual values to NumPy
actual_sales = y_test_tensor.detach().cpu().numpy().flatten()

predicted_sales = test_predictions.detach().cpu().numpy().flatten()

# Create comparison dataframe
comparison_df = pd.DataFrame({
    "date": test_df["date"].values,
    "product": test_df["product"].values,
    "actual_sales": actual_sales,
    "predicted_sales": predicted_sales
})

# Calculate prediction errors
comparison_df["absolute_error"] = (
    comparison_df["actual_sales"] -
    comparison_df["predicted_sales"]
).abs()

# Save results
comparison_df.to_csv(
    "data/actual_vs_predicted.csv",
    index=False
)

print("\nActual vs Predicted data saved successfully!")

print("\nProduct-wise MAE:")
print(
    comparison_df.groupby("product")["absolute_error"].mean()
)




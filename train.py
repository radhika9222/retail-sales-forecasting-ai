import torch
import torch.nn as nn
import torch.optim as optim

from prepare_data import (
    X_train_tensor,
    y_train_tensor,
    X_test_tensor,
    y_test_tensor
)

# Set random seed for reproducibility
torch.manual_seed(42)

# Build neural network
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

# Define loss function
loss_function = nn.MSELoss()

# Define optimizer
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# Train the model
epochs = 300

for epoch in range(epochs):

    # Make predictions
    predictions = model(X_train_tensor)

    # Calculate loss
    loss = loss_function(
        predictions,
        y_train_tensor
    )

    # Reset gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update model weights
    optimizer.step()

    if (epoch + 1) % 50 == 0:
        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Loss: {loss.item():.4f}"
        )

# Evaluate model on test data
model.eval()

with torch.no_grad():

    test_predictions = model(X_test_tensor)

    test_loss = loss_function(
        test_predictions,
        y_test_tensor
    )

    mae = torch.mean(
        torch.abs(test_predictions - y_test_tensor)
    )

print("\nTraining completed!")
print("Test MSE:", round(test_loss.item(), 4))
print("Test MAE:", round(mae.item(), 4))

# Save trained model
torch.save(model.state_dict(), "models/sales_model.pth")

print("Model saved successfully!")


import torch
import torch.nn as nn


# Define the same architecture used during training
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


# Create model
model = AdvancedSalesModel()

# Load trained weights
model.load_state_dict(
    torch.load(
        "models/best_advanced_sales_model.pth",
        map_location=torch.device("cpu"),
        weights_only=True
    )
)

# Set evaluation mode
model.eval()

print("Trained sales model loaded successfully!")

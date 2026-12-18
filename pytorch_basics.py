
import torch
import numpy as np

# Create a NumPy array
sales = np.array([5, 6, 8, 7, 10, 9, 12])

# Convert NumPy array into PyTorch tensor
sales_tensor = torch.tensor(sales, dtype=torch.float32)

print("Sales Tensor:")
print(sales_tensor)

# Check tensor shape
print("\nTensor Shape:")
print(sales_tensor.shape)

# Check tensor dimensions
print("\nTensor Dimensions:")
print(sales_tensor.ndim)

# Calculate total sales
print("\nTotal Sales:")
print(torch.sum(sales_tensor))

# Calculate average sales
print("\nAverage Sales:")
print(torch.mean(sales_tensor))

# Multiply every value by 2
print("\nSales multiplied by 2:")
print(sales_tensor * 2)

# Check data type
print("\nData Type:")
print(sales_tensor.dtype)

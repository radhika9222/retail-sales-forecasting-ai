
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch

from model_loader import model

app = FastAPI(title="Retail Sales Forecasting API")


# Input data structure
class PredictionInput(BaseModel):
    product: str
    promotion: int
    day_of_week: int
    day_of_year: int
    lag_1: float
    lag_7: float
    rolling_avg_7: float


# Home endpoint
@app.get("/")
def home():
    return {"message": "Retail AI API is running"}


# Real PyTorch prediction endpoint
@app.post("/predict")
def predict(data: PredictionInput):

    product_ids = {
        "Laptop": 0,
        "Mobile": 1
    }

    product = data.product.strip().title()

    if product not in product_ids:
        raise HTTPException(
            status_code=404,
            detail="Product not found"
        )

    prices = {
        "Laptop": 45000,
        "Mobile": 15000
    }

    input_data = [
        product_ids[product],
        prices[product],
        data.promotion,
        data.day_of_week,
        data.day_of_year,
        data.lag_1,
        data.lag_7,
        data.rolling_avg_7
    ]

    input_tensor = torch.tensor(
        [input_data],
        dtype=torch.float32
    )

    with torch.no_grad():
        prediction = model(input_tensor)

    predicted_sales = max(0, round(prediction.item(), 2))

    return {
        "product": product,
        "predicted_sales": predicted_sales
    }

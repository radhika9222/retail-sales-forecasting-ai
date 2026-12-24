
from fastapi import FastAPI
from pydantic import BaseModel, Field, validator
import torch

from model_loader import model

app = FastAPI(title="Retail Sales Forecasting API")


# Input data structure with validation
class PredictionInput(BaseModel):

    product: str
    promotion: int = Field(ge=0, le=1)
    day_of_week: int = Field(ge=0, le=6)
    day_of_year: int = Field(ge=1, le=366)

    lag_1: float = Field(ge=0)
    lag_7: float = Field(ge=0)
    rolling_avg_7: float = Field(ge=0)

    @validator("product")
    def validate_product(cls, value):
        value = value.strip().title()

        if value not in ["Laptop", "Mobile"]:
            raise ValueError("Product must be Laptop or Mobile")

        return value


# Home endpoint
@app.get("/")
def home():
    return {"message": "Retail AI API is running"}


# Prediction endpoint
@app.post("/predict")
def predict(data: PredictionInput):

    product_ids = {
        "Laptop": 0,
        "Mobile": 1
    }

    prices = {
        "Laptop": 45000,
        "Mobile": 15000
    }

    product = data.product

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

# Retail Sales Forecasting AI

An end-to-end AI-powered retail sales forecasting project built using Python, Pandas, NumPy, PyTorch, and Streamlit.

## Project Overview

This project uses a deep learning model to analyze historical retail sales data and predict future sales for two products:

- Laptop
- Mobile

It includes data preprocessing, feature engineering, model training, evaluation, seven-day forecasting, and an interactive Streamlit dashboard.

## Technologies Used

- Python
- Pandas – Data processing and analysis
- NumPy – Numerical operations
- PyTorch – Deep learning model development
- Matplotlib – Training visualization
- Streamlit – Interactive dashboard

## Project Features

1. Historical retail sales analysis.
2. Data preprocessing and feature engineering.
3. Advanced neural network model using PyTorch.
4. Training, validation, and testing.
5. Seven-day sales forecasting.
6. Actual vs Predicted sales comparison.
7. Product-wise sales analysis.
8. Interactive dashboard with date and product filters.

## Dashboard Preview

![Retail Sales Forecasting Dashboard](screenshots/dashboard.png)




## AI Model Architecture

The advanced neural network uses:

- Input layer: 8 features
- Hidden layer 1: 64 neurons with ReLU
- Hidden layer 2: 32 neurons with ReLU
- Hidden layer 3: 16 neurons with ReLU
- Output layer: 1 neuron

The model is trained using the Adam optimizer and Mean Squared Error loss function.

## Model Evaluation Results

Latest recorded evaluation:

| Metric | Result |
|---|---:|
| Validation Loss | 7.3296 |
| Test MSE | 12.6905 |
| Test MAE | 2.9063 |
| Test RMSE | 3.5624 |

Product-wise Mean Absolute Error:

| Product | MAE |
|---|---:|
| Laptop | 2.8150 |
| Mobile | 2.9967 |

These metrics are based on the project's synthetic dataset and should not be interpreted as validated real-world business performance.

## Project Structure

```text
retail-sales-forecasting-ai/
│
├── app.py
├── train_advanced.py
├── prepare_advanced.py
├── forecast_advanced.py
├── generate_2026_data.py
├── analyze_sales.py
├── data/
├── models/
├── tests/
├── README.md
└── requirements.txt
```

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/radhika9222/retail-sales-forecasting-ai.git
```

Move into the project folder:

```bash
cd retail-sales-forecasting-ai
```

Create a virtual environment:

```bash
.\venv\Scripts\Activate.ps1
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

Prepare the data:

```bash
python prepare_advanced.py
```

Train the AI model:

```bash
python train_advanced.py
```

Generate the seven-day forecast:

```bash
python forecast_advanced.py
```

Launch the dashboard:

```bash
python -m streamlit run app.py
```

## Dataset Information

The project uses retail sales data for Laptop and Mobile products.

The 2026 dataset contains synthetic sales records generated for project development and experimentation. Forecasts are illustrative model predictions.

## Future Improvements

- Experiment with LSTM-based forecasting.
- Improve model generalization.
- Add more retail products.
- Compare multiple forecasting algorithms.
- Deploy the dashboard online.

## Author

AI and Machine Learning Portfolio Project.
Working on RSA-1: Seven-day sales forecasting API.
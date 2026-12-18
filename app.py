
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Retail Sales Forecasting Dashboard",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# 2. PROJECT FILE PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

SALES_FILE = BASE_DIR / "data" / "sales.csv"

FORECAST_FILE = (
    BASE_DIR / "data" / "advanced_seven_day_forecast.csv"
)

# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():

    sales = pd.read_csv(SALES_FILE)

    forecast = pd.read_csv(FORECAST_FILE)

    sales["date"] = pd.to_datetime(sales["date"])
    forecast["date"] = pd.to_datetime(forecast["date"])

    return sales, forecast


st.title("📊 AI Retail Sales Forecasting Dashboard")

st.write(
    "An AI-powered dashboard using Python, Pandas, NumPy and PyTorch."
)

st.divider()

# Check whether required files exist

if not SALES_FILE.exists():
    st.error(f"Sales file not found: {SALES_FILE}")
    st.stop()

if not FORECAST_FILE.exists():
    st.error(f"Forecast file not found: {FORECAST_FILE}")
    st.info("Run forecast_advanced.py to generate the forecast file.")
    st.stop()

# Load files safely

try:
    sales, forecast = load_data()

except Exception as error:
    st.error(f"Unable to load data: {error}")
    st.stop()


# --------------------------------------------------
# 4. VALIDATE REQUIRED COLUMNS
# --------------------------------------------------

sales_columns = [
    "date",
    "product",
    "units_sold"
]

forecast_columns = [
    "date",
    "product",
    "predicted_sales"
]

missing_sales = [
    col for col in sales_columns
    if col not in sales.columns
]

missing_forecast = [
    col for col in forecast_columns
    if col not in forecast.columns
]

if missing_sales:
    st.error(f"Missing sales columns: {missing_sales}")
    st.stop()

if missing_forecast:
    st.error(f"Missing forecast columns: {missing_forecast}")
    st.stop()


# --------------------------------------------------
# 5. SIDEBAR FILTER
# --------------------------------------------------

st.sidebar.header("Dashboard Filters")

product_options = ["All"] + sorted(
    sales["product"].dropna().unique().tolist()
)

selected_product = st.sidebar.selectbox(
    "Select Product",
    product_options,
    key="dashboard_product_filter"
)
# --------------------------------------------------
# INTERACTIVE DATE FILTER
# --------------------------------------------------

st.sidebar.subheader("📅 Date Filters")

min_date = sales["date"].min().date()
max_date = sales["date"].max().date()

start_date = st.sidebar.date_input(
    "Start Date",
    value=min_date,
    min_value=min_date,
    max_value=max_date,
    key="start_date_filter"
)

end_date = st.sidebar.date_input(
    "End Date",
    value=max_date,
    min_value=min_date,
    max_value=max_date,
    key="end_date_filter"
)

if start_date > end_date:
    st.sidebar.error("Start date cannot be after end date.")
    st.stop()

# Filter historical and forecast data

if selected_product == "All":

    filtered_sales = sales.copy()
    filtered_forecast = forecast.copy()

else:

    filtered_sales = sales[
        sales["product"] == selected_product
    ].copy()

    filtered_forecast = forecast[
        forecast["product"] == selected_product
    ].copy()
# Apply date filter after product filter

filtered_sales = filtered_sales[
    (filtered_sales["date"].dt.date >= start_date) &
    (filtered_sales["date"].dt.date <= end_date)
]

st.sidebar.success("Date filter applied!")

# --------------------------------------------------
# 6. KEY PERFORMANCE INDICATORS
# --------------------------------------------------

st.subheader("Business Overview")

col1, col2, col3, col4 = st.columns(4)

total_sales = filtered_sales["units_sold"].sum()

average_sales = filtered_sales["units_sold"].mean()

total_records = len(filtered_sales)

average_forecast = (
    filtered_forecast["predicted_sales"].mean()
    if not filtered_forecast.empty
    else 0
)

col1.metric(
    "Total Historical Units",
    f"{total_sales:,.0f}"
)

col2.metric(
    "Average Daily Sales",
    f"{average_sales:.2f}"
)

col3.metric(
    "Historical Records",
    f"{total_records:,}"
)

col4.metric(
    "Average Forecast",
    f"{average_forecast:.2f}"
)



# --------------------------------------------------
# MODEL PERFORMANCE METRICS
# --------------------------------------------------

st.divider()

st.subheader("🤖 AI Model Performance")

col1, col2, col3 = st.columns(3)

# Replace these values with your latest model evaluation
mse = 12.7028
mae = 2.9114
rmse = 3.5641

col1.metric("Mean Squared Error (MSE)", f"{mse:.4f}")
col2.metric("Mean Absolute Error (MAE)", f"{mae:.4f}")
col3.metric("Root Mean Squared Error (RMSE)", f"{rmse:.4f}")

st.caption(
    "These metrics come from the model's test dataset. "
    "MAE and RMSE are expressed in sales units; lower values generally indicate better predictions."
)


# --------------------------------------------------
# AI MODEL PERFORMANCE
# --------------------------------------------------

st.divider()

st.subheader("🤖 AI Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric("MSE", "12.7028")
col2.metric("MAE", "2.9114")
col3.metric("RMSE", "3.5641")

st.caption("Model evaluation results from the test dataset.")

# --------------------------------------------------
# 7. HISTORICAL SALES CHART
# --------------------------------------------------

st.subheader("📈 Historical Sales Analysis")

historical_chart = (
    filtered_sales
    .groupby("date")["units_sold"]
    .sum()
    .sort_index()
)

if not historical_chart.empty:

    st.line_chart(
        historical_chart,
        x_label="Date",
        y_label="Units Sold"
    )

else:
    st.info("No historical sales data available.")


# --------------------------------------------------
# 8. SEVEN-DAY SALES FORECAST
# --------------------------------------------------

st.subheader("🔮 AI Seven-Day Sales Forecast")

forecast_chart = (
    filtered_forecast
    .pivot_table(
        index="date",
        columns="product",
        values="predicted_sales",
        aggfunc="mean"
    )
    .sort_index()
)

if not forecast_chart.empty:

    st.line_chart(
        forecast_chart,
        x_label="Forecast Date",
        y_label="Predicted Units Sold"
    )

else:
    st.warning("No forecast data available for this selection.")


# --------------------------------------------------
# ACTUAL VS PREDICTED SALES
# --------------------------------------------------

st.divider()

st.subheader("📊 Actual vs Predicted Sales")

st.write(
    "Compare historical actual sales with the model's predictions."
)

# Use the test dataset predictions if available.
# For now, this chart compares actual sales with
# the seven-day forecast on their respective dates.

actual_daily = (
    filtered_sales
    .groupby(["date", "product"])["units_sold"]
    .sum()
    .reset_index()
)

predicted_daily = (
    filtered_forecast
    .groupby(["date", "product"])["predicted_sales"]
    .sum()
    .reset_index()
)

comparison = pd.merge(
    actual_daily,
    predicted_daily,
    on=["date", "product"],
    how="inner"
)

if not comparison.empty:

    comparison_chart = comparison.set_index("date")[
        ["units_sold", "predicted_sales"]
    ]

    st.line_chart(comparison_chart)

    st.dataframe(
        comparison,
        width="stretch",
        hide_index=True
    )

else:
    st.info(
        "No matching dates are available for actual and forecast sales. "
        "A historical test-prediction comparison will be added next."
    )

# --------------------------------------------------
# 9. FORECAST DATA TABLE
# --------------------------------------------------

st.subheader("📋 Forecast Details")

display_forecast = filtered_forecast.copy()

if not display_forecast.empty:

    display_forecast["date"] = (
        display_forecast["date"].dt.strftime("%Y-%m-%d")
    )

    display_forecast["predicted_sales"] = (
        display_forecast["predicted_sales"].round(2)
    )

    st.dataframe(
        display_forecast,
        width="stretch",
        hide_index=True
    )

    # Download forecast as CSV

    csv_data = filtered_forecast.to_csv(index=False)

    st.download_button(
        label="⬇️ Download Forecast CSV",
        data=csv_data,
        file_name="retail_sales_forecast.csv",
        mime="text/csv",
        key="download_forecast_csv"
    )

else:
    st.info("No forecast records to display.")




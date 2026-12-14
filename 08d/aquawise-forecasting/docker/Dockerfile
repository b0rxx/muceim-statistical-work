# AQUAWISE Smart Water Consumption Forecasting Batch Container (v2)
FROM python:3.11-slim

WORKDIR /app

# OpenMP runtime required by LightGBM and XGBoost on Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY forecast_aquawise.py .

# Configurable runtime environment (override via `docker run -e ...`)
ENV MODE=dev
ENV MODEL_TYPE=ensemble
ENV METER_ID=123
ENV CSV_FILE=/data/meter_data_test.csv
ENV DB_CONNECTION_STRING=""
ENV FORECAST_TABLE=water_forecast
ENV M=365
ENV N=7

CMD ["python", "forecast_aquawise.py"]

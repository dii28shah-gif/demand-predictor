"""
Shared metrics for Prometheus monitoring.
"""
from __future__ import annotations

from prometheus_client import Counter, Histogram, Gauge

# API metrics
REQUEST_COUNT = Counter(
    "api_request_total",
    "Total API requests",
    ["method", "endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "api_request_latency_seconds",
    "API request latency",
    ["method", "endpoint"],
)

# Model metrics
MODEL_TRAINING_DURATION = Histogram(
    "model_training_duration_seconds",
    "Time taken to train a model",
    ["model_name"],
)
FORECAST_COUNT = Counter(
    "forecast_generated_total",
    "Total forecasts generated",
    ["model_name"],
)

# Data pipeline metrics
PIPELINE_ROWS_PROCESSED = Counter(
    "pipeline_rows_processed_total",
    "Total rows processed in data pipeline",
    ["stage"],
)
DATA_DRIFT_SCORE = Gauge(
    "data_drift_score",
    "Current data drift score (PSI)",
    ["feature"],
)

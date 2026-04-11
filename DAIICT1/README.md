# Multi-Source Demand Forecasting System

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Production-grade AI-powered demand forecasting system** with multi-source data integration, probabilistic predictions, scenario simulation, and explainable insights.

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                     FastAPI Backend                           │
│  /train   /forecast   /scenario   /insights   /health        │
├──────────────────────────────────────────────────────────────┤
│                   Orchestration Pipeline                      │
├───────────┬──────────┬───────────┬───────────┬──────────────┤
│  Data     │ Feature  │  Models   │ Ensemble  │  Scenario    │
│  Pipeline │ Engine   │           │           │  Engine      │
├───────────┤          ├───────────┤           ├──────────────┤
│ M5 Sales  │ Lags     │ Prophet   │ Weighted  │ Price Delta  │
│ Weather   │ Rolling  │ ARIMA     │ Average   │ Supply Shock │
│ Trends    │ Calendar │ XGBoost   │ Optimized │ Weather Sim  │
│ Economic  │ Price    │ LightGBM  │ Weights   │ Demand Spike │
│           │ Cross-   │ LSTM      │           │              │
│           │ source   │ N-BEATS   │           │              │
├───────────┴──────────┴───────────┴───────────┴──────────────┤
│            DuckDB / PostgreSQL  +  AI Insights Engine        │
└──────────────────────────────────────────────────────────────┘
```

## 📦 Project Structure

```
project/
├── config.yaml                 # Central configuration
├── requirements.txt            # Python dependencies
├── run.py                      # Server entry point
├── .env.example               # Environment template
│
├── src/
│   ├── api/
│   │   ├── main.py            # FastAPI app + routes
│   │   ├── schemas.py         # Pydantic models
│   │   └── pipeline.py        # Orchestration layer
│   │
│   ├── ingestion/
│   │   ├── m5_loader.py       # M5 dataset ingestion
│   │   └── external_loaders.py # Weather, Trends, Economic
│   │
│   ├── preprocessing/
│   │   └── preprocessor.py    # Clean, align, drift detect
│   │
│   ├── feature_engineering/
│   │   └── feature_builder.py # Lag, rolling, calendar, merge
│   │
│   ├── models/
│   │   ├── base.py            # Abstract forecaster
│   │   ├── statistical.py     # Prophet, ARIMA
│   │   ├── ml_models.py       # XGBoost, LightGBM
│   │   └── deep_learning.py   # LSTM, N-BEATS
│   │
│   ├── ensemble/
│   │   └── ensemble.py        # Weighted ensemble + hierarchy
│   │
│   ├── scenario_engine/
│   │   └── simulator.py       # What-if simulations
│   │
│   ├── database/
│   │   ├── models.py          # SQLAlchemy ORM (8 tables)
│   │   ├── engine.py          # DB session factory
│   │   └── schema.py          # Raw SQL schema
│   │
│   └── utils/
│       ├── config.py          # YAML + env config loader
│       ├── logger.py          # Loguru setup
│       ├── metrics.py         # Prometheus counters
│       └── insights_engine.py # LLM + SHAP insights
│
├── tests/
│   └── test_system.py         # Comprehensive test suite
│
├── data/                      # Data directory (gitignored)
└── notebooks/                 # Jupyter notebooks
```

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure
```bash
cp .env.example .env
# Edit .env with your API keys (optional — synthetic data works out-of-box)
```

### 3. Run the server
```bash
python run.py --reload
```

### 4. Open API Docs
Navigate to `http://localhost:8000/docs`

---

## 🔌 API Endpoints

### `POST /train` — Train Models
```bash
curl -X POST http://localhost:8000/train \
  -H "Content-Type: application/json" \
  -d '{
    "models": ["xgboost", "lightgbm", "prophet"],
    "max_items": 5,
    "use_synthetic": true
  }'
```

### `POST /forecast` — Generate Predictions
```bash
curl -X POST http://localhost:8000/forecast \
  -H "Content-Type: application/json" \
  -d '{
    "horizon": 12,
    "include_ensemble": true
  }'
```

### `POST /scenario` — Simulate What-If
```bash
curl -X POST http://localhost:8000/scenario \
  -H "Content-Type: application/json" \
  -d '{
    "name": "price_increase_10pct",
    "modifications": [
      {"feature": "sell_price", "type": "pct_change", "value": 10.0}
    ],
    "horizon": 12
  }'
```

### `POST /insights` — AI Insights
```bash
curl -X POST http://localhost:8000/insights \
  -H "Content-Type: application/json" \
  -d '{
    "include_shap": true,
    "include_trends": true
  }'
```

---

## 🧠 Models

| Model | Type | Quantile Support | Key Strength |
|-------|------|:---:|---|
| Prophet | Statistical | ✅ | Trend + seasonality decomposition |
| ARIMA | Statistical | ✅ | Short-term accuracy |
| XGBoost | ML | ✅ | Feature-rich, fast, interpretable |
| LightGBM | ML | ✅ | Large datasets, memory efficient |
| LSTM | Deep Learning | ✅ | Long-range temporal patterns |
| N-BEATS | Deep Learning | ✅ | Pure time-series, no features needed |

## 📊 Evaluation Metrics

- **WMAPE** — Weighted Mean Absolute Percentage Error
- **RMSE** — Root Mean Squared Error
- **MAE** — Mean Absolute Error
- **Coverage** — Prediction interval coverage (P10–P90)

## 🗄️ Database Schema

8 tables: `sales_data`, `weather_data`, `trends_data`, `economic_data`, `features`, `forecasts`, `scenarios`, `model_registry`

## 🔧 Advanced Features

- ✅ Auto-model ensemble with weight optimization
- ✅ Data drift detection (PSI)
- ✅ Explainable AI (SHAP)
- ✅ Hierarchical forecast reconciliation
- ✅ Prometheus monitoring
- ✅ Structured logging (loguru)
- ✅ Scenario simulation engine
- ✅ LLM-powered insights (with rule-based fallback)
- ✅ Synthetic data generators (works without external APIs)

---

## 📄 License

MIT

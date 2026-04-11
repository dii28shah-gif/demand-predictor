"""
FastAPI Application — Main entry point.
Production-grade API with middleware, metrics, and structured error handling.
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from starlette.requests import Request
from starlette.responses import Response

from src.utils.config import settings
from src.database.engine import init_db
from src.utils.metrics import REQUEST_COUNT, REQUEST_LATENCY


# ──────────────────────────────────────────
# Lifespan
# ──────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown hooks."""
    logger.info("🚀 Starting {} v{}", settings.app.name, settings.app.version)
    init_db()
    yield
    logger.info("🛑 Shutting down {}", settings.app.name)


# ──────────────────────────────────────────
# App Instance
# ──────────────────────────────────────────
app = FastAPI(
    title=settings.app.name,
    version=settings.app.version,
    description=(
        "Multi-Source Demand Forecasting System — "
        "AI-powered SKU-level demand prediction with probabilistic forecasts, "
        "scenario simulation, and explainable insights."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.api.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────
# Middleware — request logging & metrics
# ──────────────────────────────────────────
@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    elapsed = time.time() - start

    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=request.url.path,
        status=response.status_code,
    ).inc()
    REQUEST_LATENCY.labels(
        method=request.method,
        endpoint=request.url.path,
    ).observe(elapsed)

    logger.info(
        "{} {} → {} ({:.2f}s)",
        request.method, request.url.path, response.status_code, elapsed,
    )
    return response


# ──────────────────────────────────────────
# Routes
# ──────────────────────────────────────────
from src.api import schemas
from src.api import pipeline


@app.get("/", tags=["Health"])
async def root():
    return {"service": settings.app.name, "version": settings.app.version}


@app.get("/health", response_model=schemas.HealthResponse, tags=["Health"])
async def health_check():
    return schemas.HealthResponse(
        status="healthy",
        version=settings.app.version,
        database=settings.database.engine,
        models_loaded=len(pipeline._trained_models),
    )


@app.get("/metrics", tags=["Monitoring"])
async def prometheus_metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ──────── /train ──────────────────────────
@app.post("/train", response_model=schemas.TrainResponse, tags=["Training"])
async def train_models(request: schemas.TrainRequest):
    """Train forecasting models end-to-end."""
    try:
        result = pipeline.train_models(
            model_names=request.models,
            max_items=request.max_items,
            sample_stores=request.sample_stores,
            use_synthetic=request.use_synthetic,
        )
        if result.get("status") == "error":
            raise HTTPException(status_code=500, detail=result.get("message", "Training failed"))
        return schemas.TrainResponse(**result)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Training failed")
        raise HTTPException(status_code=500, detail=str(e))


# ──────── /forecast ───────────────────────
@app.post("/forecast", response_model=schemas.ForecastResponse, tags=["Forecasting"])
async def generate_forecast(request: schemas.ForecastRequest):
    """Generate demand forecasts."""
    try:
        result = pipeline.generate_forecast(
            horizon=request.horizon,
            model_names=request.models,
            include_ensemble=request.include_ensemble,
        )
        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])

        # Format response
        forecasts = result["forecasts"]
        primary_key = "ensemble" if "ensemble" in forecasts else list(forecasts.keys())[0]
        primary_fc = forecasts[primary_key]

        forecast_points = []
        for _, row in primary_fc.iterrows():
            forecast_points.append(schemas.ForecastPoint(
                date=str(row.get("date", "")),
                point_forecast=round(float(row.get("point_forecast", 0)), 2),
                p10=round(float(row.get("p10", 0)), 2),
                p50=round(float(row.get("p50", 0)), 2),
                p90=round(float(row.get("p90", 0)), 2),
                model=str(row.get("model", primary_key)),
            ))

        return schemas.ForecastResponse(
            run_id=result["run_id"],
            item_id=request.item_id,
            store_id=request.store_id,
            horizon=request.horizon,
            forecasts=forecast_points,
            metadata={"models_used": result["models_used"]},
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Forecast generation failed")
        raise HTTPException(status_code=500, detail=str(e))


# ──────── /scenario ───────────────────────
@app.post("/scenario", response_model=schemas.ScenarioResponse, tags=["Scenarios"])
async def simulate_scenario(request: schemas.ScenarioRequest):
    """Simulate a what-if scenario."""
    try:
        modifications = {
            mod.feature: {"type": mod.type, "value": mod.value}
            for mod in request.modifications
        }

        result = pipeline.simulate_scenario(
            name=request.name,
            modifications=modifications,
            horizon=request.horizon,
        )

        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])

        # Format forecast points
        fc_df = result["forecast"]
        forecast_points = []
        for _, row in fc_df.iterrows():
            forecast_points.append(schemas.ForecastPoint(
                date=str(row.get("date", "")),
                point_forecast=round(float(row.get("point_forecast", 0)), 2),
                p10=round(float(row.get("p10", 0)), 2),
                p50=round(float(row.get("p50", 0)), 2),
                p90=round(float(row.get("p90", 0)), 2),
                model=str(row.get("model", "scenario")),
            ))

        impact = result.get("impact", {})
        return schemas.ScenarioResponse(
            scenario_id=result["scenario_id"],
            scenario_name=result["scenario_name"],
            impact=schemas.ScenarioImpact(**impact) if "warning" not in impact else schemas.ScenarioImpact(
                total_baseline_demand=0, total_scenario_demand=0,
                absolute_change=0, percentage_change=0,
                peak_demand_shift=0, avg_weekly_impact=0,
            ),
            forecasts=forecast_points,
            analysis=result.get("analysis", ""),
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Scenario simulation failed")
        raise HTTPException(status_code=500, detail=str(e))


# ──────── /insights ───────────────────────
@app.post("/insights", response_model=schemas.InsightsResponse, tags=["Insights"])
async def get_insights(request: schemas.InsightsRequest):
    """Generate AI-powered insights."""
    try:
        result = pipeline.generate_insights(
            include_shap=request.include_shap,
        )
        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])

        return schemas.InsightsResponse(
            demand_explanation=result.get("demand_explanation", ""),
            trend_insights=result.get("trend_insights"),
            feature_importance=result.get("feature_importance"),
            recommendations=None,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Insights generation failed")
        raise HTTPException(status_code=500, detail=str(e))


# ──────── /pipeline/status ────────────────
@app.get("/pipeline/status", response_model=schemas.PipelineStatusResponse, tags=["Pipeline"])
async def pipeline_status():
    """Check data pipeline status."""
    from src.database.engine import engine
    from sqlalchemy import text

    tables = {}
    try:
        with engine.connect() as conn:
            for table in ["sales_data", "weather_data", "trends_data",
                          "economic_data", "features", "forecasts", "scenarios"]:
                try:
                    result = conn.execute(text(f"SELECT COUNT(*) FROM {table}"))
                    tables[table] = result.scalar()
                except Exception:
                    tables[table] = 0
    except Exception:
        pass

    return schemas.PipelineStatusResponse(
        status="ready" if pipeline._feature_df is not None else "not_initialized",
        tables=tables,
    )

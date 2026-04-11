@echo off
echo ========================================
echo  Checking Virtual Environment
echo ========================================

IF NOT EXIST ".venv\bin\python.exe" (
    echo Python virtual environment not found at .venv. Creating one...
    python -m venv .venv
)

echo.
echo ========================================
echo  Installing Dependencies
echo ========================================
".venv\bin\python.exe" -m pip install --upgrade pip
".venv\bin\python.exe" -m pip install pydantic pydantic-settings fastapi "uvicorn[standard]" sqlalchemy duckdb duckdb-engine pandas numpy scipy scikit-learn xgboost lightgbm statsmodels requests httpx loguru prometheus-client pytest pytest-asyncio python-dotenv joblib pyyaml tqdm tenacity

echo.
echo ========================================
echo  Starting Server
echo ========================================
".venv\bin\python.exe" run.py

pause

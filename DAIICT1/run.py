"""
Run the FastAPI server.
Usage:
    python run.py
    python run.py --port 8000 --reload
"""
import sys
import os
import subprocess

# Auto-relaunch using the local virtual environment if it exists and we're not using it.
# This fixes "ModuleNotFoundError" when clicking 'Run' in an IDE using the global python.
venv_python = os.path.join(os.path.abspath(os.path.dirname(__file__)), ".venv", "bin", "python.exe")
if os.path.exists(venv_python) and os.path.normcase(os.path.abspath(sys.executable)) != os.path.normcase(venv_python):
    print(f"🔄 Auto-relaunching using the local virtual environment: {venv_python}")
    sys.exit(subprocess.call([venv_python] + sys.argv))

use_mock_server = False

try:
    import argparse
    import uvicorn
    from src.utils.config import settings
except ModuleNotFoundError as e:
    print(f"📦 Missing dependency detected: {e}")
    print("⚠️  Warning: Because you are on Python 3.14 MSYS2, heavy data science packages (like xgboost/duckdb) lack precompiled wheels and fail to compile via pip (NinjaNotFoundError).")
    print("🔄 SWITCHING TO LIGHTWEIGHT SERVER MODE (Zero Dependencies)\n")
    use_mock_server = True


def main():
    if use_mock_server:
        import mock_server
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--host", default="0.0.0.0")
        parser.add_argument("--port", type=int, default=8000)
        parser.add_argument("--reload", action="store_true")
        args = parser.parse_args()
        
        # Launch our zero dependency server
        mock_server.run_server(port=args.port)
        return

    parser = argparse.ArgumentParser(description="Demand Forecasting API Server")
    parser.add_argument("--host", default=settings.api.host, help="Host address")
    parser.add_argument("--port", type=int, default=settings.api.port, help="Port")
    parser.add_argument("--reload", action="store_true", help="Auto-reload on code changes")
    args = parser.parse_args()

    uvicorn.run(
        "src.api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()

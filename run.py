#!/usr/bin/env python3
"""
Smart Attendance System - Entry Point
AI-Powered Face Recognition Attendance Management System

Usage:
    python run.py backend    # Start FastAPI backend
    python run.py frontend   # Start Streamlit frontend
    python run.py all        # Start both backend and frontend
"""

import sys
import subprocess
import os
import signal
import time
from pathlib import Path


def run_backend():
    print("Starting FastAPI backend...")
    os.environ["PYTHONPATH"] = str(Path(__file__).parent)
    subprocess.run([
        sys.executable, "-m", "uvicorn",
        "app.backend.main:app",
        "--host", "0.0.0.0",
        "--port", "8000",
        "--reload",
        "--log-level", "info",
    ])


def run_frontend():
    print("Starting Streamlit frontend...")
    os.environ["PYTHONPATH"] = str(Path(__file__).parent)
    subprocess.run([
        sys.executable, "-m", "streamlit",
        "run", "app/frontend/app.py",
        "--server.port", "8501",
        "--server.address", "0.0.0.0",
        "--browser.serverAddress", "localhost",
        "--theme.base", "dark",
    ])


def run_all():
    backend = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.backend.main:app",
         "--host", "0.0.0.0", "--port", "8000", "--log-level", "info"],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parent)},
    )
    time.sleep(2)

    frontend = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app/frontend/app.py",
         "--server.port", "8501", "--server.address", "0.0.0.0",
         "--browser.serverAddress", "localhost", "--theme.base", "dark"],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parent)},
    )

    print("=" * 60)
    print("  Smart Attendance System Running")
    print("  Backend:  http://localhost:8000")
    print("  Frontend: http://localhost:8501")
    print("  API Docs: http://localhost:8000/docs")
    print("=" * 60)

    def shutdown(sig, frame):
        print("\nShutting down...")
        backend.terminate()
        frontend.terminate()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    backend.wait()
    frontend.wait()


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return

    command = sys.argv[1].lower()
    if command == "backend":
        run_backend()
    elif command == "frontend":
        run_frontend()
    elif command == "all":
        run_all()
    else:
        print(f"Unknown command: {command}")
        print(__doc__)


if __name__ == "__main__":
    main()

@echo off
chcp 65001 >nul
title FER2013 Emotion Recognition

echo ========================================
echo   FER2013 Emotion Recognition App
echo ========================================
echo.

cd /d "%~dp0"

echo [1/2] Checking dependencies...
python -c "import streamlit; import torch; import torchvision; import PIL; import numpy; import pandas" 2>nul
if %errorlevel% neq 0 (
    echo Installing missing packages...
    pip install streamlit pandas torch torchvision pillow numpy --quiet
)

echo [2/2] Starting app...
echo.
echo   Open your browser at:
echo   http://localhost:8501
echo.
echo   Press Ctrl+C to stop.
echo ========================================

start "" http://localhost:8501
python -m streamlit run app.py --server.port 8501

pause

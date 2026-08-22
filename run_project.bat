@echo off
title VisionPulse AI Studio
color 0A
echo ===================================================
echo      Launching VisionPulse AI Studio...
echo ===================================================
echo.

cd /d "%~dp0"
call venv\Scripts\activate.bat

echo Starting Streamlit Web App...
python -m streamlit run app/app.py

pause

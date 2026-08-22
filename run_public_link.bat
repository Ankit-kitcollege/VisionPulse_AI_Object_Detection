@echo off
title VisionPulse AI - Public Phone Tunnel Link
color 0D
echo ===================================================
echo   Generating Worldwide Public Mobile Phone Link...
echo ===================================================
echo.

cd /d "%~dp0"

echo 1. Starting Streamlit AI Server...
start /b venv\Scripts\python.exe -m streamlit run app/app.py --server.port 8501 > nul 2>&1

timeout /t 4 > nul

echo.
echo ===================================================
echo  Aapka Permanent Public Link Tayyar Ho Raha Hai!
echo.
echo  Aap Duniya Mein Kahin Bhi Hoon (4G / 5G Data Par),
echo  Mobile Browser Mein Yeh Link Kholein:
echo.
echo  👉  https://visionpulse.loca.lt
echo ===================================================
echo.

npx localtunnel --port 8501 --subdomain visionpulse

pause

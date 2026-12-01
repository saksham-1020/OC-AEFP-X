@echo off
title OC-AEFP-X | GenAI Aerospace Diagnostic Dashboard
echo ========================================================
echo  Starting OC-AEFP-X GenAI Diagnostic Web Station
echo ========================================================
echo 1. Checking Ollama service...
powershell -Command "if (-not (Get-Process ollama -ErrorAction SilentlyContinue)) { Start-Process 'ollama' -ArgumentList 'serve' -WindowStyle Hidden; Start-Sleep -Seconds 2 }"
echo.
echo 2. Launching FastAPI Web Server (http://localhost:8000)...
start http://localhost:8000
python -m uvicorn server:app --host 0.0.0.0 --port 8000
pause

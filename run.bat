@echo off
title Crypto Paper Trading Bot v18
echo ========================================
echo   Crypto Paper Trading Bot v18
echo   Fast/Balanced ^ River+XGBoost ML
echo ========================================
cd /d "%~dp0"

REM Make sure logs and data/models folders exist
if not exist "logs" mkdir logs
if not exist "data" mkdir data
if not exist "data\models" mkdir data\models

python main.py
echo.
echo Bot stopped. Press any key to exit.
pause >nul

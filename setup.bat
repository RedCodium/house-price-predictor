@echo off
echo ===============================================
echo   House Price Predictor - Setup Script
echo ===============================================
echo.

REM --- Check if Python is installed ---
python --version >nul 2>&1
IF ERRORLEVEL 1 (
    echo [ERROR] Python not found! Please install Python 3.10 or above.
    echo Download it from: https://www.python.org/downloads/
    pause
    exit /b
)

REM --- Create virtual environment ---
echo Creating virtual environment...
python -m venv venv

REM --- Activate virtual environment ---
echo Activating environment...
call venv\Scripts\activate

REM --- Upgrade pip ---
echo Upgrading pip...
python -m pip install --upgrade pip

REM --- Install required packages ---
echo Installing required Python packages...
pip install -r requirements.txt

REM --- Optional: Uncomment this if you later use TensorFlow ---
REM pip install tensorflow

echo.
echo ===============================================
echo   ✅ Setup complete!
echo   To start using the project:
echo   1. Activate the environment:
echo      venv\Scripts\activate
echo   2. Run the predictor:
echo      python predict_price.py
echo ===============================================
pause

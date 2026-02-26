@echo off
echo Starting AstroGuard...

REM Check if python is available
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Python is not found in PATH. Please install Python and add it to PATH.
    pause
    exit /b
)

REM Check if .venv exists
if not exist .venv (
    echo Virtual environment not found. Creating...
    python -m venv .venv
)

REM Activate venv
if exist .venv\Scripts\activate (
    call .venv\Scripts\activate
) else (
    echo Could not find activation script.
    pause
    exit /b
)

REM Install dependencies using python -m pip to avoid path issues
echo Installing/Checking dependencies...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

REM Run the app
echo Launching Streamlit...
python -m streamlit run app.py
pause
@echo off
REM Starts the Plant Species and Disease Detection web app.
cd /d "%~dp0"

if exist ".venv\Scripts\activate.bat" call ".venv\Scripts\activate.bat"

if not exist "Model\Plant_Model_v2.keras" if not exist "Model\Plant_Model.keras" (
    echo The trained model is missing.
    echo Open Notebook\TrainModel.ipynb, click Run All, then run this file again.
    pause
    exit /b 1
)

streamlit run src\app.py
pause

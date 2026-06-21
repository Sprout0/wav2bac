@echo off
title WAV2BAC Server Runner
cd /d "%~dp0"

echo ===================================================
echo   WAV2BAC FastAPI Server Bootstrapper
echo ===================================================
echo.
echo [1/2] Activating Conda environment 'wav2bac'...

:: First try calling conda if it's already in the PATH
call conda activate wav2bac >nul 2>&1
if %errorlevel% neq 0 (
    :: Fallback to the detected Anaconda path on this system
    if exist "C:\Users\Moon\anaconda3\Scripts\activate.bat" (
        call "C:\Users\Moon\anaconda3\Scripts\activate.bat" wav2bac
    ) else if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" (
        call "%USERPROFILE%\anaconda3\Scripts\activate.bat" wav2bac
    ) else if exist "%USERPROFILE%\miniconda3\Scripts\activate.bat" (
        call "%USERPROFILE%\miniconda3\Scripts\activate.bat" wav2bac
    ) else (
        echo [X] Error: Could not find Conda installation or activate.bat automatically.
        echo Please ensure Conda is installed and active.
        pause
        exit /b 1
    )
)

echo [2/2] Launching FastAPI server (http://127.0.0.1:5000)...
Domain (https://moon8.cloud)
echo.
python -m Voice_Collecter.main

echo.
echo ===================================================
echo   Server has stopped.
echo ===================================================
pause

@echo off
setlocal
cd /d "%~dp0"
rem Use the installed Python with the sensor libraries, not the parent .venv.
set "SOUNDSCOPE_PYTHON=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if not exist "%SOUNDSCOPE_PYTHON%" (
    echo Python 3.13 was not found at "%SOUNDSCOPE_PYTHON%".
    echo Update SOUNDSCOPE_PYTHON in this launcher to your installed Python.
    goto :error
)
"%SOUNDSCOPE_PYTHON%" preflight.py
if errorlevel 1 goto :error
echo.
echo Close other SoundScope and Orbbec viewers before continuing.
echo Starting standalone sensors. Meta is OFF. No robot commands.
echo Stay quiet during the initial two-second background measurement.
echo Dashboard: http://127.0.0.1:8765
"%SOUNDSCOPE_PYTHON%" studio.py --live
if errorlevel 1 goto :error
exit /b 0

:error
echo.
echo SoundScope could not start or stopped with an error. Read the message above.
pause
exit /b 1

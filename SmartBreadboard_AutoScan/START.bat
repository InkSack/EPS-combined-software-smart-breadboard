@echo off
setlocal
cd /d "%~dp0" || goto failed
if not exist "run_app.py" goto wrongfolder
if not exist "requirements.txt" goto wrongfolder

set "APP_PY=.venv\Scripts\python.exe"
set "CHECK=import sys, struct, tkinter; assert sys.version_info[:2] == (3, 12) and struct.calcsize('P') == 8"
if exist "%APP_PY%" goto verify

rem Try the launcher, usual installer locations, and PATH.
py -3.12 -c "%CHECK%" >nul 2>&1
if not errorlevel 1 goto fromlauncher

for %%P in ("%LOCALAPPDATA%\Programs\Python\Python312\python.exe" "%ProgramFiles%\Python312\python.exe" "%SystemDrive%\Python312\python.exe") do (
    if exist "%%~P" (
        "%%~P" -c "%CHECK%" >nul 2>&1
        if not errorlevel 1 (
            "%%~P" -m venv .venv
            if errorlevel 1 goto failed
            goto verify
        )
    )
)

python -c "%CHECK%" >nul 2>&1
if not errorlevel 1 goto frompath
python3.12 -c "%CHECK%" >nul 2>&1
if not errorlevel 1 goto fromversionedpath
goto missingpython

:fromlauncher
py -3.12 -m venv .venv
if errorlevel 1 goto failed
goto verify

:frompath
python -m venv .venv
if errorlevel 1 goto failed
goto verify

:fromversionedpath
python3.12 -m venv .venv
if errorlevel 1 goto failed

:verify
if not exist "%APP_PY%" goto failed
"%APP_PY%" -c "%CHECK%" >nul 2>&1
if errorlevel 1 goto wrongenv
"%APP_PY%" -c "import numpy, PIL, serial, onnxruntime, cv2, scipy; from PySide6.QtWidgets import QApplication; assert __import__('PySide6').__version__ == '6.8.3'" >nul 2>&1
if errorlevel 1 (
    echo Installing Smart Breadboard dependencies. Internet access is required for first setup.
    "%APP_PY%" -m pip install --only-binary=:all: -r requirements.txt
    if errorlevel 1 goto failed
)
"%APP_PY%" run_app.py
if errorlevel 1 goto failed
exit /b 0

:missingpython
echo Could not find 64-bit Python 3.12 with Tcl/Tk.
echo Install it from https://www.python.org/downloads/release/python-31210/
echo Tick Add python.exe to PATH in the installer, then run START.bat again.
pause
exit /b 1

:wrongenv
echo This folder's .venv is not a working 64-bit Python 3.12 environment. Rename it and run START.bat again.
pause
exit /b 1

:wrongfolder
echo Put START.bat in the extracted SmartBreadboard_Combined folder alongside run_app.py.
pause
exit /b 1

:failed
echo Smart Breadboard could not start. See the error above.
pause
exit /b 1

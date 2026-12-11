@echo off
setlocal
cd /d "%~dp0" || goto failed
title EPS Smart Breadboard - Python 3.12 launcher
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=0"
set "ENV=.venv312"
set "PY=%ENV%\Scripts\python.exe"
if not exist "detection_app.py" goto wrongfolder
if not exist "requirements.txt" goto wrongfolder
if not exist "models\classifier.npz" goto wrongfolder
if not exist "models\component_context_v162.npz" goto wrongfolder
if not exist "models\scene_rank_v162.npz" goto wrongfolder
if not exist "models\pin_rank_v162.json" goto wrongfolder
if not exist "models\ensemble_v11.npz" goto wrongfolder
if not exist "models\ensemble_v12.npz" goto wrongfolder
if not exist "models\patch_locator_v12.npz" goto wrongfolder
if not exist "%PY%" goto setup
"%PY%" -c "import sys,struct; assert sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8" >nul 2>&1
if errorlevel 1 goto badenv
"%PY%" -c "import tkinter,numpy,PIL,serial,onnxruntime,cv2,scipy" >nul 2>&1
if not errorlevel 1 goto ready

:setup
echo.
echo EPS Smart Breadboard requires 64-bit Python 3.12.
echo Your existing Python 3.15 and old .venv will not be modified.
echo Setup creates or repairs the separate .venv312 environment.
echo The model is already included. Setup may download Python and dependencies.
choice /C YN /M "Allow setup now"
if errorlevel 2 goto cancelled
if errorlevel 1 goto checkpython
goto cancelled

:checkpython
if exist "%PY%" goto installpackages
py -3.12 -c "import sys,struct,tkinter; assert sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8" >nul 2>&1
if not errorlevel 1 goto createenv
echo Python 3.12 x64 is not installed or could not load tkinter.
where pymanager >nul 2>&1
if errorlevel 1 goto manualpython
choice /C YN /M "Install official Python 3.12 now using Python Install Manager"
if errorlevel 2 goto manualpython
if not errorlevel 1 goto manualpython
pymanager install 3.12
if errorlevel 1 goto manualpython
py -3.12 -c "import sys,struct,tkinter; assert sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8" 
if errorlevel 1 goto manualpython

:createenv
py -3.12 -m venv "%ENV%"
if errorlevel 1 goto failed
if not exist "%PY%" goto failed

:installpackages
"%PY%" -c "import sys,struct,tkinter; assert sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8; print(sys.version)"
if errorlevel 1 goto badenv
"%PY%" -m pip install --only-binary=:all: -r requirements.txt
if errorlevel 1 goto packagefailed
"%PY%" -m pip check
if errorlevel 1 goto packagefailed
"%PY%" -c "import tkinter,numpy,PIL,serial,onnxruntime,cv2,scipy; print('All dependencies ready.')"
if errorlevel 1 goto packagefailed

:ready
echo Python 3.12 environment ready.
if /i "%~1"=="--setup-only" goto setupdone
if /i "%~1"=="--train" goto train
"%PY%" detection_app.py
if errorlevel 1 goto failed
exit /b 0

:train
"%PY%" training_workbench.py
if errorlevel 1 goto failed
exit /b 0

:setupdone
echo Setup complete. Open START_Windows.bat to begin detection.
pause
exit /b 0

:manualpython
echo.
echo Open Command Prompt and run:  py install 3.12
echo If that command is unavailable, install 64-bit Python 3.12 from python.org.
echo Include Tcl/Tk and the Python launcher. Then run this file again.
pause
exit /b 1

:packagefailed
echo.
echo Dependency installation failed. Check the error above.
echo The launcher is using Python 3.12, not 3.15.
echo Check internet access, permissions and your package index.
pause
exit /b 1

:badenv
echo The .venv312 folder is missing a working 64-bit Python 3.12 runtime.
echo Rename ONLY the .venv312 folder in this project and run this file again.
pause
exit /b 1

:wrongfolder
echo Put this launcher in the extracted Smart Breadboard folder,
echo alongside detection_app.py, requirements.txt and models.
pause
exit /b 1

:cancelled
echo Setup cancelled. No dependencies were installed.
pause
exit /b 1

:failed
echo Setup or application failed. See the error above.
pause
exit /b 1

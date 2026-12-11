@echo off
setlocal
cd /d "%~dp0"
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=0"
set "PY=.venv312\Scripts\python.exe"
if exist "%PY%" (
  "%PY%" -c "import tkinter,numpy,PIL,cv2,scipy" >nul 2>&1
  if not errorlevel 1 goto launch
)
set "PY=.grid312\Scripts\python.exe"
if exist "%PY%" (
  "%PY%" -c "import tkinter,numpy,PIL,cv2,scipy" >nul 2>&1
  if not errorlevel 1 goto launch
)
echo The standalone grid workbench needs Python 3.12 x64 and four libraries.
echo It does not load neural models, access the camera, or download model weights.
choice /C YN /M "Install grid dependencies if permitted"
if errorlevel 2 goto done
py -3.12 -c "import tkinter,sys,struct; assert sys.version_info[:2]==(3,12) and struct.calcsize('P')==8"
if errorlevel 1 goto failed
if not exist "%PY%" py -3.12 -m venv .grid312
if errorlevel 1 goto failed
"%PY%" -m pip install --only-binary=:all: -r requirements_grid.txt
if errorlevel 1 goto failed
:launch
"%PY%" grid_workbench.py
if errorlevel 1 goto failed
goto done
:failed
echo Check that 64-bit Python 3.12 with tkinter is installed and university policy allows packages.
pause
:done
endlocal

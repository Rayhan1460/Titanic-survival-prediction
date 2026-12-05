@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto check_env
where py >nul 2>nul
if errorlevel 1 goto no_python
py -3.12 --version >nul 2>nul
if errorlevel 1 goto no_python
echo Creating Python 3.12 virtual environment...
py -3.12 -m venv .venv
if errorlevel 1 goto error
:check_env
.venv\Scripts\python.exe -c "import sys; assert sys.version_info[:2] in [(3,11),(3,12),(3,13)]" >nul 2>nul
if errorlevel 1 goto bad_env
.venv\Scripts\python.exe -c "import numpy,pandas,sklearn; assert (numpy.__version__,pandas.__version__,sklearn.__version__)==('2.3.5','2.2.3','1.8.0')" >nul 2>nul
if not errorlevel 1 goto launch
echo Installing required packages. Internet is needed for the first setup.
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto error
:launch
.venv\Scripts\python.exe app.py
if errorlevel 1 goto error
exit /b 0
:bad_env
echo Existing environment is not supported. Recreate it using:
echo py -3.12 -m venv --clear .venv
pause
exit /b 1
:no_python
echo Python 3.12 is required for a new environment.
echo Install using: winget install -e --id Python.Python.3.12
pause
exit /b 1
:error
echo Setup failed. Check the error above.
pause
exit /b 1

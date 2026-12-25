@echo off
setlocal
set "cpu=amd64"
if /i "%PROCESSOR_ARCHITECTURE%"=="ARM64" set "cpu=arm64"
if /i "%PROCESSOR_ARCHITEW6432%"=="ARM64" set "cpu=arm64"
if not exist "%~dp0%cpu%\python.exe" goto hostpython
"%~dp0%cpu%\python.exe" "%~dp0capacity.py" %*
exit /b %errorlevel%

:hostpython
where.exe py.exe >nul 2>&1
if errorlevel 1 goto python
py -3 "%~dp0capacity.py" %*
exit /b %errorlevel%
:python
python "%~dp0capacity.py" %*
exit /b %errorlevel%

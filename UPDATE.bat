@echo off
rem colibri: double-click to update the engine and the terminal (colibri update).
setlocal
set "c=%LOCALAPPDATA%\colibri\bin\colibri.cmd"
if not exist "%c%" (
  echo colibri is not installed yet: double-click START-HERE.bat first.
  pause
  exit /b 1
)
call "%c%" update
pause

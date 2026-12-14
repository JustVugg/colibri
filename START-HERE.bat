@echo off
rem colibri: double-click to install the colibri command and start `colibri launch`.
rem It runs install.ps1 (beside this file, else the newest from GitHub): no administrator rights, nothing compiled.
setlocal
set "here=%~dp0"
set "feedarg="
if exist "%here%feed\colibri-components.json" set "feedarg=-Feed "%here%feed""
if exist "%here%install.ps1" (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%here%install.ps1" %feedarg%
) else (
  powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://raw.githubusercontent.com/JustVugg/colibri/main/install.ps1 | iex"
)
if errorlevel 1 pause

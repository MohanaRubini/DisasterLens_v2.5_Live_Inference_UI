@echo off
cd /d "%~dp0"
where node >nul 2>nul
if errorlevel 1 (
 echo Install Node.js 22 or newer, then reopen VS Code.
 pause
 exit /b 1
)
node server.mjs --open
if errorlevel 1 pause

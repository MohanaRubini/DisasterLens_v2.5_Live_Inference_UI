@echo off
cd /d "%~dp0"
start "DisasterLens Vision" cmd /k call Start_Vision.cmd
call Start_Dashboard.cmd

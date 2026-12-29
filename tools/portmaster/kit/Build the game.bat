@echo off
rem Drag your disc image onto this file, or open it and it will ask.
chcp 65001 >nul
title Dragon Quest VIII
"%~dp0python\python.exe" "%~dp0build_game.py" %*
echo.
pause

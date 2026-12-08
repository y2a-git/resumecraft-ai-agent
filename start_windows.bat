@echo off
title ResumeCraft AI
echo Starting ResumeCraft AI (Local Resume Builder and Interview Agent)...
python agent.py
if %errorlevel% neq 0 (
    echo.
    echo Python 3 was not found. Install it from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during installation.
    pause
)
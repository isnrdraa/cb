@echo off
REM Quick launcher untuk FTI RAG Telegram Bot (Windows)
echo ====================================================================
echo                 FTI RAG TELEGRAM BOT LAUNCHER
echo ====================================================================
echo.

REM Check if token is set
if "%TELEGRAM_BOT_TOKEN%"=="" (
    echo [!] TELEGRAM_BOT_TOKEN not set in environment
    echo.
    echo Please set it first:
    echo   $env:TELEGRAM_BOT_TOKEN="your_token_here"
    echo.
    echo Or edit telegram_bot.py line 28 directly
    echo.
    pause
    exit /b 1
)

echo [*] Token found in environment
echo [*] Starting bot...
echo.

python telegram_bot.py

pause


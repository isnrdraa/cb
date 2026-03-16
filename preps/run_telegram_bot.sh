#!/bin/bash
# Quick launcher untuk FTI RAG Telegram Bot (Linux/Mac)

echo "===================================================================="
echo "                 FTI RAG TELEGRAM BOT LAUNCHER"
echo "===================================================================="
echo ""

# Check if token is set
if [ -z "$TELEGRAM_BOT_TOKEN" ]; then
    echo "[!] TELEGRAM_BOT_TOKEN not set in environment"
    echo ""
    echo "Please set it first:"
    echo "  export TELEGRAM_BOT_TOKEN=\"your_token_here\""
    echo ""
    echo "Or edit telegram_bot.py line 28 directly"
    echo ""
    exit 1
fi

echo "[*] Token found in environment"
echo "[*] Starting bot..."
echo ""

python3 telegram_bot.py


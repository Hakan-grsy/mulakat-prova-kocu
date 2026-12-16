@echo off
chcp 65001 >nul
title Mulakat Prova Kocu
rem Arayuzu tek tikla baslatir: sanal ortami kullanir, tarayicida http://localhost:8501 acilir.
rem Kapatmak icin bu pencereyi kapatin ya da Ctrl+C.
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set YOLO_AUTOINSTALL=false
if not exist ".venv\Scripts\streamlit.exe" (
    echo Sanal ortam bulunamadi. Once kurulum: python -m venv .venv ve pip install -r requirements.txt
    pause
    exit /b 1
)
echo Mulakat Prova Kocu baslatiliyor... Tarayici birazdan acilacak.
".venv\Scripts\streamlit.exe" run app.py
pause

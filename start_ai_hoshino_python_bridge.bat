@echo off
title Ai Hoshino Python Brain + Bridge
cd /d D:\projetoVtuberIA

REM A bridge Discord.Net sobe automaticamente em http://127.0.0.1:8787/
REM Execute este .bat antes do Discord.Net.

if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
python main.py
pause

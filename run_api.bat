@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
set MODEL_PATH=artifacts\best_flood_unet.pth
uvicorn backend.main:app --host 127.0.0.1 --port 8000

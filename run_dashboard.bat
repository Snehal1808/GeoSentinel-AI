@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
set GEOSENTINEL_API_URL=http://127.0.0.1:8000
streamlit run app.py

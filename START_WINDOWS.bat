@echo off
cd /d "%~dp0"
call conda activate trustissues
if errorlevel 1 goto fail
python -m streamlit run app.py
:fail
pause

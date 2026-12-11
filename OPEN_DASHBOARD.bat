@echo off
cd /d "%~dp0"
call conda activate trustissues
python -m streamlit run app.py
pause

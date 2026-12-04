@echo off
cd /d "%~dp0app"
echo Starting AFDA Dashboard at http://localhost:8501 ...
python -m streamlit run streamlit_app.py --server.port 8501
pause

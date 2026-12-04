@echo off
cd /d "%~dp0app"
echo Installing Python packages for AFDA Dashboard...
python -m pip install -r requirements.txt
echo Done! Run run_demo.bat to open the dashboard at http://localhost:8501
pause

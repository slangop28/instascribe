@echo off
cd /d %~dp0
call venv\Scripts\activate.bat
echo.
echo  InstaScribe starting at http://localhost:7860
echo.
python app.py
pause

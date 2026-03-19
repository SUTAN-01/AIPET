@echo off
echo The API is currently running...
start runtime\python.exe api_v2.py

echo Wait for 18 seconds...
timeout /t 18 /nobreak

echo The main process is currently running...
runtime\python.exe mytest6_2.py

echo All scripts have been activated!
pause

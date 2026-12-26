@echo off
rem NovaMind-VL local agent launcher
cd /d "%~dp0.."
python -m uvicorn serve.server:app --host 127.0.0.1 --port 8787

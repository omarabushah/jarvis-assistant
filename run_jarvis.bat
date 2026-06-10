@echo off
cd /d "C:\Users\omarw\jarvis"
call .venv\Scripts\activate
uvicorn main:app --host 127.0.0.1 --port 8000

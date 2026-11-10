@echo off
rem Process everything in the inbox right now (visible window), then exit.
cd /d C:\Users\palag\class-transcriber
.venv\Scripts\python transcriber.py --once
pause

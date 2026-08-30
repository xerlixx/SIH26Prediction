@echo off
setlocal
cd /d "c:\Users\abhyudaya\SIH2026\sih_pipeline"

echo Running ingest_real.py...
.\.venv\Scripts\python.exe src\ingest_real.py
if %ERRORLEVEL% neq 0 exit /b %ERRORLEVEL%

echo Running features.py...
.\.venv\Scripts\python.exe src\features.py
if %ERRORLEVEL% neq 0 exit /b %ERRORLEVEL%

echo Running targets.py...
.\.venv\Scripts\python.exe src\targets.py
if %ERRORLEVEL% neq 0 exit /b %ERRORLEVEL%

echo Running train.py...
.\.venv\Scripts\python.exe src\train.py
if %ERRORLEVEL% neq 0 exit /b %ERRORLEVEL%

echo Running generate_full_ranking.py...
.\.venv\Scripts\python.exe src\generate_full_ranking.py
if %ERRORLEVEL% neq 0 exit /b %ERRORLEVEL%

echo Running export_web_data.py...
.\.venv\Scripts\python.exe src\export_web_data.py
if %ERRORLEVEL% neq 0 exit /b %ERRORLEVEL%

echo Pipeline finished successfully!

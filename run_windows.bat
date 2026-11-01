@echo off
cd /d "%~dp0"

rem ── Refresh PATH so newly-installed tools (e.g. FFmpeg via winget) are found ──
for /f "tokens=2*" %%A in ('reg query "HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Environment" /v Path 2^>nul') do set "SYS_PATH=%%B"
for /f "tokens=2*" %%A in ('reg query "HKCU\Environment" /v Path 2^>nul') do set "USR_PATH=%%B"
set "PATH=%SYS_PATH%;%USR_PATH%"

rem ── Create venv and install deps if needed ──
if not exist .venv\Scripts\python.exe (
  py -m venv .venv
  call .venv\Scripts\python.exe -m pip install --upgrade pip
  call .venv\Scripts\python.exe -m pip install -r requirements.txt
)

echo.
echo ============================================
echo   Saliency Lab starting on port 8000
echo   Open http://127.0.0.1:8000 in your browser
echo   Press Ctrl+C to stop
echo ============================================
echo.

call .venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000

@echo off
setlocal
cd /d "%~dp0"
echo FRSim REBUILT beginner setup: CPU-only environment
if not exist "tools\nn\train.py" (
  echo ERROR: Extract these .bat files into your rebuilt-sim-2026 folder.
  pause
  exit /b 1
)
where node >nul 2>nul || (echo ERROR: Install Node.js LTS from https://nodejs.org/ & pause & exit /b 1)
where py >nul 2>nul || (echo ERROR: Install Python 3.11 or 3.12 and enable the Python launcher. & pause & exit /b 1)
node -e "process.exit(Number(process.versions.node.split('.')[0]) >= 20 ? 0 : 1)" || (echo ERROR: Node 20 or newer is required. & pause & exit /b 1)
call npm install || (echo ERROR: npm install failed. & pause & exit /b 1)
if not exist ".venv\Scripts\python.exe" (
  py -3 -m venv .venv || (echo ERROR: Could not make a Python environment. & pause & exit /b 1)
)
.venv\Scripts\python.exe -m pip install --upgrade pip || (echo ERROR: pip update failed. & pause & exit /b 1)
.venv\Scripts\python.exe -m pip install numpy || (echo ERROR: numpy install failed. & pause & exit /b 1)
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu || (echo ERROR: CPU PyTorch install failed. & pause & exit /b 1)
.venv\Scripts\python.exe -c "import torch,numpy; print('PyTorch:',torch.__version__,'CPU training:',not torch.cuda.is_available())" || (echo ERROR: Cannot import PyTorch or NumPy. & pause & exit /b 1)
echo.
echo Setup finished. Next: 02-train-first-bot.bat
pause

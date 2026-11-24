@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (echo ERROR: Run 01-setup-cpu.bat first. & pause & exit /b 1)
if exist "runs\beginner-cpu\ckpt.pt" (
  echo A training checkpoint already exists. Use 03-continue-training.bat to keep it.
  pause
  exit /b 1
)
echo Starting your FIRST small CPU training experiment...
echo Robot 4414, 1v1, 2 physics workers, built-in Scorer teacher.
.venv\Scripts\python.exe tools\nn\train.py --device cpu --workers 2 --run beginner-cpu --robots 4414 --teams 1 --teacher scorer --teacher-skill champs --teacher-warmup 5 --hidden 128 64 --critic 256 128 --batch 1024 --minibatch 256 --chunk 128 --total-steps 20480
if errorlevel 1 (echo Training ended with an error.) else (echo Training run finished.)
echo Check runs\beginner-cpu\ckpt.pt and js\nn\driver.json
pause

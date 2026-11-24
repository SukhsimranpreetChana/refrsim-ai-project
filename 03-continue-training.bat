@echo off
setlocal
cd /d "%~dp0"
if not exist "runs\beginner-cpu\ckpt.pt" (echo ERROR: Run 02-train-first-bot.bat before resuming. & pause & exit /b 1)
echo Continuing the same neural network on CPU up to 200,000 total decisions...
.venv\Scripts\python.exe tools\nn\train.py --device cpu --workers 2 --run beginner-cpu --resume --robots 4414 --teams 1 --teacher scorer --teacher-skill champs --batch 1024 --minibatch 256 --chunk 128 --total-steps 200000
if errorlevel 1 (echo Training ended with an error.) else (echo Training run finished.)
pause

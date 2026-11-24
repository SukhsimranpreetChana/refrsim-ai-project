FRSim / 2026 REBUILT: Windows CPU neural-network starter
=======================================================
These files are helpers for the public open-source simulator
  https://github.com/TylerHandel/rebuilt-sim-2026
They do not connect to rebuilt.frsim.com or control its multiplayer game.

1. Install Python 3.11 or 3.12 (64-bit), Node.js LTS, Git for Windows.
2. Open Command Prompt and run:
      cd /d %USERPROFILE%\Documents
      git clone https://github.com/TylerHandel/rebuilt-sim-2026.git
      cd rebuilt-sim-2026
3. Unzip the CONTENTS of this starter ZIP into the folder above, next to start.bat.
4. Double-click 01-setup-cpu.bat. This creates a local .venv and installs CPU PyTorch.
   DO NOT run the project's nn-setup.bat, since it installs NVIDIA CUDA PyTorch.
5. Double-click start.bat; the local simulator normally opens at http://localhost:8765
6. Double-click 02-train-first-bot.bat (small/short experiment).
7. Double-click nn-dashboard.bat; choose beginner-cpu if needed.
8. In the local simulator menu select "Your robot driven by" -> "Neural net (watch)".
9. Double-click 03-continue-training.bat to extend the same experiment.

Stops: Use Ctrl+C once in a running training terminal to save and stop.
Files: runs\beginner-cpu\ckpt.pt (training checkpoint)
       js\nn\driver.json (exported game policy)
You may need to refresh or finish/restart a match to use the newest network.

Caution: 20,480 decisions is a functionality test, not enough for a strong agent.
CPU training can be quite slow. The initial script uses just two workers.
The trainer is maintained by third parties and may change upstream.
Avoid running unknown third-party scripts unless you trust their source.
For online FRSim, game controls, state access and permission for bot use
have NOT been verified.

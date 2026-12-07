# Blue 4414 scoring checkpoint

The standard 6 Hz headless match scored **755 personal FUEL with zero fouls** on seeds 68815 and 71910. Both runs used the right TRENCH start and eight preload FUEL.

The controller keeps collecting through a sharp Shift 4 turn while briefly releasing the score trigger. In End Game it chooses midfield pickup routes from visible FUEL. The Windows route selector passed offline input tests. Live match scoring remains unverified.

## Windows practice match

Use the existing FRSim virtual Xbox and Tesseract setup. Select Blue 4414, Singleplayer Normal, and the right TRENCH start. Use your window's capture rectangle for `--screen`, then focus FRSim and arm the controller with F8.

```powershell
python tools/nn/frsim-match.py --screen '0,0,2560,1384' --solo-feed --expert-cycles --expert-route tools/nn/frsim-4414-755-route.json --log runs/frsim-4414-755-live.jsonl
```

## Headless benchmark

```powershell
node --import ./tools/node-env.mjs tools/nn/frsim-transfer.mjs --benchmark --solo-feed --drive analog --expert-cycles --start rightTrench --pose=-3.7415,3.414,.2803 --adapter tools/nn/frsim-4414-transfer-heads.json --expert-route tools/nn/frsim-4414-755-route.json --seed 68815
```

The run on seed 71910 also used `--hopper-occlusion`. The result reports the robot's personal FUEL under `reward.robot_fuel`.

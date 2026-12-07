# Blue 4414 scoring checkpoint

The staged route reached **794 personal FUEL with zero fouls** in a full 6 Hz headless match. It sweeps the midfield FUEL earlier in Shift 1, releases the pass trigger through the center crossing, and briefly holds shots through a sharp Shift 4 turn. End Game pickup paths use the visible FUEL.

| Seed | 755 route | Staged route |
| --- | ---: | ---: |
| 68815 | 755 | 783 |
| 71910 | 755 | 758 |
| 72603 | 716 | 794 |
| 72604 | 682 | 687 |

These runs used the right TRENCH start and eight preload FUEL. The even seeds used simulated hopper occlusion. All eight runs recorded zero fouls.

## Windows practice match

Use your existing FRSim virtual Xbox and Tesseract setup. Select Blue 4414, Singleplayer Normal, and the right TRENCH start. Use your window's capture rectangle for `--screen`, then focus FRSim and arm the controller with F8.

```powershell
python tools/nn/frsim-match.py --screen '0,0,2560,1384' --solo-feed --expert-cycles --expert-route tools/nn/frsim-4414-staged-route.json --log runs/frsim-4414-staged-live.jsonl
```

The Windows route selector passed offline input tests. Live match scoring remains unverified.

## Headless benchmark

```powershell
node --import ./tools/node-env.mjs tools/nn/frsim-transfer.mjs --benchmark --solo-feed --drive analog --expert-cycles --start rightTrench --pose=-3.7415,3.414,.2803 --adapter tools/nn/frsim-4414-transfer-heads.json --expert-route tools/nn/frsim-4414-staged-route.json --seed 72603
```

Read the robot's personal FUEL under `reward.robot_fuel`.

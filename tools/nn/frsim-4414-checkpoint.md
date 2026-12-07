# Blue 4414 scoring checkpoint

The 803 route scored **803 personal FUEL with zero fouls** in a full 6 Hz headless match on seed 72603. Both new routes sweep midfield earlier in Shift 1 and release the score trigger at the center crossing and through a sharp Shift 4 turn. The 803 route also changes the loaded return over the BUMP. End Game pickup paths use visible FUEL.

| Seed | 755 route | 800 route | 803 route |
| --- | ---: | ---: | ---: |
| 68815 | 755 | 764 | 768 |
| 71910 | 755 | 742 | 703 |
| 72603 | 716 | 800 | 803 |
| 72604 | 682 | 741 | 751 |

These runs used the right TRENCH start and eight preload FUEL. The even seeds used simulated hopper occlusion. All runs in the table recorded zero fouls.

## Windows practice match

Use your existing FRSim virtual Xbox and Tesseract setup. Select Blue 4414, Singleplayer Normal, and the right TRENCH start. The command uses the 800 route, which had the better average across these four seeds. Use your window's capture rectangle for `--screen`, then focus FRSim and arm the controller with F8.

```powershell
python tools/nn/frsim-match.py --screen '0,0,2560,1384' --solo-feed --expert-cycles --expert-route tools/nn/frsim-4414-800-route.json --log runs/frsim-4414-800-live.jsonl
```

The Windows route selector passed offline input tests. Live match scoring remains unverified.

## Headless benchmark

```powershell
node --import ./tools/node-env.mjs tools/nn/frsim-transfer.mjs --benchmark --solo-feed --drive analog --expert-cycles --start rightTrench --pose=-3.7415,3.414,.2803 --adapter tools/nn/frsim-4414-transfer-heads.json --expert-route tools/nn/frsim-4414-803-route.json --seed 72603
```

Read the robot's personal FUEL under `reward.robot_fuel`.

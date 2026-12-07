# Blue 4414 scoring checkpoint

The 803 route scored **803 personal FUEL with zero fouls** in a full 6 Hz headless match on seed 72603. Both new routes sweep midfield earlier in Shift 1 and release the score trigger at the center crossing and through a sharp Shift 4 turn. The 803 route also changes the loaded return over the BUMP. End Game pickup paths use visible FUEL.

| Seed | 755 route | 800 route | 803 route |
| --- | ---: | ---: | ---: |
| 68815 | 755 | 764 | 768 |
| 71910 | 755 | 742 | 703 |
| 72603 | 716 | 800 | 803 |
| 72604 | 682 | 741 | 751 |

These runs placed Blue 4414 at x = −3.7415 m, z = +3.414 m with eight preload FUEL and let the benchmark controller drive during AUTO and Teleop. The even seeds used simulated hopper occlusion. All runs in the table recorded zero fouls.

## Live 4414 in FRSim on Windows

Open [FRSim REBUILT](https://rebuilt.frsim.com/) and choose **Singleplayer**, **Blue**, and **4414 RIPCURRENT**. Select **Normal match** under **Rules**. Place 4414 at either starting trench and leave the robot facing straight down the field. The driver centers the robot through the trench before turning toward midfield.

The live controller uses Tesseract, the `vgamepad` Python package, and the ViGEmBus Windows driver. If startup reports `VIGEM_ERROR_BUS_NOT_FOUND`, install the driver using PowerShell or the [official ViGEmBus installer](https://github.com/nefarius/ViGEmBus/releases/tag/v1.22.0).

```powershell
winget install --id ViGEm.ViGEmBus --exact --source winget --version 1.22.0
```

Restart Windows if prompted. If Python reports a missing `vgamepad` module, run `python -m pip install vgamepad` with the same Python you use for FRSim. Check that Python can create the virtual controller before starting a match.

```powershell
python -c "import vgamepad as vg; pad = vg.VX360Gamepad(); pad.update(); print('Virtual Xbox 360 OK')"
```

Run the controller from PowerShell in the GitHub checkout. Use the game window's capture rectangle for `--screen`. Focus FRSim, hold **F8** once to arm, and select **Start Match**.

```powershell
python tools/nn/frsim-match.py --screen '0,0,2560,1384' --solo-feed --expert-cycles --expert-route tools/nn/frsim-4414-live-route.json --log runs/frsim-4414-live-v2.jsonl
```

Look for `Expert route active.` in the terminal. During a parked volley the driver holds the chassis heading and releases the intake. It can briefly release the intake after a stalled pickup, commit to a missed pile, or push a dense batch over an open bump during an inactive shift. Ground detections come from the current camera image and a short memory of recent views. Leave FRSim focused through the results screen so the log can read personal FUEL.

## Headless benchmark

Reproduce the earlier 803 headless benchmark with the expert route driving both AUTO and Teleop. Personal FUEL appears under `reward.robot_fuel`.

```powershell
node --import ./tools/node-env.mjs tools/nn/frsim-transfer.mjs --benchmark --solo-feed --drive analog --expert-cycles --start rightTrench --pose=-3.7415,3.414,.2803 --adapter tools/nn/frsim-4414-transfer-heads.json --expert-route tools/nn/frsim-4414-803-route.json --seed 72603
```

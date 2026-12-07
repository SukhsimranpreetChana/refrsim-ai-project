# Blue 4414 scoring checkpoint

The 803 route scored **803 personal FUEL with zero fouls** in a full 6 Hz headless match on seed 72603. Both new routes sweep midfield earlier in Shift 1 and release the score trigger at the center crossing and through a sharp Shift 4 turn. The 803 route also changes the loaded return over the BUMP. End Game pickup paths use visible FUEL.

| Seed | 755 route | 800 route | 803 route |
| --- | ---: | ---: | ---: |
| 68815 | 755 | 764 | 768 |
| 71910 | 755 | 742 | 703 |
| 72603 | 716 | 800 | 803 |
| 72604 | 682 | 741 | 751 |

These runs placed Blue 4414 at x = −3.7415 m, z = +3.414 m with eight preload FUEL and let the benchmark controller drive during AUTO and Teleop. The even seeds used simulated hopper occlusion. All runs in the table recorded zero fouls.

## Windows Practice with Diagonal midfield

From the GitHub checkout, run `python serve.py --open` to open the simulator. In **Practice**, select **Blue 4414**, **Diagonal midfield (4414)** for AUTO, and eight preload FUEL. Leave **Your robot driven by** set to **You**. The simulator places and angles the robot at Right Trench automatically.

The live controller uses Tesseract, the `vgamepad` Python package, and the ViGEmBus Windows driver. If startup reports `VIGEM_ERROR_BUS_NOT_FOUND`, install the driver using PowerShell or the [official ViGEmBus installer](https://github.com/nefarius/ViGEmBus/releases/tag/v1.22.0).

```powershell
winget install --id ViGEm.ViGEmBus --exact --source winget --version 1.22.0
```

Restart Windows if prompted. If Python reports a missing `vgamepad` module, run `python -m pip install vgamepad` with the same Python you use for FRSim. Check that Python can create the virtual controller before starting a match.

```powershell
python -c "import vgamepad as vg; pad = vg.VX360Gamepad(); pad.update(); print('Virtual Xbox 360 OK')"
```

Run the controller from a second PowerShell window in the same checkout. Use the game window's capture rectangle for `--screen`. Focus the simulator, hold **F8** once to arm, and select **Start Match**.

```powershell
python tools/nn/frsim-match.py --screen '0,0,2560,1384' --solo-feed --expert-cycles --expert-route tools/nn/frsim-4414-diagonal-route.json --restart-key backspace --log runs/frsim-4414-diagonal-live.jsonl
```

Look for `Expert route active.` in the terminal. The start check accepts the Right Trench lane and early motion out of it. Leave the simulator focused through the results screen so the log can read the score.

In headless Practice on seed 68815, the diagonal preset reached midfield after **1.5 seconds** compared with **4.0 seconds** using **Best for this robot**. The benchmark measures the first sample at x ≥ −1 m and |z| ≤ 2 m. The paired Teleop route takes the remaining AUTO load straight to a shooting position during Transition.

| Seed | Best for this robot + 800 route | Diagonal midfield + paired route |
| --- | ---: | ---: |
| 68815 | 728 | 797 |
| 71910 | 680 | 744 |
| 72603 | 746 | 755 |
| 72604 | 716 | 754 |

These are personal FUEL scores from the project simulator at 6 Hz with built-in AUTO control. All eight matches recorded zero fouls. Windows capture and input timing still need a live run.

On the hosted build, use **Blue 4414**, **Singleplayer Normal**, **Right Trench** and **Best for this robot** with `frsim-4414-800-route.json`. The updated start check accepts the stock lane from that build too.

## Headless benchmarks

Reproduce the menu preset and paired route with the built-in AUTO, then read personal FUEL under `reward.robot_fuel` and the midfield arrival time under `auto_midfield_s`.

```powershell
node --import ./tools/node-env.mjs tools/nn/frsim-transfer.mjs --benchmark --solo-feed --drive analog --expert-cycles --menu-auto diagonal4414 --adapter tools/nn/frsim-4414-transfer-heads.json --expert-route tools/nn/frsim-4414-diagonal-route.json --seed 68815
```

Reproduce the earlier 803 benchmark with the expert route driving both AUTO and Teleop.

```powershell
node --import ./tools/node-env.mjs tools/nn/frsim-transfer.mjs --benchmark --solo-feed --drive analog --expert-cycles --start rightTrench --pose=-3.7415,3.414,.2803 --adapter tools/nn/frsim-4414-transfer-heads.json --expert-route tools/nn/frsim-4414-803-route.json --seed 72603
```

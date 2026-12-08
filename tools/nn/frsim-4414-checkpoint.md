# Live Blue 4414 in FRSim on Windows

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
python tools/nn/frsim-match.py --screen '0,0,2560,1384' --solo-feed --adaptive-cycles --log runs/frsim-4414-adaptive-live.jsonl
```

Look for `Adaptive controller active.` in the terminal. Leave FRSim focused through the results screen so the log can read personal FUEL.

The adaptive driver compares reachable home pickups with broader midfield sweeps using observed FUEL, intake width, travel, return time and the HUB clock. It begins another trip when the hopper empties and a return can still score. Late in the match, it collects reachable home FUEL while keeping the scoring trigger available. The checkpoint helps break close decisions. Field tags locate the robot relative to the HUB, BUMPS and TRENCHES, and a short memory retains recent FUEL observations when they go out of view.

During an inactive shift, the driver passes in clear lanes and saves the last pickup for the next scoring window. A loose-FUEL push requires an open TRENCH, a clear route under the arm and a pile already in the lane. A loaded return uses a BUMP. The driver aligns with the chosen crossing before moving through it and holds its heading during a parked volley.

The last Windows run using the expert route recorded 549 personal FUEL and 566 alliance points. It held the final replay waypoint with an empty hopper for about eight seconds. The expert route now hands off to the adaptive driver if that final waypoint runs dry or a stationary robot has an empty hopper and a clearly better midfield refill available.

Four 6 Hz headless adaptive runs with one frame of observation delay scored 510–577 personal FUEL with zero fouls. The adaptive route selection and late recovery can also be checked against recorded Windows frames. The adaptive mode still needs a complete Windows run to establish its live score.

## Earlier headless benchmarks

| Seed | 755 route | 800 route | 803 route |
| --- | ---: | ---: | ---: |
| 68815 | 755 | 764 | 768 |
| 71910 | 755 | 742 | 703 |
| 72603 | 716 | 800 | 803 |
| 72604 | 682 | 741 | 751 |

These 6 Hz runs placed Blue 4414 at x = −3.7415 m, z = +3.414 m with eight preload FUEL. The even seeds used simulated hopper occlusion. All runs in the table recorded zero fouls.

Reproduce the earlier 803 headless benchmark with the expert route driving both AUTO and Teleop. Personal FUEL appears under `reward.robot_fuel`.

```powershell
node --import ./tools/node-env.mjs tools/nn/frsim-transfer.mjs --benchmark --solo-feed --drive analog --expert-cycles --start rightTrench --pose=-3.7415,3.414,.2803 --adapter tools/nn/frsim-4414-transfer-heads.json --expert-route tools/nn/frsim-4414-803-route.json --seed 72603
```

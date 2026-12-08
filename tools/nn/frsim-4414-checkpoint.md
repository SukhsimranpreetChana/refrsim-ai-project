# Live Blue 4414 in FRSim on Windows

Open [FRSim REBUILT](https://rebuilt.frsim.com/) and choose **Singleplayer**, **Blue**, and **4414 RIPCURRENT**. Select **Normal match** under **Rules**. Place 4414 at either starting trench and leave the robot facing straight down the field. The driver centers the robot through the trench before turning toward midfield.

The live controller reads the HUD with Tesseract. Adaptive cycles can use the keyboard or a virtual Xbox 360 controller. For analog controls, install `vgamepad` and the ViGEmBus Windows driver. PowerShell can install ViGEmBus, and the project also distributes a [Windows installer](https://github.com/nefarius/ViGEmBus/releases/tag/v1.22.0).

```powershell
winget install --id ViGEm.ViGEmBus --exact --source winget --version 1.22.0
```

Restart Windows if prompted. If Python reports a missing `vgamepad` module, run `python -m pip install vgamepad` with the same Python you use for FRSim. Check that Python can create the virtual controller before starting a match.

```powershell
python -c "import vgamepad as vg; pad = vg.VX360Gamepad(); pad.update(); print('Virtual Xbox 360 OK')"
```

Run the controller from PowerShell in the GitHub checkout. Use the game window's capture rectangle for `--screen`. Focus FRSim, hold **F8** once to arm, and select **Start Match**.

```powershell
python tools/nn/frsim-match.py --screen '0,0,2560,1384' --solo-feed --adaptive-cycles --log runs/frsim-4414-teacher-live.jsonl
```

The terminal shows which controls are active. Adaptive cycles use the keyboard if the virtual device fails to initialize or the tagged starting pose stays still for a second under forward Xbox input. Add `--keyboard-controls` to start on the keyboard. The opening uses the measured trench position and can move while the clock and hopper readings come in. Setup time has its own limit, and the match timer starts when play is first detected. Leave FRSim focused through the results screen so the log can read personal FUEL.

The adaptive driver compares reachable home pickups with broader midfield sweeps using observed FUEL, intake width, travel, return time and the HUB clock. The replay-trained network helps choose and steer through clear sweeps and recognize when to save a loaded hopper. Field tags locate the robot relative to the HUB, BUMPS and TRENCHES, and a short memory retains recent FUEL observations when they go out of view.

During an inactive shift, the driver passes in clear lanes and saves the last pickup for the next scoring window. A loose-FUEL push requires an open TRENCH, a clear route under the arm and a pile already in the lane. A loaded return uses a BUMP. The driver aligns with the chosen crossing before moving through it and holds its heading during a parked volley.

## Train the student from replays

Adaptive cycles load `frsim-4414-teacher-heads.json` by default. The heads use two official solo replays, including the 1,061-personal-FUEL demonstration, and two Tactical Hybrid coaching runs. The importer samples the recorded pose, hopper and FUEL changes at 6 Hz. It labels pickups, shots and passes from the replay and trains with camera-limited observations. The 9,490 training examples include mirrored views and coaching from states visited by the learner. On a separate 1,266-alliance-point replay, pass F1 rose from 0.03 to 0.80 and shot F1 from 0.87 to 0.96.

To train with fresh recordings, export one file per match and validate on a separate replay. Add more replay and coaching files after `--train`.

```powershell
New-Item -ItemType Directory -Force runs | Out-Null
node --import ./tools/node-env.mjs tools/nn/frsim-replay-learn.mjs --replay driver.frcreplay --out runs/driver.bin
node --import ./tools/node-env.mjs tools/nn/frsim-replay-learn.mjs --replay holdout.frcreplay --out runs/holdout.bin
node --import ./tools/node-env.mjs tools/nn/frsim-transfer.mjs --benchmark --relabel --solo-feed --adaptive-cycles --drive analog --adapter tools/nn/frsim-4414-transfer-heads.json --seed 61109 --pose=-3.863,-3.3955,0 --out runs/coach.bin
python tools/nn/train-frsim-transfer.py --prior-adapter tools/nn/frsim-4414-transfer-heads.json --replay-teacher --train runs/driver.bin runs/coach.bin --validation runs/holdout.bin --penalty 21 --out runs/teacher-heads.json
```

Pass `--adapter runs/teacher-heads.json` to the live command to use the newly trained heads. In six paired 6 Hz project-simulator matches with one frame of observation delay, the bundled student averaged 539 personal FUEL versus 526 with the previous adapter. Student results ranged from 486 to 591, with zero fouls. A complete Windows match is needed to establish the live FRSim score.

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

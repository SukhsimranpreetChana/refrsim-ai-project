# FRSim champion/challenger trainer

`frsim-train.py` improves the live 4414 driver in FRSim without losing ground. It keeps the best controller found so far as the **champion**. It tries one change at a time as a **challenger**, and promotes a challenger only after several live matches beat the champion's recent average.

[FRSIM-ROADMAP.md](FRSIM-ROADMAP.md) has the plan for reaching 1,000 points and for a driver that decides on its own instead of following a route, so it can play multiplayer.

## Why scores kept dropping from 500–600 to about 100

The logs in `runs/` show what happened:

| Log | Controller | Personal FUEL |
|---|---|---|
| `frsim-4414-stockpile-live.jsonl` | expert route, commit `da62140` | **549** |
| `frsim-4414-live-v2.jsonl` | expert route | 507 (HUD total; the results panel wasn't read) |
| `frsim-4414-recovery-live.jsonl` | `--adaptive-cycles`, teacher heads | 271 |
| `frsim-4414-teacher-live.jsonl` | `--adaptive-cycles`, teacher heads | 145 |

Each new idea became the default after a single match, often on the strength of simulator results. Two things make that unreliable:

* **One match varies by about ±60 FUEL.** A single good or bad match proves little.
* **Simulator gains often don't carry over to FRSim.** The live game's camera, HUD timing and FUEL physics differ from the project simulator.

So the 549-point expert route was replaced by the adaptive planner, which scored 145–271 live. Nothing kept the better driver around.

The trainer changes this:

1. The champion is pinned to a git commit plus parameter settings in `frsim-champion.json`. It runs from an extracted copy of that commit (`runs/trainer/code/<sha>/`), so edits in the working tree can't change it.
2. A challenger is the current code with one set of parameter changes.
3. A challenger is promoted only after at least `--confirm` matches (3 by default) with an average at least `--margin` (25) FUEL above the champion, and a gain clearly larger than the match-to-match noise. A challenger that falls clearly behind is dropped early.
4. The champion is re-run every few matches, so a lucky early score can't set an unreachable bar.

The current champion is `current-code-defaults` at `28ef57d`: the expert route with default settings. It averages **518** over 3 live trainer matches. `parity` confirms that today's code with default settings makes the same 942 of 942 decisions as the champion on the 549 log.

## The 2921-point scores were misreads

`status` once showed a best live score of 2921 and a champion mean of 1118. Those scores weren't real. In two matches the HUD OCR misread the blue score as 2921 at the start of AUTO. The reader only accepted a score once it had seen it twice, and it rejected any later reading that went down, so the misread stuck for the whole match. With no results-screen breakdown, the trainer recorded the stuck HUD total.

Three fixes:

* **A ceiling on HUD scores.** `frsim-match.py` rejects any score above 60 + 14 points per elapsed second (about 2,440 at the buzzer). If a confirmed score is above the ceiling, it's dropped and a fresh reading replaces it.
* **Checks before a score counts.** A live score is marked invalid if it's above 2,400, if the HUD total started above 0, or if the HUD score changed fewer than 5 times during the match.
* **`revalidate`** applies those checks to `history.jsonl` and the champion's stats. It keeps the old file as `history.jsonl.bak`. It has already been run: the real live scores are 445–650.

Promotion now also requires the challenger's **median** to beat the champion, so one outlier can't carry a promotion.

```powershell
python tools/nn/frsim-train.py revalidate
```

## Why every match followed the same route

The live driver replays a 1,251-FUEL expert route by match time. At 70 s it drives to wherever the expert was at 70 s, whatever FUEL the camera sees. The earlier challengers only tuned how closely it tracks that route, so every match looked the same.

[frsim-decisions.mjs](frsim-decisions.mjs) adds decisions that leave the route when the field calls for it, then hand back to it. Each one is off in the champion and is a separate challenger:

| Setting | What it does | Main knobs |
|---|---|---|
| `field_play` | The decision-led driver for lit windows. Every 0.3 s it compares what the camera sees with what the route is about to do, and takes over only when it clearly does better. It sweeps a pile holding more FUEL than the route will pass in the next 4 s, makes a short trip to the HUB outflow when the hopper is empty and the route has nothing ahead, brings a full hopper home from a trip, and empties the hopper before the route sets off. AUTO, the transition and the dark shifts stay on the route. | `play_margin` 6, `play_horizon_s` 4, `play_min_fuel` 6, `play_trip_min_fuel` 10, `play_reach_m` 4, `play_sweep_speed` 1.0, `play_trip_fill` 0.2, `play_full_fill` 0.75, `play_handback_s` 2 |
| `zone_sweep` | During a lit window inside the alliance zone, it sweeps the biggest pile within reach if the route won't pass it in the next few seconds. It chains sweeps to clear one side of the zone and keeps shooting while it drives. It only leaves the route if it can be back before the route heads out. | `zone_min_fuel` 8, `zone_margin` 6, `zone_reach_m` 3.2, `zone_speed` 0.9, `zone_horizon_s` 4, `zone_hold` |
| `full_return` | When the hopper is full during a lit window outside the zone, it comes home early, empties the hopper, then rejoins the route. It skips this if the route is already heading home or the window will close first. | `full_fill` 0.82 |

Two things the first live `full_return` match (398) taught, now built into every decision:

* **The HUD's "hopper high" flag doesn't mean full.** It read true at 14–43% full, so the robot ran home with partial loads in AUTO and at the start of End Game. Only the fill reading decides now.
* **A hopper reading of 0 can mean "hidden".** The reading drops to 0 for a moment when the hopper is out of view. Shooting can't empty the hopper faster than about 15% a second, so `field_play` ignores a faster drop.

Field play counts only FUEL the intake can really reach. A FUEL pressed against a wall is picked up only by driving into that wall, not along it. Field play also doesn't go back to a spot it swept in the last 8 seconds. Without these, the simulator robot spent the End Game shuttling between two corners, chasing FUEL it couldn't collect.
| `pile_seek` | Lets the live camera planner leave the route for a big pile during the dark-shift collection trips. | `pile_min_fuel` 28, `pile_margin` 17 |

Simulator screening on 8 paired seeds (72601–72608) against the champion's settings (624 FUEL average):

| Challenger | Average | Change |
|---|---|---|
| `full_return` | 651 | **+27** |
| `zone_sweep` | 643 | +19 |
| `field_play` | 617 | −7 |
| `field_play` with `play_margin` 3 and `play_trip_min_fuel` 7 | 614 | −10 |
| `zone_sweep` + `full_return` | 621 | −3 |
| `pile_seek` with an 18-FUEL pile and a margin of 8 | 621 | −3 |
| `pile_seek` | 602 | −22 |

The simulator feeds FUEL where the expert's FUEL was, so the route already sweeps the simulator's FUEL well and the decisions rarely find something better. Live, FUEL isn't where the route expects: in the first `full_return` match the robot drove the zone walls with an empty hopper for much of shift 2 while the camera saw 90–100 FUEL. Only live matches decide.

An earlier version of `field_play` ignored the route in lit windows entirely. It scored 423 in the simulator. The route's End Game trips to the middle of the field collect 50–75 FUEL each, and its shift 2 laps of the zone walls sweep the stockpile it built in shift 1. Field play now leaves both to the route.

To see what a controller does step by step in the simulator, set `FRSIM_TRACE` to a file path. The benchmark then writes one JSON line per decision: time, phase, position, cargo, the decision and its target.

## Where the next 450 points are

`analyze` splits a match by period and compares it with a 1,000-point plan and the 1,242-point expert replay:

| Period | 549 match | Plan for 1,000 | Expert replay |
|---|---|---|---|
| AUTO (20 s) | 64 | 120 | 155 |
| Transition (10 s) | 61 | 50 | 53 |
| Shifts 1 and 3 (HUB dark) | 0, 0 | 25, 25 | 60, 56 |
| Shifts 2 and 4 (HUB lit) | 196, 185 | 250, 250 | 309, 306 |
| End Game (30 s) | **43** | 280 | 303 |

End Game is the largest gap. In the 549 match the robot spent 16 s parked with an empty hopper while the HUB was lit, and 37 s lit without scoring. Scored FUEL leaves the HUB on the neutral-zone side, so a pile builds up just past the alliance line. The new **recirculation** behaviour (`frsim-recirc.mjs`) collects that outflow and brings it back over a BUMP whenever the route stalls during a lit window. It is off in the champion and is the first set of challengers to try.

## Before the first run

Set up FRSim, ViGEmBus, `vgamepad` and Tesseract as described in [frsim-4414-checkpoint.md](frsim-4414-checkpoint.md). Then find the capture rectangle of the FRSim window. The examples use `0,0,2560,1384`.

Commit your changes before a live run. A promoted challenger is pinned to a commit, so the trainer refuses to run live with uncommitted controller code in `js/` or `tools/nn`. Docs, tests and the trainer itself don't count. Add `--allow-dirty` to try it anyway; then a winner is reported but can't be pinned until you commit.

## Commands

Run every command from the repository root.

**Show progress.** The champion, its live record, the best challengers, and a bar toward 1,000.

```powershell
python tools/nn/frsim-train.py status
```

**Play the champion once.** This replaces the old `frsim-match.py --adaptive-cycles` command. Focus FRSim, hold **F8** once to arm, and start the match. Add `--record` to count the match toward the champion's average. An analysis prints at the end.

```powershell
python tools/nn/frsim-train.py play --screen '0,0,2560,1384' --record
```

**Train unattended.** This plays champion and challenger matches back to back. Start the first match yourself after arming with F8. Leave the PC alone while it plays. Press **F8** to stop; progress is saved after every match and the next run continues from there.

You don't need to press **Play again**. After each match the trainer presses **R**. If no match has started 5 seconds later, it reads the whole screen with OCR and clicks **Play again**, retrying every 2.5 seconds. The button reads "Counting" while the score animation runs, and it isn't clicked then.

If OCR can't find the button, the trainer falls back on the menu's own controls. From the second miss it presses **A** on the virtual Xbox pad each attempt: FRSim's controller navigation selects the primary button (**Play again**) on the first press and activates it on the next. From the third miss it also presses Enter on every other attempt. After 30 seconds without a new match it stops and saves progress.

The search runs on its own thread, because one whole-screen pass takes about 3 seconds. The first version ran it inline, and every HUD read went stale while it ran. A restarted match then never looked started, so the robot stood still while the trainer kept pressing A and Enter during AUTO. The trainer searches, clicks and presses buttons only after the HUD has shown no countdown or match for 2 seconds. It discards a result if a countdown or match showed up while the search ran. If it still misses the first seconds of a restarted match, it presses **R** straight away (`restart_missed_start` in the log), at most twice, instead of leaving the robot parked until the 30-second timeout.

Each attempt is logged as `play_again_click` or `play_again_not_found` in the match log. A miss records which keys were pressed, and the first and fourth misses also save a small screenshot (`frame_jpeg`), so a miss can be diagnosed.

```powershell
python tools/nn/frsim-train.py live --screen '0,0,2560,1384' --matches 20
```

About 4 minutes per match, so 20 matches take roughly 80 minutes. Useful options:

* `--confirm 4`: matches a challenger needs before promotion. Higher is safer and slower.
* `--margin 25`: the average FUEL gain a challenger needs.
* `--champion-every 3`: re-run the champion after this many challenger matches.
* `--keyboard-controls`: drive with keys if the virtual Xbox pad doesn't work.

**Screen challengers in the simulator.** Optional and fast: it runs the same seeds for the champion's settings and each challenger in parallel. A challenger that loses clearly in the simulator is skipped by `live`. A simulator win doesn't promote anything; only live matches can.

```powershell
python tools/nn/frsim-train.py sim --rounds 5 --workers 8
```

**Find the time leaks in any live log.**

```powershell
python tools/nn/frsim-train.py analyze runs/frsim-4414-stockpile-live.jsonl
```

**Check that a code change didn't alter the champion.** This replays a recorded match through the champion commit and the current code, and reports how many decisions differ. With default settings, the result should be 100%.

```powershell
python tools/nn/frsim-train.py parity runs/frsim-4414-stockpile-live.jsonl
```

To see where a challenger's settings act differently, pass them with `--params`:

```powershell
python tools/nn/frsim-train.py parity runs/frsim-4414-stockpile-live.jsonl --params '{\"recirc\": true}'
```

**Promote by hand.** Use this, for example, after an `--allow-dirty` run once you've committed. The id comes from `status`.

```powershell
python tools/nn/frsim-train.py promote <id>
```

The trainer's files are in `runs/trainer/`:

* `history.jsonl`: one line per match.
* `state.json`: the search state.
* `matches/`: full match logs.

To start the search over, delete `state.json`. Keep `history.jsonl` for the record.

## How challengers are chosen

1. **Curated ideas first.** The trainer tries the entries in [frsim-trainer-seeds.json](frsim-trainer-seeds.json) in order:
   1. Field play, the decision-led driver.
   2. Full return.
   3. Zone sweep.
   4. Eager field play: it leaves the route for smaller advantages.
   5. Tighter route rejoin with full return.
   6. Zone sweep with full return.
   7. Tighter route rejoin.
   8. Eager zone sweep: smaller piles, a smaller margin over the route.
   9. Pile seek in the dark shifts.
   10. End Game recirculation with a tighter rejoin, then the other recirculation ideas.

   Changing the controller code gives every challenger a fresh id. So `full-return`, rejected after its first live match with the hopper-flag bug, is tried again.
2. **Then mutations aimed at the weakest periods.** It changes one to three settings of the current champion, within the ranges in [frsim-params.mjs](frsim-params.mjs). It learns from the matches it has played: it compares the champion's points in each period with the 1,000-point plan. Settings that act on the periods losing the most points get picked up to three times as often. For example, if the End Game is short, the End Game settings come up most. `status` shows which periods the search is aiming at.

   The step size grows after a promotion and shrinks after rejections. Rejected settings are not retried. Settings whose switch is off are left out, since they would do nothing; a setting names its switch with `requires` in `PARAMS`.

Earlier simulator screening of the tracking and recirculation ideas, run on older code against the champion's settings on 4 paired seeds (604 FUEL average):

| Challenger | Settings | Change vs champion |
|---|---|---|
| tighter-rejoin | `rejoin_gap_m` 1.477 | **+38** |
| recirc-endgame-tighter-rejoin | `recirc`, `rejoin_gap_m` 1.477 | +36 |
| recirc-skip-dry-settle | `recirc`, `settle_min_fill` 0.25 | +11 |
| recirc-endgame | `recirc` | +0 |
| recirc-all-windows | `recirc`, `recirc_all_active` | +0 |
| recirc-endgame-eager | `recirc` with a shorter wait, stall and pile size | −14 |

A random mutation found the tighter rejoin. The simulator rarely leaves the route stalled in End Game, so recirculation rarely triggers there. The live game is where it should matter.

## Adding your own idea

1. **Add a setting** to `PARAMS` in [frsim-params.mjs](frsim-params.mjs) with a default that keeps today's behaviour, plus a range or a type.
   If it only matters while another setting is on, add `requires: '<switch>'`.
2. **Use it** through `this.params.<name>` in [frsim-expert-cycles.mjs](frsim-expert-cycles.mjs), [frsim-decisions.mjs](frsim-decisions.mjs) or `frsim-recirc.mjs`.
3. **Add a test** to [frsim-decisions.test.mjs](frsim-decisions.test.mjs) or [frsim-recirc.test.mjs](frsim-recirc.test.mjs), and confirm the default setting changes nothing:
   ```powershell
   node --import ./tools/node-env.mjs --test tools/nn/frsim-decisions.test.mjs
   ```
   ```powershell
   python tools/nn/frsim-train.py parity runs/frsim-4414-stockpile-live.jsonl
   ```
4. **Add a seed** to [frsim-trainer-seeds.json](frsim-trainer-seeds.json) with a `why`, so it's tried first.
5. **Commit**, optionally run `sim`, then run `live`.

Rule of thumb: never change what the champion does by editing code. Add a setting, then let live matches promote it.

## Tests

```powershell
node --import ./tools/node-env.mjs --test tools/nn/*.test.mjs
```

```powershell
cd tools/nn; python -m unittest test_frsim_vision test_frsim_gamepad test_frsim_train test_frsim_hud_score test_frsim_play_again
```

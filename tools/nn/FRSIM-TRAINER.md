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

The current champion is `field-play-eager` at `eaa18e0`: the expert route with field play on (`field_play`, `play_margin` 3, `play_trip_min_fuel` 7). It was promoted on 2026-12-08 at **558** over 5 live matches. With the champion's own settings, `parity` shows today's code makes the same decision on 932 of the 549 log's 942 frames. The 10 that differ are in the last two seconds of End Game, where field play now waits for two agreeing hopper readings.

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
| `field_play` | The decision-led driver for lit windows. Every 0.3 s it compares what the camera sees with what the route is about to do, and takes over only when it clearly does better. It sweeps a pile holding more FUEL than the route will pass in the next 4 s, travels to the best pile between the alliance line and 2 m past the centre line when the hopper is empty and the route has nothing ahead (if it can get back and shoot before the window closes), brings a full hopper home from a trip, and empties the hopper before the route sets off. AUTO, the transition and the dark shifts stay on the route. | `play_margin` 6, `play_horizon_s` 4, `play_min_fuel` 6, `play_trip_min_fuel` 10, `play_reach_m` 4, `play_sweep_speed` 1.0, `play_trip_fill` 0.2, `play_full_fill` 0.75, `play_handback_s` 2, `play_trip_far_x` 2.0, `play_trip_sweep_m` 1.8 |
| `zone_sweep` | During a lit window inside the alliance zone, it sweeps the biggest pile within reach if the route won't pass it in the next few seconds. It chains sweeps to clear one side of the zone and keeps shooting while it drives. It only leaves the route if it can be back before the route heads out. | `zone_min_fuel` 8, `zone_margin` 6, `zone_reach_m` 3.2, `zone_speed` 0.9, `zone_horizon_s` 4, `zone_hold` |
| `smooth_crossings` | Whatever made the command, if it pushes into a BUMP or TRENCH without moving for 0.7 s, the robot backs off for 0.5 s, squares up and drives at it again; every second try it turns round first. Within 1.1 m of a TRENCH it slides onto the lane centre and squares up, slowing only while its front bumper is still short of the opening. | none |
| `play_auto` (needs `field_play`) | In AUTO, a robot past the alliance line turns for home once the AUTO time left only just covers the trip back plus `play_auto_margin_s`, and comes home to where the route starts the transition. In the last 4 s of AUTO a robot at home stays and shoots rather than following the route back out. AUTO ends with a ~3 s pause in which no robot moves, so a robot still out then loses 4 to 7 s of the transition. | `play_auto_margin_s` 0.8 |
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

To see what a controller does step by step in the simulator, set `FRSIM_TRACE` to a file path. The benchmark then writes one JSON line per decision: time, phase, position, cargo, the decision and its target. Add `FRSIM_TRACE_BALLS=1` to include every FUEL's position each half second, for [frsim_replay_fuel.py](frsim_replay_fuel.py).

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

## What the 20-match batch showed (2026-12-08)

19 of 20 matches were valid. `field-play-eager` averaged 552 over 6 and `field-play` 546 over 8, and `field-play-eager` was promoted. Per period, from the HUD score changes in each log:

| Period | Batch average | Plan for 1,000 | Expert replay |
|---|---|---|---|
| AUTO | 54 | 120 | 155 |
| Transition | 34 | 50 | 53 |
| Shifts 1 and 3 | 1, 0 | 25, 25 | 60, 56 |
| Shifts 2 and 4 | 213, 151 | 250, 250 | 309, 306 |
| End Game | **71** | 280 | 303 |

The logs showed where the points went, and each cause now has a fix:

- **Empty in End Game.** The robot was empty for 11.6 of End Game's 30 lit seconds, while piles of 30 to 50 FUEL lay 5 to 7 m away. Field play only looked for piles within 4 m. Its trips now cover everything from the alliance line to `play_trip_far_x` (2 m past the centre line). Each trip drives to the near edge of a pile, passes through it at intake speed, and is only taken if the robot can get home and shoot before the window closes.
- **Flip-flopping on one bad hopper reading.** A single frame reading 0.8 sent an empty robot home. Field play now uses the median of the last half second of readings.
- **Stuck at a BUMP or TRENCH.** Plans pushed at a BUMP edge for up to 5 s, and TRENCH entries 0.1 to 0.2 m off centre ended in 87 turn-backs. With `smooth_crossings` on, any command that pushes into a crossing without moving backs off, squares up and tries again (turned round on every second try). TRENCH approaches also line up on the lane before the opening. This is off in the champion, and the `field-play-eager-smooth` seed tries it first.
- **Standing still with no pose.** One match lost its pose at midfield and stood for 55 s. After the two camera flips, the driver now turns in place until a tag comes back into view.
- **Missing period breakdowns.** Most matches never showed the results screen's breakdown. The trainer now falls back to the HUD score changes in the match log, and `revalidate` fills in older rows.

On the simulator's 8 paired seeds, the champion's settings score 599 on today's code and 619 with `smooth_crossings` (614 for the champion's own commit). The seeds vary by about ±50, so live matches decide.

## Calibrating the simulator against FRSim (2026-12-08)

The second 20-match batch averaged 509 over 18 valid matches, and `full-return` was promoted. Over all 64 live matches every candidate averages 503–554. The simulator overrated End Game: a live End Game trip is followed by a median of 13 points, against 53 in the simulator.

An FRSim replay stores every FUEL's position about every 1.3 s, so the expert replay is ground truth. [frsim_replay_fuel.py](frsim_replay_fuel.py) reads it. Given simulator traces written with `FRSIM_TRACE_BALLS=1`, it prints the same numbers for them.

| Measured | FRSim | Simulator |
|---|---|---|
| Where FUEL out of the HUB comes to rest, past its centre (median) | 2.4 m in the expert replay, 2.9–3.2 m in our live matches | 4.2 m before, 2.9 m now |
| Rolling deceleration on the carpet | about 0.24 m/s² | about 0.33 m/s² |
| Shots that score | 87–96% at every distance | similar |
| Hopper | holds 115 (carried up to 110) | 88 |

The HUB was the one big physics difference. The simulator's HUB rolled scored FUEL out past the centre line, where the End Game route sweeps. The benchmark now slows FUEL as it leaves the HUB: `--hub-exit-scale` in `frsim-transfer.mjs` defaults to 0.75, and 1 gives the game's own HUB. The game itself is unchanged. The target is our own live matches, not the expert's: the expert's dense pile in front of the HUB stopped FUEL sooner. On the 8 paired seeds the champion's settings now score 632 (651 before): AUTO 73, transition 63, shift 2 167, shift 4 142, End Game 171.

FRSim's 4414 holds 115 FUEL against 88 in the simulator's physical hopper, so the simulator undercounts big loads. That is left as it is.

## What replays of live matches showed (2026-12-08)

Six replays of trainer matches from the second batch (4 `zone-sweep`, 1 `full-return`, 1 `field-play-eager`) give the robot's true pose, heading, hopper count and firing state 30 times a second. Lined up with their logs:

- **Pose is fine.** The live position is a median 0.12 m from the truth, and never over 1 m.
- **Every shot scores.** In lit periods the FUEL leaving the robot matches the points almost exactly (shift 2: 901 out, 914 scored). The "dead volleys" in the logs were mostly the HUD lagging and an empty hopper. The shooter fires 70% of the time Space is held. Another 16% the hopper is empty, and 10% the replay shows other robot flags set with the hopper loaded.
- **The hopper reading runs low.** It reads about 60–70% of the true count, and reads 0 in a quarter of the frames even with FUEL aboard.
- **The robot moves half as much FUEL as the expert.** It follows the route closely in the dark shifts (0.7 m off in shift 1, 1.3 m in shift 3), and as much FUEL lies on the route's path as in the expert's match. Yet it moves about 136 FUEL into the zone per dark shift against the expert's 284–307. So shifts 2 and 4 start with stockpiles of 129 and 155 against the expert's 292 and 304, and fire about 150 each against about 300. The expert's big shift 4 also leaves the 172-FUEL pile in front of the HUB that feeds its End Game; ours leaves 9–39. Live End Game trips pick up a median of 28 FUEL, against the expert's 76 and 99.
- **The cause is the heading.** Past the alliance line the intake leads the motion only 37% of the moving time, against 71% in the simulator. Intake first the robot gains about 10 FUEL/s, sideways 3.6, and with the intake trailing about 1. The live heading was right when the camera read the green rear indicator in shifts 2 and 4 (median error 2°). It was wrong for most of the periods when the robot collects: in shifts 1 and 3 the dark-shift error was a median of 38°, 45% of frames over 45°, and in End Game 84°.

### Fixing the live heading (2026-12-08)

4414's rear indicator is green only while the Blue HUB is lit, and it glows violet in End Game. The replays showed four faults:

- **Green readings in shifts 1 and 3 were false.** While the HUD showed the HUB dark they were a median of 30° off (a third over 45°), and each one reset the heading.
- **End Game had no readings at all.** The violet reader was removed on Dec 4. In the one older log that used it, it read the rail in 30% of End Game frames, and back-to-back readings agreed with the turns between them to 7°.
- **The chassis-trim heading was too rough to steer by**, a median of 25–80° off.
- **The turn estimate between readings drifted.** It assumed 4.8 rad/s per unit of stick, at once. FRSim ignores the stick below about 0.12, then turns about 5.3 rad/s per unit past that, starting 0.17 s after the command with a 0.07 s lag. That model drifts 1.6° a second against the replays (median), against 9.6° before.

[frsim_world_pose.py](frsim_world_pose.py) and [frsim_live_vision.py](frsim_live_vision.py) now trust a green reading only outside shifts 1 and 3, or inside them while the HUD shows the HUB lit. They read the violet indicator in End Game and no longer take a heading from the trim. Between readings the fitted model carries the heading for up to 30 s, using when each turn command was sent and when its input lease ran out. A reading far from the carried heading needs a second reading to agree before it replaces it. The log's new `yaw_age_s` gives the seconds since the last trusted reading. The tag search's turn is now counted too.

Rerun over the six logged matches (without violet readings, which these logs don't have), the new tracker against what the logs recorded:

| | Before | After |
|---|---|---|
| Shifts 1 and 3: median error | 38° | 15° |
| Shifts 1 and 3: frames over 45° off | 45% | 10% |
| End Game: frames with a heading | 52% | 97% |
| End Game: median error | 84° | 19° |
| Lit periods: median error | 4° | 4° |

What's left is mostly knocks against the trench walls and FUEL, which no turn model predicts. The keyboard fallback still uses the gamepad model, which doesn't fit FRSim's keyboard turn rate. The next live batch will show how much more FUEL the robot collects with the intake leading.

## What the third batch showed (2026-12-08, evening)

Twenty more matches, and six more replays lined up with their logs. Scores ran 292–678: one match in five near 600, most near 450, and the misses had a cause each time.

- **Jitter and stuttering shots were the HUD going stale.** Late in the batch one HUD read (clock, period label and both scores in one tesseract job) took about a second. The match loop treats a read older than 1.45 s as no read, so the period went unknown and the drive guard stopped the robot and released the shooter for about 0.4 s of every second. The battery-brownout look was this.
- **Loaded robots hit the TRENCH arm.** Across 12 replays the robot got under an arm with up to 19 FUEL aboard; with 31 or more, none of about 60 tries got through. All 26 failed tries home came after 9–15 s of intake on the trip. The policy couldn't tell: with 105–119 aboard the hopper reading's median is 27/115, and the expert-cycles "visibly light" override reopened the TRENCH in 23% of frames with 40+ aboard.
- **AUTO turned home after under 2 s in the centre pile.** The hopper reading jumps from 0 to 0.55–0.85 within 0.3 s of the opening reaching the pile, with 20–36 FUEL aboard. The opening's own return (challengers) and `full_return` (the champion) both took that as full, so AUTO came home with about 40 FUEL where the expert's run collects about 100. AUTO scored 37–75 against the expert's 155.
- **Three AUTOs never moved.** In 3 of 45 logged matches the game ignored the full-stick gamepad command for the whole AUTO (the robot first moved 3 s, 25 s and 36 s in), and then drove normally. A weak push matters too: from rest FRSim needs a stick of about 0.3 to start the robot, and the "get clear" step pushed at 0.21.
- **The right-side bias is the route.** It was recorded from the right TRENCH, so mirrored for the left start it collects on the driver's left. At End Game 66–152 FUEL lay in the blue half on the driver's right and the robot left most of it. Field-play trips do look at both sides, but each trip was one 1.8 m pass through a pile and then home, however much of the pile was left.
- **The hopper holds more than the config says.** Replays show up to 119 FUEL aboard (the project config says 88). A TELEOP trip gains a median 6–7 FUEL per second of intake: 70 after 11 s, 75 (90th percentile 104) after 14 s.

What changed:

- [frsim-match.py](frsim-match.py) carries the match clock from its last change for up to 5 s while a HUB badge still reads on screen, across shift boundaries too (`clock_source: tracked`). The scores are read in their own job, alternating with clock reads, so a clock read never waits behind them. Stopping the match still needs a fresh read. These run in every match, champion included.
- [frsim_match_drive.py](frsim_match_drive.py) raises a gamepad push between 0.15 and 0.30 to 0.30 while the robot is below 0.25 m/s (`drive_breakaway` event). Also every match.
- [frsim-drive-planner.mjs](frsim-drive-planner.mjs) counts a trip's intake seconds past the alliance line. From 2 s on the TRENCH stays shut (`trip_loaded`) until shooting or passing has worked it off, or a volley stops scoring. The "visibly light" override can't reopen it. The planner also gives a bounded hopper reading (`bounded_fill`) that rises no faster than 0.6 a second; the AUTO opening, `full_return` and field play use it.
- [frsim-live-cycles.mjs](frsim-live-cycles.mjs): the AUTO opening turns home after 2.7 s of intake (about 2 s in the pile), when it has swept across, or at 15.4 s on the AUTO clock (was 15.85), not on the reading.
- `play_chain` (off by default): a field-play trip makes another pass while the hopper has room (load = the larger of the reading and 6.5 FUEL per intake second, out of 110) and there is time to get home, and weighs 2.7 m and 3.6 m passes through big piles as well as 1.8 m.

The JavaScript changes reach challengers only: the champion runs its pinned commit. The first seed, `full-return-batch3`, is the champion's settings on the new code. In the simulator the champion's settings still score 633 on the new code. The simulator can't test the AUTO change, because it replays the route's opening instead of the live one. `play_chain` made no difference there (586 against 590 over 8 paired seeds), so it isn't seeded yet.

Still open: why the game sometimes ignores the gamepad for a whole AUTO. The keyboard fallback only covers the adaptive start, and the expert-cycles controller sends no keyboard keys to fall back on.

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

**Check that a code change didn't alter the champion.** This replays a recorded match through the champion commit and the current code, and reports how many decisions differ. Without `--params` the current code runs with default settings, so pass the champion's settings to compare like with like. A change that should leave the champion alone gives 100%.

```powershell
python tools/nn/frsim-train.py parity runs/frsim-4414-stockpile-live.jsonl
```

```powershell
python tools/nn/frsim-train.py parity runs/frsim-4414-stockpile-live.jsonl --params '{\"field_play\": true, \"play_margin\": 3, \"play_trip_min_fuel\": 7}'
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
cd tools/nn; python -m unittest test_frsim_vision test_frsim_gamepad test_frsim_train test_frsim_hud_score test_frsim_play_again test_frsim_replay_fuel test_frsim_heading
```

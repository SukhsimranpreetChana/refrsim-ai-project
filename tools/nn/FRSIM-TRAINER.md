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

## What the fourth batch showed (2026-12-09)

Twenty more matches, and eight replays lined up with their logs: 458 to 657, 572 on average. The expert's run scores 1,251 on the same field. Per period, the eight replays against the expert:

| Period | Expert points | Ours | Expert firing | Ours firing | FUEL in the zone at the end (expert / ours) |
|---|---|---|---|---|---|
| AUTO | 155 | 38–90 | 53% | 13–47% | 39 / 31–60 |
| Shift 1 (dark) | 43 | 2–42 | 74% | 32–53% | **295 / 134–154** |
| Shift 2 | 331 | 116–231 | 100% | 68–95% | 29 / 28–98 |
| Shift 3 (dark) | 34 | 0–10 | 50% | **11–26%** | **314 / 74–158** |
| Shift 4 | 323 | 120–187 | 100% | 39–72% | 47 / 43–101 |
| End Game | 286 | 47–142 | 65% | 22–39% | 38 / 40–78 |

- **12 of the 20 final scores went uncounted.** After the match ended the HUD reader still alternated score reads with clock reads, so two equal score reads in 3 s often never came.
- **`full-return-batch3` won its race, but wasn't promoted.** The match that settled the race was a champion match, and the trainer only checked for a promotion after a challenger's match.
- **The shooter only fires once the trigger has been held about 1.2 s.** FRSim's 4414 fired in 16% of frames in a press's first second and in 81–88% from 1.5 s on. 38% of our presses were shorter than a second, so their FUEL never left: the "brownout" look. The expert holds the trigger nearly all match. (Corrected the same night: measured by the FUEL count, the first FUEL leaves a median 0.4 s after a press. See "Matching the simulator's 4414 to FRSim".)
- **The dark shifts are where the expert builds its lit windows.** It ends shift 1 with 295 FUEL in the blue zone and shift 3 with 314; we end with about 140. In shift 3 our robot picked up 86–134 FUEL but sent out 3–24, and carried a full hopper without shooting for 63–89% of the shift. The expert keeps passing home from the neutral zone (passes from outside the zone fly to the home corner), pushes piles down the TRENCH lanes with a light hopper, and shoots through the dark HUB (that FUEL rolls out into the blue zone).
- **End Game picks up half as much.** We collected 35–103 FUEL against the expert's 182.

What changed:

- [frsim-match.py](frsim-match.py): once the match has ended, every HUD read is a score read. Every match, champion included.
- [frsim-train.py](frsim-train.py): after every match, champion's or challenger's, it checks whether a challenger has won its race. A challenger measured on one clean commit is pinned to that commit, even if the code has moved on since, and the new champion keeps its scores (`promoted.candidate_id`). The first `live` run promotes `full-return-batch3`, pinned to 2f44473.
- `always_shoot` (off by default; [frsim-controls.mjs](frsim-controls.mjs) `ShotTrigger`, the last stage before the gamepad). It only adds trigger holds, never drops a plan's shot:
  - **hold** inside the zone whenever the blue HUB is lit, driving or not;
  - **pass** outside the zone in a dark shift once the robot carries about 45 FUEL (by intake time or the bounded reading), until it's down to about 12, stopping `pass_until_s` (5 s) before the HUB lights and while a plan brings a reserve home;
  - **prespin** (`prespin_s`, off by default) inside the zone in the last seconds before the HUB lights, and arriving home in a lit window.

  It lets go under a TRENCH arm, while leaving the zone, past x = 2.4 and in AUTO. With `always_shoot` on, [frsim-live-cycles.mjs](frsim-live-cycles.mjs) also repeats the dark-shift TRENCH-lane push 3 s after the last one ends (it was once a period), from piles of 12 FUEL (was 16).
- Seeds: `field-play-always-shoot` (field play with chained passes through big piles, plus the trigger), `always-shoot` and `always-shoot-prespin`.

In the simulator, over 16 paired seeds:

| Settings | Robot FUEL |
|---|---|
| Champion settings (`full_return`) | 638 |
| `always-shoot` | **650** |
| `always-shoot` with `prespin_s` 2.2 | 622 |
| `always-shoot` with pile seek (18 FUEL, margin 8) | 621 |
| `field-play-eager-smooth` | 594 |
| …with `always_shoot` | 610 |
| …with `always_shoot` and `play_chain` (`field-play-always-shoot`) | 609 |

The simulator's shooter spins up in about 0.6 s and keeps spinning 1.5 s after release, so it can't show the spin-up gain, which is the main point of `always_shoot` live. Three versions lost in the simulator and were dropped:
- passing from the first second of a dark shift (606): the robot came home with half the load;
- keeping the trigger held through gaps under 0.35 s (594–609): each held gap started the next;
- pre-spinning on the way home for a dark window (the trigger passed the load away just outside the line).

Pre-spin is a seed of its own, because FRSim's slower spin-up may make it pay.

Big piles: field play already leaves the route for the pile with the most FUEL per second of round trip in lit windows and End Game, and `play_chain` keeps passing through a big pile while the hopper has room. In the simulator field play scores below the route (594 against 638), but live `field-play-eager-smooth` scored 575, 567 and 657 in this batch, so the first seed puts it together with the trigger. Pile seek in the dark shifts didn't help in the simulator.

## What the fifth batch showed (2026-12-09, evening)

Twenty more matches, scoring about the same as the fourth batch. Three replays lined up with their logs: 499, 506 and 507. Per period, against the expert:

| Period | Expert points | Ours | Expert firing | Ours firing |
|---|---|---|---|---|
| AUTO | 155 | 55–66 | 53% | 27% |
| Transition | 70 | 57–91 | 57% | 57–86% |
| Shift 1 (dark) | 43 | 1–33 | 74% | 21–63% |
| Shift 2 | 331 | 142–178 | 100% | 84–100% |
| Shift 3 (dark) | 34 | 2–10 | 50% | 11–47% |
| Shift 4 | 323 | 111–117 | 100% | 78–89% |
| End Game | 286 | **66–93** | 65% | **22–35%** |

- **End Game lost its phase between HUD reads.** FRSim draws the End Game clock in gold, which the clock reader can't read. That left the start of End Game as the clock's last change. The HUD reader carried the clock only 5 s past its last change. After that, every late read left the phase unknown: 28% of End Game frames in all 20 matches, the champion's included. Each one stopped the robot and released the trigger, and the shooter needs ~1.2 s to spin up again. This was the jittery shooting, and End Game fired 22–35% of the time where the simulator fires most of it.
- **Input timeouts dropped the trigger and the intake.** When a frame's command came more than 0.42 s after its capture, the safety timer released every input: about 16 times a match. In one match 5 of those came in AUTO at the centre pile, so the robot also stopped in the middle of its pickup.
- **The simulator never ran the live AUTO opening.** Its start rule waited for a moment the simulator's robot never reached, so the simulator replayed the route's own opening and couldn't test the AUTO played live.
- **In lit shifts the route sweeps the expert's pile, not ours.** In shift 2 the expert creeps through its own pile at 0.1–0.7 m/s and scores ~13 FUEL a second, its hopper 70–86 full the whole shift. Ours scores ~10 a second while it is in our pile, in the −z corner. Then the route takes it to the +z corner, where the expert's pile was. Ours has 10–15 FUEL there, so the robot scores 1–3 a second for the last 10 s. The simulator does the same: ~220 FUEL in the zone as shift 2 starts, and 135–195 scored.
- **AUTO's trips are slower.** The expert is home 4 s into AUTO with ~93 FUEL. Ours takes 6 s and overshoots to x = −6 to −7, where the expert stops at −4.7 to −5.0. Our second trip follows the route out past the centre line and takes 8 s, so its load is shot in the transition. The expert's takes 4 s and is shot in AUTO.

What changed:

- [frsim-match.py](frsim-match.py): the clock carry now lasts 5 s from the later of the clock's last change and the last fresh phase read. End Game keeps its phase between reads as long as the HUD still answers. This applies to every match, the champion's included.
- [frsim_match_drive.py](frsim_match_drive.py): when the input lease expires, the sticks go neutral at once, but the score and intake triggers stay held another 0.6 s (`BUTTON_GRACE`). Every match.
- [frsim-live-cycles.mjs](frsim-live-cycles.mjs): the AUTO opening starts once the robot is out from under the TRENCH arm and the route is less than 1.95 s in, whichever way it's heading. Live this changes little, since the opening already started in 18 of 20 matches. The simulator now runs the opening instead of the route's own.

In the simulator, over 16 paired seeds with `full_return` and `always_shoot`:

| Settings | Robot FUEL |
|---|---|
| Old opening start (the route's opening) | 650 |
| Live opening | **687** (13 of 16 seeds better) |
| …and hold home, shooting, until the load is gone (AUTO, lit windows, End Game) | 606 |
| …the same, End Game only | 678 |
| …`zone_sweep` | 672 |
| …`zone_sweep` and `zone_hold` | 607 |
| …`field_play` | 657 |
| …`field_play` and `play_chain` | 657 |
| …`zone_sweep` from 5 FUEL, margin 2, 1.2 m/s | 611 |

Holding home until the load was shot was dropped. In AUTO it cost the second trip, and that trip came home with 88 FUEL, not a full hopper, so the 20–40 FUEL carried out cost nothing. The zone and field-play modes chase visible FUEL but still lose to the route overall, so they don't fix the lit-shift pile yet. The next lever is a lit-shift mode that stays in our own pile and creeps through it the way the expert does, keeping the hopper full while it shoots. See Phase 2 of [FRSIM-ROADMAP.md](FRSIM-ROADMAP.md).

## Training one model (2026-12-09, night)

A `live` batch is a tournament, not one model training. The champion plays about every fourth match on the code it was promoted with (2f44473 at the time), and the other matches go to challengers on the current code: curated seeds first, then random mutations, at least 3 matches each. The fifth batch spread its 20 matches over four models:

| Model | Matches | Counted | Scores |
|---|---|---|---|
| `full-return-batch3` (champion, old code) | 5 | 4 | 624, 551, 470, 487 |
| `always-shoot` | 6 | 5 | 538, 581, 588, 543, 624 (mean 575) |
| `field-play-always-shoot` | 5 | 3 | 570, 551, 482 |
| `always-shoot-prespin` | 4 | 3 | 532, 507, 506 |

So no model got more than 6 matches, and a quarter of them ran code from before the last fixes. 16 of the 40 matches of batches 4 and 5 also didn't count at all, because the results screen was missed.

What changed:

- [frsim-train.py](frsim-train.py) `focus` plays one model in every match: the current code with the settings in [frsim-focus.json](frsim-focus.json) (`full_return` with `edge_shots`, `steady_trench` and `home_by_light` since 2026-12-09, late: 851 in the FRSim-matched simulator, built for the live window edges, TRENCH flicker and late returns. Before that `full_return` alone: 834 against 792 with `always_shoot`; `always_shoot` and `full_return` led the fifth batch live). No champion, no mutations and no uncommitted-code check. Each code version gets its own line in the report, so a fix shows up as a new line to compare against the last. The report also shows that version's points per period against the expert, and a bar toward 1,000. `status` shows the same report.
- A match whose results screen was missed now counts with the HUD score's rises through the match (`hud_periods`), in `live` too. Over 47 counted matches those came to 35 below to 13 above the counted score, a median of 5 below. They get the same checks as the HUD total: a HUD score that started above 0 or barely moved isn't counted.

### What the replays showed about AUTO

The live logs looked as though a full robot sat at home for 4–7 s in AUTO and the transition before it scored. The replays' true hopper count shows the shots leave as soon as it's home. The HUD score trails them by 3–4 s.

In one fifth-batch replay (`always-shoot-prespin`, 507):

- The robot is home 6.7 s into AUTO with 104 FUEL and fires about 14 a second from there. It pauses 1 s at 69 and leaves with 47 aboard, 12.3 s into AUTO. It fires down to 34 on the way out.
- The second load, 90 FUEL, reaches home 0.7 s after AUTO ends. The robot is disabled for the 3 s gap, then fires from 1 s into the transition until the load is gone, 8 s in.
- By the end of the transition the HUD shows 109, with the last shots still in the air. The expert scores 225 in AUTO and the transition.

The time is lost to the second trip, not to the shooter. A second trip back before AUTO ends would leave the transition for a third load.

### Wall patrol: tried and dropped

The idea was a lit-shift mode that drives along the ALLIANCE WALL and round the TOWER, where FUEL passed home in the dark shifts ends up. In the simulator it lost:

| Settings | Robot FUEL |
|---|---|
| `full_return` and `always_shoot`, 16 seeds | 687 |
| …with the wall patrol, 16 seeds | 431 |
| Seed 72601, without and with the patrol after fixes | 672 and 539 |

In the simulator the route already sweeps the zone at about 2 m/s and picks up 30 FUEL a second where it is dense. The patrol picked up 86 FUEL in shift 4 where the route took 188. Below about 0.5 m/s while shooting, the live controller stops turning and lets go of the intake, so a slow patrol can't creep the way the expert does. The code was removed.

The simulator also can't show the lit-shift gain the patrol was after. Its 4414 fires about 9.5 FUEL a second and scores 79% on the move, about 7.5 a second, so a lit shift tops out near 190. FRSim's 4414 fires in bursts of 20–30 a second, and the expert scores 331 in shift 2. A better supply of FUEL in lit shifts has to be measured live, which is what `focus` is for.

## Where the match time goes (2026-12-09, replays)

Fifteen replays of our live matches (batches 2, 3 and 5) against the expert's 1,266 match, with the true hopper count 30 times a second. Each half second counts as collecting (count rising), firing (count falling) or neither.

| Whole match | Ours (mean) | Expert |
|---|---|---|
| FUEL collected | 615 | 1,246 |
| FUEL fired | 613 | 1,242 |
| Seconds collecting | 46 | 87 |
| Seconds firing | 62 | 113 |
| Seconds doing neither | **68** | **12** |
| …with 20 or more FUEL aboard | 31 | 4 |
| FUEL a second while collecting | 13.4 | 14.3 |
| FUEL a second while firing | 9.8 | 11.0 |
| Distance driven | 203 m | 219 m |

- **The robot collects and fires almost as fast as the expert. It loses on time.** For 68 s of the match it does neither, against the expert's 12. It drives as far, but more of that driving is through empty field or carrying a load it isn't shooting.
- **The expert collects while it fires.** It picks up 191 FUEL in shift 2 (ours 75), 154 in shift 4 (ours 67) and 239 in End Game (ours 73), and keeps 56–69 aboard on average in those periods (ours 25–42).
- **AUTO is a fixed sequence for the expert.** It's home 4.5 s in with 101 FUEL and fires them all by 12 s, shooting from x = −4.5 to −5.2. Its second trip is a 4.5 s dash to the centre for 85 more, shot before AUTO ends. The transition then gets a third trip. Ours is home 6.7 s in, leaves with 47 aboard, and its second trip takes 8.4 s.
- **The robot overshoots home.** It counts as home at x = −4.8, but stops at −5.3 to −6.5. Commands go out a median 0.13 s after their frame is captured, at 6 frames a second, and FRSim starts acting on one about 0.17 s later, so at 3.4 m/s the robot covers about 1 m before a stop takes hold.
- **The simulator's 4414 isn't FRSim's.** It holds 88 FUEL and scores about 7.5 a second; FRSim's holds 115 and scores 11–14 a second. So the simulator undervalues staying home to finish a load and the two-trip AUTO, and can't show a lit-shift supply gain. That's why changes that won in the simulator have rarely shown live.

## Matching the simulator's 4414 to FRSim (2026-12-09, night)

The simulator's 4414 was built from its physical mechanisms (`js/mech/phys4414.js`). Its Dye Rotor feeds a full load at 9 FUEL a second on average (12.8 through the middle, `tools/mechlab4414.mjs dump`), and its hopper holds 88. FRSim's 4414 fires a steady 14 a second, holds 115 and scores almost every shot. So the simulator undervalued anything that needs fast shooting: staying home to finish a load, a second trip in AUTO, and a bigger supply in lit shifts. That's a large part of why changes that won in the simulator didn't show live.

The benchmark now plays FRSim's 4414 by default (`frsim-transfer.mjs --shooter frsim`, [frsim-4414-model.mjs](frsim-4414-model.mjs)): the game's simple single-stream shooter at 14 a second and its simple hopper at 115. `--shooter physical` gives the old one. The trainer's `sim` screen uses the new default.

| Half-second windows inside a volley | FRSim replays (15 of ours) | Simulator now | Simulator before |
|---|---|---|---|
| Standing still | 14/s | 14/s | 12/s |
| Under 1.5 m/s | 12/s | 12/s | 10/s |
| Faster | 10/s | 10/s | 8/s |
| Most FUEL aboard | 115 | 115 | 103 |
| AUTO FUEL fired that scored | ~100% | 96 of 96 | 79 of 85 |

`full_return` and `always_shoot`, 16 paired seeds, against the 5 counted live matches of the fifth batch:

| Period | Live | Simulator now | Simulator before |
|---|---|---|---|
| AUTO | 54 | 98 | 80 |
| Transition | 58 | 93 | 85 |
| Shift 2 | 203 | 207 | 166 |
| Shift 4 | 165 | 205 | 152 |
| End Game | 81 | 178 | 189 |
| Robot FUEL | 575 | **792** | 687 |

Shift 2 now matches live. The rest of the gap is how the robot plays live: AUTO and the transition (about 80 points), End Game (about 100, mostly the lost phase fixed in b9846a5) and shift 4 (40).

### What FRSim's shooter needs before it fires

The fourth batch concluded that FRSim's 4414 fires only after the trigger has been held about 1.2 s, and `always_shoot` was built on that. Measured by the true FUEL count instead, with each log lined up to its replay by position, the first FUEL leaves a median 0.4 s after a press is sent. FRSim's own input lag is 0.17 s of that. It's the same whether the trigger was let go 0.3 s or 3 s before (0.38–0.49 s), and with 20 or more aboard the rate is up within a second. The simple flywheel is ready about as soon, so the spin-up was left alone.

### Settings in the matched simulator

16 paired seeds against `full_return` and `always_shoot` (792):

| Settings | Robot FUEL | Change | Seeds better |
|---|---|---|---|
| **`full_return` alone** | **834** | **+42** | 11 of 16 |
| `full_return`, `always_shoot`, `pass_until_s` 12 | 828 | +36 | 11 |
| `full_return`, `field_play` | 818 | +26 | 10 |
| `full_return`, `field_play`, `play_auto` | 812 | +19 | 10 |
| `full_return`, `always_shoot`, `field_play` | 809 | +16 | 8 |
| `full_return`, `zone_sweep` | 809 | +17 | 10 |
| `full_return`, `always_shoot`, `zone_sweep` | 792 | 0 | 7 |
| `full_return`, `always_shoot`, `prespin_s` 2.2 | 788 | −5 | 8 |
| `always_shoot` alone | 784 | −9 | 6 |
| `full_return`, `always_shoot`, `pile_seek` | 783 | −9 | 6 |
| `full_return`, `always_shoot`, `zone_sweep`, `zone_hold` | 708 | −85 | 1 |

`recirc` changed nothing: it never started a trip on these seeds.

`always_shoot` costs about 40 FUEL here, mostly in shifts 2 and 4 (207 and 205 against 222 and 228 without it). Stopping its dark-shift passing 12 s before the HUB lights recovers most of that, so the passing is the cost. `always-shoot` led the fifth batch live (575), but against a champion on older code, so live hasn't settled it. `full_return` alone is the next model to try live.

The matched simulator's AUTO is full (115) 3 s in and home at 6 s. It fires down to 35 by 12 s, leaves for a 7.5 s second trip that picks up 51, and in the transition shoots those by 29 s. Then it sits empty for 4 s. The expert uses that time for a third trip. AUTO and the transition are the first thing to redesign in it.

## The edges of lit windows, and AUTO's opening (2026-12-09, late)

### When FRSim credits FUEL

Lined up from the replays' own score per tick (the header's `metas`) against the robot's FUEL count, in the 9 focus-batch replays and the expert's:

- FUEL is credited for up to 4.3 s after the blue HUB goes dark. Our last shots, fired up to 1.7 s after the light went off, all counted; the expert kept shooting until 2.5 s after.
- Nothing scores before the HUB lights. But a shot takes 2–2.5 s from leaving the robot to being credited, so FUEL fired 0.5–0.8 s early counts in full. The expert started that early.
- The project simulator's HUB has the same 3 s grace (`HUB.scoreGrace`, js/constants.js), and its planner already starts its volley about one flight time before the light.

So the useful edges are: be home and loaded just before the HUB lights, and keep shooting for 2 s after it goes dark.

### New settings

| Setting | What it does |
|---|---|
| `edge_shots` (`edge_lead_s` 1.5, `edge_grace_s` 2.0) | Inside the zone, holds the score trigger from 1.5 s before the blue HUB lights until 2 s after it goes dark ([frsim-edges.mjs](frsim-edges.mjs)). It only adds holds, and releases while the robot drives out across the line. |
| `steady_trench` | Once the TRENCH is open, keeps it open until a trip's intake loads the robot or the hopper reading stays high for 0.45 s. Live, single 0.28–0.34 readings of a nearly empty hopper shut it, and the robot at the opening backed away for 1–2 s. That was the slow TRENCH in End Game. |
| `home_by_light` (`home_lead_s` 0.6) | In the last 9 s of a dark shift, sets off home over the nearer BUMP once the way back takes all but 0.6 s of the dark time left. The route comes home on the expert's schedule with no margin: at 104 s it's still 2.4 m past the middle. In the focus batch the robot was still on the BUMP when the HUB lit in 6 of 9 matches at 108 s, with 50–115 FUEL aboard. |
| `play_endgame` | Field play's trips (the best pile the camera sees) in End Game only, so an emptied robot goes again instead of parking. |

### In the simulator

16 paired seeds against `full_return` alone (834):

| Settings, all with `full_return` | Robot FUEL | Change | Seeds better |
|---|---|---|---|
| `edge_shots`, `steady_trench`, `home_by_light` (lead 0.6 s) | 851 | +17 | 11 of 16 |
| `edge_shots`, `steady_trench` | 842 | +7 | 8 |
| `edge_shots`, `steady_trench`, `home_by_light` (lead 0.3 s) | 831 | −3 | 7 |
| `edge_shots`, `steady_trench`, `home_by_light` (lead 1.2 s) | 824 | −10 | 7 |
| first `home_by_light` (2 s lead, waits at home), with or without `play_endgame` | 766 | −68 | 1 |
| the expert's own opening, alone | 682 | −152 | 0 |

The simulator sees the robot at once, has no capture lag and has no noisy hopper readings. So `edge_shots`, `steady_trench` and `home_by_light` can only show there that they cost nothing; their gains are live ones. The first `home_by_light` waited at home facing the HUB once it got there, with a 2 s lead. It left the pile 1.5–2 s early and lost 69. The lead tried at 0.3, 0.6 and 1.2 s came out at −3, +17 and −10, which is within the noise. `play_endgame` changed single seeds but not the average.

### The expert's own opening: tried and dropped

The route's AUTO second trip takes 7.5 s, so its load is shot in the transition and there's no time for a transition trip. The human's replay (expert-replays/rebuilt-2026-11-05-0908-4414.frcreplay, AUTO 155) starts in the same TRENCH as our robot. Its second trip goes out under the TRENCH and back over the BUMP in 4 s, and it makes a 3 s transition trip. Followed in place of the route's opening up to 35 s, AUTO rose from 98 to 113 but the transition fell from 93 to 11, for 682 against 834, worse on all 16 seeds. A trace showed why:

- Our first trip is the live opening's own, and it comes home over the other BUMP. The robot then crossed the zone loaded to catch up with the expert's path and shot slowly on the way.
- It still held 50–80 FUEL when the expert's path went under the TRENCH, so it skipped the second trip and drove onto a BUMP after the expert's return.
- The transition trip went where our first trip had already collected, and picked up 12 FUEL instead of the expert's 76.

A recorded path only works with the FUEL and the first trip it was recorded with. A shorter second trip and a transition trip have to be planned from the FUEL the robot sees.

### AUTO starts 1.2–1.5 s late

FRSim runs a 3 s countdown before AUTO, and the HUD reads `starting` during it. In our replays the robot first moves 1.43–1.6 s into AUTO. The expert's moves 0.1 s in, accelerating from rest, so its stick was already held when the countdown ended. The trainer drives only once the HUD reads AUTO and the robot has a pose.

Holding the first command through the countdown's last second would win that back: about 17 FUEL of AUTO shooting, and a second trip that's home before the post-AUTO pause. It isn't built. The live policy only runs in playing phases, and the AUTO start check (`startedOnRoute`) would need to accept a robot that's already 2–3 m out of the TRENCH. It also needs a live check that FRSim really ignores input during the countdown.

**Starting AUTO from the countdown (2026-12-10).** The countdown lasts exactly 3.0 s in all 9 replays. Through it the HUD's clock reads 20 and both HUB badges are lit (an old log with countdown frames), so nothing on screen marks the moment AUTO starts, and the trainer waited for the AUTO label: its first frame came a mean 0.93 s in. The HUD reader now notes when it first reads `starting` and starts AUTO 3 s later (`LiveHud.predict`, `clock_source` `predicted` until the label reads). The countdown began before that read, so this is never early and is late by at most one read interval (about 0.7–0.9 s), about 0.45 s on average. The countdown must still have been read within 1.45 s of that start. The start check already accepts a robot driven out of the TRENCH (`earlyReach`).

Live mode, focus model, 48 paired seeds:

| First frame | Live mode | Change | AUTO |
|---|---|---|---|
| 0.93 s (until now) | 646 | | 52 |
| 0.45 s (the countdown read) | **666** | **+20** (±12) | 72 |
| 0.10 s | 678 | +32 (±13) | 81 |

Live mode now starts at 0.45 s (`start_delay_s`; `{"start_delay_s":0.93}` plays the old reader). Acting a little before the predicted start would be worth about 12 more, but only if FRSim ignores input during the countdown. Our logs never held input then; the expert's replay, moving from rest 0.1 s into AUTO, suggests it does. That's for a later batch, once this one has measured when the first frame really comes.

**The dark-shift route, checked (2026-12-10).** In six traced live-mode matches the route crosses the pile behind our HUB three times between 91 and 97 s, and meets 21 FUEL a second along its dark-shift path (live: 19), taking in 33% (live: 41%). So the calibrated simulator's supply now matches live, and moving the sweep has little to find: the pile is smaller than the expert's because less FUEL goes through our HUB in shift 2, not because the route misses it.

**Acting before AUTO trips the stall check.** The drive planner counts a robot as stalled once it has been told to move and hasn't covered 0.27 m in 0.72 s, and a stall at a TRENCH backs off and tries again. At AUTO's start that already takes about 0.57 s (a 0.14 s old frame, FRSim's 0.17 s input lag, and accelerating). Commanding 0.2 s or more before AUTO, while FRSim ignores the stick, would trip it inside the TRENCH. That needs the stall check to start from AUTO's real start first.

### The route follower, re-tuned for live lag (2026-12-10)

The numeric settings were tuned on the matched simulator, which had no lag. In live mode (AUTO from the countdown, 666), one change at a time, 24 paired seeds:

| Change | Live mode | Change |
|---|---|---|
| `track_gain` 2.8 (3.35) | 699 | +40 (±15), better on 17 of 24 |
| `track_gain` 2.4 | 692 | +34 (±11), 17 of 24 |
| `track_gain` 2.8 with `route_lead_s` 0.15 | 691 | +33 (±15): the lead adds nothing |
| `route_lead_s` 0.15 (0) | 681 | +22 (±14) |
| `route_lead_s` −0.15 | 656 | −3 |
| `track_gain` 4.0 | 608 | −51 |

On all 48 seeds `track_gain` 2.8 scores **695 against 666** (+29, ±10), better on 33 of 48: AUTO 75 (72), transition 91 (85), shift 2 185 (181), shift 4 176 (157), End Game 154 (152). The gain pulls the robot back toward the route's pose; a frame is 0.14 s old when the controller sees it and FRSim acts 0.17 s after that, so at 3.35 a second the follower over-corrects and weaves. It's in the focus model.

Live mode follows the route about as live does: the median distance from the robot to the route's target while following it is 0.35 m in AUTO (live 0.38), 0.19 m in shift 2 (0.22), 0.57 m in shift 3 (0.66) and 0.28 m in End Game (0.30), with live's tails longer (pose gaps and BUMPs). So the follower's lag is modelled closely enough for the gain to carry over, but it's still a forecast until the batch confirms it.

### End Game's last seconds (2026-12-10)

Watching live, the robot seemed to stop 3–10 s before the match ended. The trainer doesn't stop: in every match of the last batch it sent input until the HUD's clock read 0 and only then saw the end. The robot was parked at home with an empty hopper, still holding the trigger, because End Game's refill makes exactly two trips and the route ends with a parked volley. Over the 50 live matches of 2026-12-09 it sat home and empty for the last 5.7 s (median; 0–9.4 s), more than 6.5 s in 14 of them.

`endgame_trips` (in the focus model) goes out again once the second load is out and the hopper reads low, if a trip still has 6.5 s to come home and shoot (`endgame_trip_s`). It waits until the trip's estimated load has had time to be fired (12 a second), because a loaded hopper can read 0 for seconds while the camera can't see into it; the first version left with 52–67 FUEL aboard. An extra trip that finds no sweep comes home. In live mode the second load lasts until about 3 s before the end, so it never fires there: the same 699 on 24 seeds, at 6.5 s or 5.5 s. It's for the live matches where the robot comes home lighter. A trip takes at least 4.8 s, so the shorter idle ends stay.

| Tried, 24 seeds (base 699, `track_gain` 2.8) | Live mode | Change |
|---|---|---|
| `endgame_trips` | 699 | 0 (never fires in the simulator) |
| `play_endgame` (field-play trips in End Game) | 680 | −18 (±6), End Game 134 against 152 |
| No false zeros from the hopper (`--hopper-occlusion` off) | 689 | −10 (±13): the remaining hopper noise costs nothing |

**End Game's idle seconds.** In the traced matches the robot sits empty at home for about the last 5 s, with about 70 FUEL in our zone. But 31 of them lie within half a metre of the alliance wall and only about 25 anywhere a sweep can reach, so zone sweeps in End Game's last 8 s found no target worth driving to. Not kept.

## A simulator that plays like live (2026-12-09, night)

Two 20-match batches averaged 607 and 604. The matched simulator scored the same code at 792 and 834, and it said dropping `always_shoot` would gain 42; live it changed nothing. A simulator that can't predict live results can't stand in for live batches, so every idea cost an hour in FRSim.

### What live play adds

Measured from the 9 replay-log pairs of the `always_shoot` batch. Each log's frame times were refit to its replay every 10 s by matching the live pose to the true one: FRSim's clock slips up to about 1 s against the capture clock within a match, so one offset per match put the first frame 0.9 s too early.

| | Live |
|---|---|
| First frame the trainer acts on | 0.93 s into AUTO (0.33–1.17). The robot first moves 1.39 s in; the expert's moves 0.1 s in |
| Frames | every 0.167 s, 0.14 s old when the controller sees them. FRSim's own input lag is 0.17 s more |
| HUD phase and clock | read 0.70 s late (median; shift 1 1.25 s). The light badge is on time |
| Position | within 0.12 m (median), 0.21 m (90%). Missing in 2.1% of frames (6.5% in AUTO), 11.7 gaps a match, up to 2.5 s; the trainer releases every input until it's back |
| Hopper reading missing | 1% of frames |
| Hopper, loaded | reads 0 in 22% of frames over 40% full |
| Hopper, nearly empty | reads over 0.3 in 40% of frames in the neutral zone (median 0.65, a quarter 0.9 or more), 6% in the alliance zone and 4% on the BUMPs and under the TRENCHES (median 0.37); mostly 1 frame at a time |
| Robot stuck | under 0.25 m/s in 9.2% of the frames whose stick asked for more than 0.6 |

FRSim's HUD score doesn't change during a dark shift. Points credited after the light goes off show up when the next lit shift starts, so the trainer's HUD-based periods move them there: one match's transition showed 36 on the HUD and 73 by credit time. The live periods below come from the replays' credit times, which is how the simulator counts too.

### Live mode

`frsim-transfer.mjs --live` ([frsim-live-flaws.mjs](frsim-live-flaws.mjs)) plays with those flaws:
- no frame before 0.93 s into AUTO (0.45 s since the HUD reader starts AUTO from the countdown, 2026-12-10);
- commands act 0.17 s after they're sent;
- the HUD's phase and clock come 0.7 s late, and the trainer waits while the HUD still shows AUTO;
- position gaps release every input;
- the hopper reading goes missing, and reads falsely high, by place and with the values measured.

`--live-flaws '{"hud_lag_s":0}'` changes one. Every number is measured; none was fitted to the scores. `focus --sim` plays the focus model this way on 16 seeds (about 10 minutes at 4 workers).

| | Live | Live mode | Matched simulator |
|---|---|---|---|
| `full_return` | 604 (20 matches) | 595 | 834 |
| `always_shoot` added | +3 | −42 | −42 |
| `edge_shots`, `steady_trench` and `home_by_light` added | +1 (9 matches) | +14 | +17 |
| Spread between matches (sd) | 54–58 | 65–80 | 33 |

Live mode gets the level and the spread right, and it forecast the late-2026-12-09 settings at 609 against 605 live. It's still wrong about `always_shoot`'s dark-shift passing, so a change there needs live matches.

By period, `full_return`, by credit time (live: the batch's 3 saved replays, average 574):

| | AUTO | Transition | Shift 1 | Shift 2 | Shift 3 | Shift 4 | End Game |
|---|---|---|---|---|---|---|---|
| Live | 87 | 54 | 11 | 188 | 8 | 99 | 126 |
| Live mode | 56 | 73 | 10 | 183 | 5 | 143 | 125 |

One live match scored nothing in shift 4, which pulls its average down. AUTO is the one period live mode still misses.

### What each flaw costs

Live mode with one flaw turned off, `full_return`, on the same 8 seeds (591 with every flaw on). At 8 seeds a difference under about 35 isn't settled.

| Turned off | Average | Change |
|---|---|---|
| HUD read 0.7 s late | 645 | +54 |
| False "loaded" hopper readings | 640 | +49 |
| FRSim's 0.17 s input lag | 638 | +47 |
| Late first frame in AUTO | 586 | −5 (AUTO +24) |
| Position gaps | 568 | −23 |
| All of them (the matched simulator, 16 seeds) | 834 | +239 |

Together they cost more than one at a time. The three worth about 50 each are the trainer's own: the late HUD, false "loaded" readings (HopperMemory marked the hopper loaded on a single reading of 0.6 or more, and in the neutral zone half the false readings are that high), and the input lag.

### Fixing them

Tested in live mode on 48 paired seeds, the focus model of late 2026-12-09 (607 there):

| Fix | Live mode | Change |
|---|---|---|
| `hopper_spikes`: hold back a reading far above the last 2.5 s until it has lasted 0.3 s | 625 | +18 (±8), better on 29 of 48 |
| Phase from the clock (the live HUD reader, always on; simulated as the HUD 0.2 s late) | 615 | +9 (±11) |
| Both | **650** | **+44** (±10), better on 38 of 48 |
| Leading FRSim's 0.17 s input lag in the route follower | 563 | −43 (±10), dropped |

- **False "loaded" readings.** A real load rises at most 0.1 a frame in the replays (0.35 a second); the false readings jump 0.3–0.9 in one frame. `hopper_spikes` ([HopperSpikes](frsim-drive-planner.mjs)) holds back a reading above the highest of the last 2.5 s plus that rise and 0.15, with the last believable reading standing in, until it has lasted 0.3 s. Most of the gain is in End Game (149 against 126). It's on in the focus model.
- **The late HUD.** The live HUD reader carried the clock between OCR reads, but changed the phase only when a read showed the new label: 0.7 s late. TELEOP's clock runs across every period, so the reader now takes the period from the carried clock as soon as it crosses a boundary, and starts the transition 3 s after AUTO's clock reaches 0 (FRSim's pause was exactly 3.00 s in all 9 replays). Either needs a lit HUB badge, so a vanished HUD isn't carried. The log's `clock_source` reads `predicted` until the label confirms.
- **The input lag, tried and dropped.** Adding FRSim's 0.17 s to the route follower's frame-age compensation lost 43: worse on 36 of 48 seeds. The follower's gain was tuned with the compensation it has.

### The settings re-tested

Every on/off setting was kept or dropped on the matched simulator, which ran 230 too high. Re-tested in live mode against the focus model with `hopper_spikes` (650), one change at a time, on 24 paired seeds:

| Change | Live mode | Change |
|---|---|---|
| `steady_trench` off | 666 | +19 (±13) |
| `pile_seek` on | 663 | +16 (±16) |
| `full_return` off, `recirc` on (never triggered) | 647–648 | 0 |
| `always_shoot`, `play_endgame`, `adaptive_handoff` on; `edge_shots`, `home_by_light` off | 642–644 | −2 to −4 |
| `zone_sweep` on | 637 | −10 |
| `smooth_crossings` on | 626 | −21 |
| `field_play` on (alone, with `play_auto`, with `play_chain`) | 597–619 | −28 to −50 |
| `zone_sweep` with `zone_hold` | 586 | −60 |

On 48 seeds the two leaders came to +1 (`steady_trench` off) and +5 (`pile_seek`), ±9–11, and +5 together: noise, so the focus model stays. These switches are near their best.

### Where the lit windows' time goes

The simulator's summary now has `phase_start[...].zone_fuel` (FUEL on the carpet in the blue zone) and `time_use` (seconds firing with a load, carrying one, empty, and away from home). Over 8 live-mode matches:

| | Points | Zone FUEL at start | Load at start | Firing | Empty |
|---|---|---|---|---|---|
| Shift 2 | 181 | 180 | 84 | 14.2 s | 9.0 s |
| Shift 4 | 157 | 150 | 102 | 13.8 s | 6.6 s |
| End Game | 134 | 70 | 0 | 10.3 s | 11.3 s, and 9.5 s away |

The robot scores 12–13 points a firing second, and runs dry with 150–180 FUEL in the zone: the zone isn't short of FUEL, so staging more in shift 3 wouldn't help. Almost all of it lies in the metre against the alliance wall (157 of 170 at shift 2's start in one match), a third touching the wall, where the HUB's outflow rolls. The route sweeps about 0.4 m off the wall and took in about 3 FUEL a second there.

### Wall sweeps: tried and dropped

The 4414 has a turret, so it can collect facing the wall and fire at once. On 24 seeds:
- Driving head-on into the wall where the most FUEL lay, backing out and going again: −55 (±17). A run took about 8 FUEL in 1.5 s, half the lane.
- Sweeping along the wall, turned 0.3 rad toward it: −65 (±18); starting only after the hopper had read low 1.5 s, −45 (±16). It took 6–17 FUEL a second on dense stretches, but lost in every lit period: in one match End Game fell from 190 to 24, the robot empty 25 of its 30 s.

Watching live, the robot driving through piles sends FUEL off in all directions and off the field, and cleaning up is slow. The simulator's camera also saw far more than live: every FUEL in view with a 74% chance a frame and nothing hidden, even behind the HUB. Both are measured in the next section: live mode now sees as live does, and the simulator already scattered FUEL as FRSim does.

### What live vision sees, and what the robot knocks away

Measured against the replays' keyframes, which hold every FUEL's position every 1.33 s (scratch scripts `vision_gap.py` and `scatter.py`; 9 replay-log pairs, 1013 keyframes matched to a log frame).

**Vision.** Of the FUEL on the carpet at a keyframe:

| | Share of FUEL | Live detected | The simulator's camera |
|---|---|---|---|
| In the image, clear line of sight | 55% | 46% | 74% |
| Out of the image | 27% | 2% | 0 |
| Behind a HUB | 15% | 1% | 74% (nothing blocked its view) |
| Behind a TRENCH or its arm | 2% | 4–21% | 74% |

In view, live detection falls with distance from the camera: 99% within 2 m, 91% at 2–4 m, 71% at 4–6, 53% at 6–8, 40% at 8–10, 32% at 10–12, 25% at 12–14 and under 15% past 14 m. Our corners and alliance wall are mostly out of the image (65% and 57% of their FUEL): in 64% of the keyframes with a pile (8+ FUEL in a 1 m cell) in our corner, live detected none of it, and in 47% of those with a pile along our wall. Of the detections, 8% had no FUEL within 0.4 m.

Live mode now detects FUEL that way (`detectChance` in [frsim-live-flaws.mjs](frsim-live-flaws.mjs), `live_vision`; `viewBlocker` in [frsim-fuel-map.mjs](frsim-fuel-map.mjs)). The simulator detected a median 248–256 FUEL a frame before, and 110–116 now; live detects 87–120 by match (113 over the 9), with the top tenth of frames at 174–177 against live's 168–197.

| Model, 48 seeds | Played live | Live mode before | With live vision |
|---|---|---|---|
| `full_return` (old HUD reader) | 604 | 595 | 587 |
| Late 12-09 focus (old HUD reader) | 608 | 609 | 603 |
| Focus now (`hopper_spikes`, fixed HUD) | not yet | 650 | 650 |

Seeing less costs the current models 0–8. Their route is laid out by time and sweeps where the FUEL lies whether or not the camera sees it. It matters for anything that hunts for FUEL by sight (`pile_seek`, `field_play`, `zone_sweep`): those now see only what live would.

**FUEL the robot drives near.** Of the FUEL its centre passed within 0.75 m of between two keyframes:

| | Taken in | Pushed (moved over 0.25 m) | Off the field | Left |
|---|---|---|---|---|
| Live, 9 matches | 44% | 45% | under 1 a match | 11% |
| Simulator, 5 matches | 36% | 53% | about 1 a match | 11% |

Pushed FUEL moved a median 0.9 m (90%: 2.0–2.3 m). The faster the robot drove, the more it pushed and the less it took: live, 26% pushed and 49% taken below 0.5 m/s, 37% and 48% at 0.5–1.5 m/s, 50% and 42% faster. FUEL leaving the field is rare; scattering is not. The simulator already scatters FUEL like FRSim, a little more at every speed, so the wall sweeps' losses were real. A stronger grab in its intake (`--frsim-intake '{"squeeze":1.5}'`, inches) raised the score 40–60 over 4 seeds without changing the split (37–38% taken), so the intake is left as it is.

### Hunting FUEL with live vision, and the blind spots: tried and dropped

With live vision, the settings that go after the FUEL they see lose as they did before (24 seeds, against the focus model's 650):

| Change | Result |
|---|---|
| `pile_seek` on | −5 (±13) |
| `zone_sweep` on | −34 |
| `field_play` on | −32 |
| `field_play` with `play_auto` | −21 |

**Where FUEL is left, live** (replay keyframes, scratch scripts `zone_left.py`, `big_piles.py`, `pile_spots.py`). Each lit shift takes our zone from about 160 FUEL to about 55. The wall strip is cleared (70 to 9); what is left is scattered: 12–15 in the corners, 14 along the sides and 16–20 in the open. End Game takes nothing from our zone (56 FUEL at its start, 58 at its end). The big piles left alone (1.5 m cells with 10 or more FUEL at both the start and the end of a period) are in the neutral zone: about 150 FUEL in each dark shift and 215 in End Game, against at most 14 in our corners. By the End Game about 100 FUEL lie against the +z side wall of the neutral zone (x −2 to +3) in every match, and End Game's refill only sweeps |z| < 1.7. The simulator piles its FUEL differently: up to 30 a 1 m cell in the middle (x 0–1, z −1–0) against live's 13, and its side-wall pile sits at x +1 to +3.

Tried and dropped (24 seeds, against 650):

| Change | Result |
|---|---|
| Remember piles out of view 15 s (the map's 4.8 s) | +1 (3 matches changed) |
| … 30 s | +1 |
| … 15 s with `pile_seek` | −2 (±12) |
| End Game sweeps at 1.9 m/s (the route's 2.65) | −3 (±5) |
| … at 2.2 m/s | −3 (±4) |
| End Game sweeps along a side wall toward home | −3 (±3; 2 matches changed) |

Memory barely matters because the focus model's route is set by time and seldom steers by what it sees. In a traced match the side-wall sweep took 2 FUEL along the wall and the match fell from 716 to 692: with the robot 3.52 m off the centre line its intake reaches z 3.90, and FUEL against the wall lies at 3.96, the same problem as the alliance-wall sweeps.

### Dark shifts: why less FUEL comes home, and FRSim's HUB spread (2026-12-09)

Following every FUEL that ends a dark shift on our zone's carpet back through the shift's keyframes (scratch scripts `dark_paths.py`, `dark_flow.py`, `dark_supply.py`):

| Dark shift | Our zone, start → end | Came through the robot | Through the air | Along the carpet | Mean load |
|---|---|---|---|---|---|
| Expert, shift 1 | 52 → 295 | 170 | 36 | 37 | 34 |
| Expert, shift 3 | 24 → 313 | 151 | 119 | 19 | 32 |
| Ours live, shift 1 | 43 → 160 | 103 | 9 | 5 | 40 |
| Ours live, shift 3 | 50 → 155 | 87 | 11 | 8 | 44 |

("Through the air" is mostly FUEL that passed through the robot between two keyframes.) The expert passes nearly everything home and then sweeps a stocked zone in the lit shift: its zone goes from about 300 to about 30 in shifts 2 and 4, about 10 FUEL a second. Ours carries 70–90 home and its zone goes from about 160 to 55.

**Intake is the limit, not hopper room.** With `always_shoot` passing from 15 FUEL aboard down to 4 instead of 45 down to 12, the robot took in no more (156 and 98 against 164 and 124 in shifts 1 and 3) and came home lighter (74 and 19 against 82 and 47); our zone ended the same. Along its dark-shift path the expert met about 28 FUEL a second and took in 45% (12.5 a second); ours met 19 and took 41% (7.9 a second), on the same route at about the same speed.

**Less FUEL lies on the route because FRSim's HUB spreads it.** The neutral zone holds as much FUEL at each dark shift's start as in the expert's match (343 against 302 at shift 1, 363 against 334 at shift 3), but the expert's shift-2 volley left about 150 in four 1 m cells right behind our HUB (x −2 to 0, z −1 to 0), where the route sweeps, and ours about 70. Where FUEL out of our HUB comes to rest (`hub_spread.py`):

| | Past the HUB centre (median) | To its side (median) |
|---|---|---|
| Expert's FRSim match | 2.4 m | 0.8 m |
| Our live FRSim matches | 2.9 m | 1.2 m |
| The simulator, exit speed 0.75 (until now) | 2.6 m | 0.5 m |
| The simulator, exit speed 0.85, turned up to 80° | 2.8 m | 1.1 m |

So the simulator built the expert's dense pile even with our robot: 184 FUEL in the 3 m square behind our HUB at the end of shift 2 against live's 119. `--hub-exit-spread` (degrees, default now 80; `hubExitSpread` in [js/fuel.js](../../js/fuel.js), 0 in the game) turns each FUEL's direction as it leaves the HUB, and `--hub-exit-scale` is now 0.85. Shift 2's outflow now adds 90 to that square against live's 80; the rest of the gap is shift 1, where the live robot clears more of it (52 left at 45 s against 92–106).

Live mode with the HUB spread, 48 seeds (old HUD reader for the models played under it):

| Model | Live | Live mode |
|---|---|---|
| `full_return` | 604 | 595 |
| `always_shoot` with `full_return` | 607 | 566 |
| Late 12-09 focus | 608 | 613 |
| Focus now | not yet | 646 (650 before) |

**Live mode still scores `always_shoot` about 35 low, in the lit shifts.** By period groups that don't depend on when the HUD shows a dark shift's credits (the trainer's logs, `live_periods.py`), `always_shoot` against `full_return` live was +9 from AUTO to shift 2, +13 in shifts 3–4 and −18 in End Game; live mode has it −12, −9 and −7. It holds the trigger in lit shifts to keep FRSim's shooter spun up, and the simulator's shooter keeps spinning 1.5 s after a release, so it can't show that gain. Separately, the simulator scores about 90% of the FUEL it fires in lit shifts, against nearly all of it live.

Tried on the calibrated simulator (24 seeds, against the focus model's 646):

| Change | Result |
|---|---|
| `always_shoot` (passing from about 45 aboard down to 12) | −38 (live mode scores it about 40 low) |
| `always_shoot`, passing from 15 down to 4 | −56 |
| `pile_seek` | +8 (±17) |
| `pile_seek` for piles of 18 (margin 8) | −1 |
| `pile_seek` with passing from 15 down to 4 | −30 |

Lighter passing loses 18 even against `always_shoot` itself: it sends FUEL home earlier without taking in more. `pile_seek` has come out between −5 and +16 in four tests. The pass band (`pass_start_fuel`, `pass_stop_fuel`) was tried as settings and removed.

## The seeing AI, and learning from its best matches (2026-12-10)

The route replays one recorded match by the clock, so it can't react to another robot, a different FUEL layout or a lost second. The seeing AI is the adaptive planner (`--adaptive-cycles`, [frsim-adaptive-cycles.mjs](frsim-adaptive-cycles.mjs)): no route. Every frame it values the sweeps it can see or remembers (FUEL it would score before the window ends, minus what the trip costs), crosses BUMPs and TRENCHES, passes home in dark shifts, and decides when to head home and when to shoot.

What it trades off is now a set of 33 weights, `BRAIN_WEIGHTS` (default, lowest, highest): how much a trip must gain, what a second of travel costs, how fast it sweeps, when it heads home before the light, which hopper reading starts a volley, and whether it filters false hopper readings. The defaults are the hand-set values it always had and play exactly as before. `--brain-weights '{"field_pace":3.2}'` (or a file such as `tools/nn/frsim-brain.json`) plays others.

[frsim-learn.py](frsim-learn.py) learns them from the best matches (the cross-entropy method):

1. A generation plays 24 weight sets, drawn around the current ones, each on the same 4 seeds in live mode. On/off switches start half on, half off, so both get tried.
2. It keeps the best fifth by score and drops the rest, low outliers included.
3. The weights, and how widely the next generation varies them, move toward what that fifth used.
4. Every 2 generations the current weights play the 24 check seeds (the ones the route scores 699 on). They're saved to `frsim-brain.json` only when they beat the best check so far, so what's saved can't regress.

One match swings by 55-70, so no single match moves the weights; a generation of 96 does. A generation takes about 3.5 minutes at 16 workers, and only 4 matches run at a time while a live batch (`frsim-train.py`) is running.

```powershell
py tools/nn/frsim-learn.py --generations 8
```

```powershell
py tools/nn/frsim-learn.py --report
```

`--target route` learns the route's settings the same way (the focus model's timing and follower settings, `ROUTE_TUNED`, and two switches) and saves its best check to `frsim-route-learned.json`, never to `frsim-focus.json`. Its best is picked on the same 24 seeds it checks on, so forecast it on the 40 held-out seeds before a live batch: `frsim-train.py focus --sim --held-out --params '<its params>'`, then the same without `--params` for the focus model.

```powershell
py tools/nn/frsim-learn.py --target route --generations 8
```

```powershell
py tools/nn/frsim-learn.py --target route --report
```

Where it started, live mode, 24 check seeds: 344 (route 699). It's weakest in End Game, where it spends 15 of 30 s sweeping our zone for FUEL against the walls with an empty hopper, and in the transition (6). On one seed, filtering false hopper readings alone took it from 293 to 418. After 2 generations of learning it scored **414** on the check seeds (AUTO 117 against 59): it had switched the false-reading filter on by itself, and was planning volleys at a higher shot rate and leaving home with fuller hoppers. `frsim-match.py --adaptive-cycles --brain-weights tools/nn/frsim-brain.json` plays learned weights live, and the match log records them.

### Three fixes from watching it play (2026-12-10)

Traced on the check seeds against the route, the AI stocked our zone as well as the route did (173 FUEL there at shift 2's start, route 176) but cleared it at under half the rate: 1.8-2.0 FUEL a second in our zone in lit shifts, against the route's 4.2-4.8. Three rules, each a learnable weight:

| Weight (default) | What it fixes | 24 check seeds, gen-2 weights |
|---|---|---|
| `auto_window_s` (10) | AUTO's scoring window stopped at AUTO's end, so a second trip never fitted; a solo robot wins AUTO and the transition is lit too. Transition 6 -> 23. | 414 -> 443 (+28 ±16) |
| `home_dry_s` (3), `home_dry_rate` (1.5) | It swept our zone for FUEL against the walls with an empty hopper, scoring a FUEL every 2 s. Now, home and lit, scoring under 1.5 a second for 3 s sends it out. End Game 69 -> 107. | -> 461 (+18) |
| `align_extra_s` (1.5), `align_intake` (1) | Lining up a wall sweep around the HUB timed out on arrival, so it took the wall the other way, intake up. Now line-ups get 1.5 s more and keep the intake down. | -> 506 (+45 ±15, better on 17/24) |

Together +92 (±15), better on 21 of 24 seeds. `fire_sweeping` (firing the load while sweeping instead of standing still, as the route does) lost 25, so it's off; the learner can still try it. The route's End Game pilot (`frsim-expert-cycles.mjs`) plays `LEGACY_BRAIN`, the old values, so the route plays exactly as before.

The learner's best weights on the old code (462, generation 10) score 511 on the new code, and the learning restarted from them. `--restart` keeps the old history as `runs/brain/learn-history-<time>.jsonl`.

### The 80-match batch of 2026-12-10, and track_gain back to 3.35

**Corrected 2026-12-13:** most of this batch's final scores were misread after the buzzer (see [Live scores read after the buzzer](#live-scores-read-after-the-buzzer-2026-12-13)). Its real average was about 602, level with the version before, and the 68 "after the buzzer" below was mostly that misread, not End Game trips.

The focus model with `track_gain` 2.8, `hopper_spikes` and `endgame_trips` (version `2eb1732c67`) averaged **659** over 80 live matches (640-679, 95%), +51 on the 608 before it. The simulator had forecast about 695. HUD score gained per period, against the three earlier batches (50 matches):

| | AUTO | transition | shift 2 | shift 4 | End Game | after the buzzer |
|---|---|---|---|---|---|---|
| Earlier batches | 58-64 | 24-29 | 244 | 161 | 111 | 11 |
| 2026-12-10 | **43** | 20 | 236 | 163 | 126 | **68** |

- **End Game trips work.** The extra trip leaves the robot firing at the buzzer, and the FUEL still in flight then counts: 68 after the buzzer against 11, plus 15 more in End Game itself.
- **AUTO lost 15.** The first AUTO volley scored 12 while the robot was home, against 22-29: it reached home 0.6 s later (7.0 s against 6.4) and fired while still creeping (0.13 m/s against 0.02). The robot was full 2.5-3.9 s into AUTO with the route already turned for home, so `full_return`, which only takes over while the route is still heading out, rarely did; the route's slower way home and a moving volley replaced it. The robot lagged the route: that's the softer follower. The simulator doesn't show it (AUTO 78 with 2.8, 73 with 3.35), likely because FRSim's robot answers the stick more slowly than the simulated one; live, 2.8 gained nothing in the shifts either (shift 2 236 against 244, shift 4 163 against 161). So `frsim-focus.json` drops `track_gain` (back to 3.35); the next batch confirms or rules it out.
- **The countdown start rarely fired**: 13 of 80 matches started AUTO from the countdown (AUTO 55 in those), 67 from the HUD's label. The trainer usually first reads the countdown about a second into it. The Play again click is no anchor: AUTO starts 3.2-5.0 s after it.
- Ruled out with the logs: the hopper filter (holds back 1% of true high readings in AUTO), the AUTO clock (within 0.1 s of elapsed time in both versions), and the inputs `full_return` reads (the same shares in both).

## Training like Nexto: PPO over the seeing AI's behaviours (2026-12-13)

Rocket League's best bots (Necto, Nexto, and the rlgym-ppo family) learn by reinforcement learning in RLGym: PPO, a fast simulator run in many copies, an observation builder, a lookup table of actions each held for a few ticks, and rewards from game events. [frsim-ppo.py](frsim-ppo.py) does the same for FRSim:

| RLGym | Here |
|---|---|
| RocketSim, many instances | `frsim-transfer.mjs` in live mode, 20 matches at a time |
| Observation builder | `optionObservation` in [frsim-option-policy.mjs](frsim-option-policy.mjs): 36 numbers from what the live robot has (pose, hopper reading, HUD, FUEL it has seen, the AI's best sweep and trip) |
| Lookup-table actions, repeated | every 0.5 s one of 7 behaviours: `ai` (the hand-written AI's own choice), `fire`, `home_sweep`, `field_trip`, `go_home`, `pass_home`, `wall_run`; ones that can't apply are masked |
| Rewards | points scored after each choice |
| PPO learner | PyTorch on the GPU (`.venv`), GAE over 50 s, clip 0.2 |

Because `ai` starts out the likely choice, training starts at the AI's 547 and learns when overriding it pays. Every 5 rounds the greedy policy plays the 24 check seeds; `frsim-option-policy.json` is rewritten only when it beats the best check, so it can't regress. Matches play it with `--option-policy tools/nn/frsim-option-policy.json`.

```powershell
C:\Users\sukhs\Documents\GitHub\refrsim-ai-project\.venv\Scripts\python.exe tools/nn/frsim-ppo.py --rounds 150
```

`--report` shows the rounds; a round is 60 exploring matches, about 2 minutes. State is in `runs/ppo/` and a run continues where it stopped.

`wall_run` is the route's way of clearing our zone: run the alliance wall's stretch holding the most seen FUEL, facing the wall, intake down, firing when lit. Forced whenever the wall held 6 or more FUEL it scored 510, below the AI's 547, so it's left to PPO to find when it pays. With 6 options the first 5 rounds learned to avoid harmful overrides (entropy 0.37 -> 0.24) but the greedy policy still matched the AI (547). With 7, 30 rounds took the exploring matches from 442 to 520, keeping the AI's choice 94% of the time, and the greedy check stayed 547: no option beat the AI anywhere consistently.

What limits the AI is what it does, not what it sees: told every FUEL's true position (an oracle in the simulator), it scored 543. Slower wall runs didn't help either (0.6 m/s 488, 1.0 m/s 515, 1.7 m/s 510). So the 8th option, `expert_sweep`, borrows the expert's own paths through our zone (behaviour cloning, as Seer started): join the live route's recorded path where it passes nearest inside our zone and follow it at the expert's pace, intake down, firing when lit. Its value depends on the period, because periods are coupled:

| Used in | Score | Shift 2 | Shift 3 | Shift 4 | End Game |
|---|---|---|---|---|---|
| Never (the AI) | 547 | 140 | 22 | 99 | 129 |
| Shifts 2 and 4 | 549 | 144 | 2 | 137 | 109 |
| Shift 4 only | 524 (-23 ±10) | 140 | 22 | 110 | 95 |
| Whenever home and lit | 421 | 137 | 2 | 114 | 16 |

It wins the period it's used in and costs the next one, which is what PPO weighs (it judges each choice by the next 50 s of points). PPO restarted with the 8 options, keeping the AI's choice about two thirds of the time at first.

Gating it on the AI's dry rule (follow the expert's path only while our zone still scores 1.5 FUEL a second) narrowed the cost but didn't make a rule worth keeping, paired against the AI on the 24 check seeds:

| Expert sweep while not dry, in | Score | Against the AI |
|---|---|---|
| Shifts 2 and 4 | 554 | +7 ±14, better on 15/24 (shift 4 99 -> 117; shift 3 22 -> 14, End Game 129 -> 121) |
| ... and End Game | 543 | -5 ±14 |
| ... and the transition | 515 | -32 ±15 (the AUTO-window second trip is far better there) |

So it stays an option for PPO rather than a hand rule.

### AUTO, the BUMP and the alliance wall (2026-12-13)

Traces of the seeing AI against the expert's replay, live mode, paired seeds:

**AUTO.** Our zone starts with a DEPOT of 24 FUEL against the alliance wall at about (-8, -2). The expert's AUTO is one midfield sweep in 3 s (ours takes 4), home by 5 s, then it collects the DEPOT while firing and parks at the TRENCH: about 8 + 107 + 24, 155 in the replay. Our AI never touches the DEPOT, and it fires only half its load: facing the wall, a loaded hopper reads 0 for seconds, the AI takes that for empty and leaves for a second trip with about 50 aboard (68 in one trace).

- A `wall_run` over the DEPOT in AUTO: AUTO 79 -> 101 on 8 seeds.
- `load_count` (a new weight, off by default): count the load down from the last two real hopper readings at the shooter's rate, and don't take a reading of 0 for empty while the count says otherwise. AUTO 79 -> 105, 99-134 in every match whose opening worked. Using the HUD score instead failed: it keeps rising for about 3 s after the last shot, so the robot stood there firing an empty hopper.
- Either way the transition pays it back (50 -> 21-28; all or nothing per match, 0 or 40-94), so the totals stayed level (548 against 553 on 8 seeds). Leaving at about 17.5 s instead of 14 s, the second trip often doesn't get back in time.

**The BUMP.** Departures and returns take 3-5 s (one 15 s) where a straight run over the BUMP needs about 1.5 s: about 44 s a match against roughly 22. The robot reaches the BUMP lane sideways at 2.5-3 m/s, overshoots it by 0.4-0.7 m (live mode's 0.3 s of lag), the lane rule (0.43 m) sends it back to the approach point, it overshoots backwards too, and sometimes the departure times out. On a return it also climbs the BUMP up to 0.75 rad off straight (the crossing sends no turn) and stalls. None of these fixes helped, 8 seeds each against 553:

| Crossing change | Score |
|---|---|
| Looser lane rule (0.7 m reset, 0.3 m aligned) | 536 |
| Keep the heading straight; aligned only within 0.45 rad | 523 |
| Predict 0.12 / 0.20 s further ahead in `move` | 516 / 520 |
| Past the approach point, hold and correct sideways | 533 (crossing time 44 -> 39 s a match) |

So it's still the biggest loss found, about 20 s a match, and still open.

**Dark-shift passing.** At the start of shifts 2 and 4 our zone holds 106-138 FUEL, but about 80-90 of them lie within 0.8 m of the alliance wall: passes roll there. The expert's lit shifts score about 305 each, firing nearly nonstop at 12 a second; ours score 100-150 because the AI collects at home at 1.3-1.8 a second. Passing more home wouldn't help until the wall strip can be collected.

**The route's wall run.** Along the wall the route took 77 FUEL in 2.7 s (about 28 a second): it drives along the wall facing its direction of travel, tilted about 0.15 rad toward it, centre 0.5 m from it, firing. `wall_run` faced the wall and slid sideways, pushing the FUEL along it. Turned to face along the wall (path 0.52 m out), forced in shifts 2 and 4 whenever the wall held 6+ FUEL:

| Along-wall run in shifts 2 and 4 | Score (24 seeds) | Against the AI | Shift 2 | Shift 3 | Shift 4 | End Game |
|---|---|---|---|---|---|---|
| Never (the AI) | 547 | | 140 | 22 | 99 | 129 |
| 1.7 m/s | 557 | +10 ±15, better on 13/24 | 151 | 4 | 125 | 120 |
| 1.0 m/s | 549 | +2 ±11 | 150 | 6 | 123 | 113 |

Collection at home rose from 1.3-1.8 to 2.3-3.0 FUEL a second; the lit shifts gain about 35 and shift 3 and End Game give most of it back. `wall_run` now runs this way (it was only ever a PPO option), and PPO restarted to learn where it pays. After 28 more rounds its greedy checks were still 547 (about 80 rounds over three runs without a gain), so it was stopped for the route-based training below.

### Combining the route and the seeing AI (2026-12-13)

The route scores about 660 in the simulator (695-726 forecast and live), the seeing AI about 550, but the AI's AUTO is the better one (97 against 71). Two ways to combine them, both on the route controller (`--expert-cycles`), live mode, the 24 check seeds:

**The AI plays AUTO** (`ai_auto`, a route setting): the seeing AI with the learned weights in frsim-brain.json plays AUTO from the first frame on the route's FUEL map, and the route takes over from wherever the robot is (`ai_auto_until_s`, AUTO seconds, 20 = at the transition).

| | Score | AUTO | Transition | Shift 2 | Shift 4 | End Game |
|---|---|---|---|---|---|---|
| The route (focus settings) | 659 | 71 | 84 | 179 | 154 | 149 |
| AI in AUTO | 623 | 97 | 30 | 186 | 151 | 132 |
| AI in AUTO with `ai_auto_load_count` | 657 | 105 | 22 | 194 | 162 | 149 |

AUTO gains 26-34, but the transition falls to 22-30. Two hand-over faults showed in traces and are fixed: while the AI drove, the route's own observer was skipped, so it took over with first-frame hopper and TRENCH estimates (it now keeps observing, on its own FUEL map); and its start check never ran, so it missed that the robot starts in the TRENCH opposite the expert's and followed the expert's AUTO ending (park at the TRENCH) instead of its alternate opening, whose AUTO ends with a second midfield sweep scored in the transition (`detectStart` now runs while the AI drives).

That second trip is the route's own double sweep: it leaves home about 13 s into AUTO with about 36 FUEL aboard, firing as it goes, and comes back at the transition with about 100 (AUTO 85 + transition 96 on seed 72601). The AI fires its whole first load (118) but then doesn't get a second. With both fixes, handing back to the route partway through AUTO:

| AI plays AUTO until | Score | Paired against the route | AUTO + transition |
|---|---|---|---|
| (the route alone) | 659 | | 71 + 84 = 155 |
| 12 s | 646 | -14 ±21 | 82 + 81 = 163 |
| 13 s | 625 | -34 ±22 | 94 + 60 = 154 |
| 15 s | 612 | -48 ±20 | 106 + 16 |
| 20 s (the transition) | 623 | -36 ±15 | 105 + 29 |

The AI's extra AUTO points come out of the route's second trip, so AUTO plus transition stays level at best and the later shifts lose a little. The route's double sweep is already about as good as the AI's AUTO; `ai_auto` stays off.

**The route as PPO's base** (`frsim-ppo.py --base route`, state in runs/ppo-route/, saved policy tools/nn/frsim-route-policy.json): every 0.5 s the policy keeps the route or lets the seeing AI drive until the next decision; the AI observes every frame (`ExpertCycles` with `policy`, `routeObservation`: phase, light, clock, pose, hopper, FUEL counts, distance to the route's target, scoring rate). Choice 0 follows the route, so the starting check is the route's 659 (a route-only policy plays exactly like the route: 674 = 674 on seed 72601; AI-only 492). In the first 19 rounds the exploring matches rose from 537 to 650 as it learned to hand over less (18% -> 2%); the greedy checks stayed at 659. Handing over for half a second at random mostly costs: the AI pays only when it holds control for a whole stretch, such as AUTO's first load. So a choice of the AI now holds for 4 s (`AI_HOLD_S`), and each step is discounted by its length (`discounts()`: gamma ** (seconds / 0.5)). Without that, a 4 s step was discounted like a 0.5 s one, which made the AI look better than it was: the first run with holds handed over more every round (18% -> 39%) while its matches scored less (458-477). The corrected run restarted from the route's 659 (runs/ppo-route-halfsecond/ and runs/ppo-route-biased/ keep the earlier runs).

The corrected run went the other way. Over 80 rounds the AI's share rose from 18% to 80-94% (by round 25), the exploring matches rose from 455 to about 525 as it settled, and every greedy check after the first fell to 490-535, below the route's 659. The route is a plan indexed by time: each 4 s stretch of the AI leaves the robot off the route's pose, and catching back up costs more than the stretch gained. So while it explores, the route looks worse than it is, and the policy drifts to the AI, which plays from anywhere. The saved policy is still the route-only start (659); the run crashed on exit after its last check (exit 139), with nothing lost.

Learned hand-overs between the route and the AI don't beat the route either way: short ones settle on the route, held ones on the AI. A combination needs a route that can rejoin from wherever the robot is, re-timed to its position, instead of chasing its clock.

**Re-timing the route** (`route_retime`, with `retime_window_s` 6 and `retime_desync` 0.15): when the route takes back over after something else drove (the seeing AI, a refill pilot), or once the robot is `rejoin_gap_m` off it, it moves its clock to the route point the robot can reach soonest within 6 s of the route's clock; each second off the match clock counts as 0.15 s of travel. The shift lasts until the period ends. End Game keeps the match clock, because its refill scans are timed. On the route alone it's level: 671.5 against 666 over 48 seeds (+5.5 ±23, better on 25). AUTO gains 18 and the transition gives it back, as with `ai_auto`. It barely changes what random 4 s hand-overs cost either:

| Random hand-overs to the AI | Without re-timing | With |
|---|---|---|
| 18% of decisions | 467 | 488 |
| 5% of decisions | 562 | 550 |

So the clock wasn't the main cost. A 4 s stretch is too short for the AI: its trips take 10 s and more, so most of the stretch goes into a plan that's then dropped, and the route loses those seconds too.

**A bug in every earlier route-base run.** The route decides in AUTO's first 2.2 s whether the robot started on its path. When the policy picked the AI at the first decision, the route only looked after the AI's stretch, found the robot off its start, and handed the whole match to the drive planner (`expert_start_mismatch` on 77 frames a match, averaged over 24 matches with 18% hand-overs). So about one exploring match in five had no route at all, which taught the policy that the AI was better almost everywhere. The route now checks its start while the AI drives too. PPO restarted from the route with re-timing (runs/ppo-route-route-retime/, saved policy frsim-route-policy-route-retime.json), handing over 8% of the time at first instead of 18% (`frsim-ppo.py --base route --route-params '{"route_retime": true}'`).

PPO with re-timing drifted the same way: its greedy checks fell from 677 to 556-595 by round 25 as the AI's share settled at 11-12%, and it was stopped at round 71 with the saved policy unchanged.

## Live scores read after the buzzer (2026-12-13)

On 2026-12-10 the results screen went unread in every match, so the final score was the HUD's last confirmed read. The trainer keeps reading the HUD for 10 s after the buzzer. Once the HUD went, its OCR read a steady 713-720 whatever the match had scored, and the check on how fast a score may rise measured from the last score read in the match, so it allowed about +320 after 10 s. Whenever the misread was higher than the real score it replaced it: 54 of the day's 120 matches, 579 -> 713 at worst. Real FUEL still in the air at the buzzer added 0-18.

| Focus version | Matches | Recorded mean | Corrected mean |
|---|---|---|---|
| `852a4d50a3` (2026-12-09) | 10 | 608 | 603 |
| `2eb1732c67`, `track_gain` 2.8 (2026-12-10) | 80 | 659 | 602 |
| `eb1cc6dda1`, current (2026-12-10) | 40 | 726 | **704** (689-718, 95%) |

So `track_gain` 2.8 and the other changes of `2eb1732c67` came out level, not +51, and the current version is about +100 on it, by its HUD periods as well.

- `frsim-match.py`: after the buzzer the score may rise by at most 30, and only in the first 4 s (`POST_END_CREDIT_MAX`, `POST_END_CREDIT_S`). The HUD reads after the buzzer are logged (`post_end_scores`), to show what the misread was.
- `frsim-train.py`: a final score more than 30 above the last HUD score read in the match, with no results screen, counts as that last score (`post_end_correction`, source `hud_last`), for new matches and in `revalidate`, which keeps the old value as `reported_score`. Two 713 matches at +26 and +30 stay as they are.

## AUTO is mostly bookkeeping (2026-12-13)

Live AUTO averages 74 against the expert's 155, but most of the gap is where the points land: our second AUTO trip's load is scored in the transition. Counted from AUTO to the end of shift 1, by credit time in the simulator (live mode, 24 check seeds), the route scores 173 and the expert's replay 268 (155 + 53 + 60). Live, the HUD 2 s into shift 2 shows about 158.

- **The expert's AUTO** sweeps from its own TRENCH across the centre and ends beside our DEPOT (24 FUEL against the alliance wall, x -8, z -1.9). It fires 139 in AUTO, parks at the TRENCH, and makes a 4.5 s transition trip for about 113. Our robot starts in the opposite TRENCH, so its mirrored sweep ends 3.3 m from the DEPOT.
- **FRSim freezes the robots for 2.5 s after AUTO** (`auto_scoring`); the trainer releases the stick. A trip still out then waits where it is.
- **Live, the robot leaves for its second trip 1.15 s after the route** (13.65 s; the route 12.5 s) with about 26 FUEL still aboard, and is home after the pause (24.4 s).

Tried in live mode, against the route on the same seeds:

| | Opening (AUTO to shift 1) | Match |
|---|---|---|
| Route | 173 | 659 |
| Join the expert's route at 6.5 s (DEPOT, park, transition trip), 3 seeds | 30-40 lower | about 40 lower |
| Second trip 2 s later (`alt_trip_delay_s` 2), 48 seeds | **+16.7** (±2.5), better on 41 | +7.5 (±9), better on 21 |
| 1.5 s / 2.5 s later, 24 seeds | +8 / +10 | +7 / +8 |

- **The delayed trip** fires the whole first load before leaving (AUTO 71 -> 96). The trip then waits out the pause in the field and comes home with more (87 against 75 in a trace). But the transition volley runs into the 3 s grace, the robot starts shift 1 about 2 s later and reaches shift 2 with about 23 fewer FUEL aboard (6 traces), so shift 2 gives back about 12. Live already leaves later than the simulator, so it sits nearer a 1-1.5 s delay. Off by default.
- **The DEPOT join** reached the DEPOT too late: the full volley holds the robot home until 11 s. It collected 4 of the 24, sat empty at the TRENCH from 17 to 24 s, and its transition trip found 64 FUEL where our first sweep had been. Removed.
- **The full volley holds still for at most 4.5 s.** After that the robot fires while following the route, at 11-12 FUEL a second against 14 standing.

## The HUB's grace after it goes dark, and End Game (2026-12-13)

**The robot already fires through the grace.** `edge_shots` (in the focus model) holds the trigger for 2 s after the blue HUB goes dark, and the drive planner's `grace` timing allows shots that will land in time. What it lacks is FUEL to fire then. Live, 40 matches of the current focus model:

| | Hopper as the light goes off | Trigger held after | Credited after the close |
|---|---|---|---|
| End of the transition (33 s) | 0.03, at home | yes | about 15 |
| End of shift 2 (83 s) | 0.05, at home | about half the time | about 2 |
| The expert's replay | | | about 50 |

At the end of shift 2 the HUD score still rises until about 1 s before the close (median), and the hopper last reads 0.3 or more 2.4 s before it: the robot runs out right at the end, while it runs the alliance wall. The one change that puts FUEL into a grace is the delayed second AUTO trip (`alt_trip_delay_s` 2, above): credits after the transition's close 17 -> 30 in the simulator.

**Closing trips (tried, removed).** A refill trip when the robot is home and empty with 5.5 s or more before the last shot that still counts (the close + 2 s), using End Game's trip planner, then standing to fire through the close. Two fixes were needed: the way out has to lead on from wherever the robot is (on a fixed timetable a slow BUMP crossing turned it back), and empty has to mean the HUD score has also stopped (a loaded hopper read 0 for a second at 27.5 s with 53 aboard and sent the robot out). In the simulator the robot runs dry about 8 s before shift 2's close, but the HUD score trails the last shot by about 2 s, so the trip rarely had time: -2.8 (±9) on 24 seeds. Live the robot is empty more than 5.8 s before the close in only a quarter of matches.

**End Game, live:** two trips of about 6 s with a 5 s volley after each, then about 5 s empty at home until the buzzer. A third trip came in 5 of 40 matches: `endgame_trips` waits until the load could have been fired at about 12 a second, which ends past its 6.5 s cut-off. `endgame_trip_s` 4.5 changed nothing in the simulator, nor did the End Game planner's travel cost (0.89 -> 1.6 or 2.6).

**End Game is short of FUEL.** At its start the field holds 485-500 FUEL: about 2.7 a square metre over the neutral zone, 5-33 in the densest square metres, mostly at |z| 2-3.5. The first trip finds 77-80; the second 14-26 in 7.5 s. Sweeps along those outer bands (tried, removed) cost 8 (End Game 141 against 149, ±4.5): the first trip had already taken most of them. The expert collected 239 in End Game from a dense pile behind our HUB that its own shift-4 scoring had built. End Game needs FUEL scored earlier to land in one place it can sweep.

## Clearing our zone in lit shifts (2026-12-14)

**Where the time goes.** In six traced live-mode matches the robot spends about 10 s of shift 2 and 11 s of shift 4 at home with fewer than 5 FUEL aboard, following the expert's path at 2-4 FUEL a second. In shift 2 that is one stretch from about 74 s to the close; in shift 4 it comes in pieces (114-121, 124-129, 130-133 s). The expert's path runs where the expert's FUEL lay; ours lies elsewhere and thinner (148-205 FUEL in our zone as a lit shift starts, against the expert's 295-314).

**What is left.** End Game starts with 35-106 FUEL in our zone (shift 3 with 40-94). Some cannot be reached: the TOWER stands against the alliance wall at z -0.9 to 0.3 and the DEPOT at z = -1.93, and up to about 35 FUEL lie inside or around them. The rest lies in the corners and along the side walls (z beyond 3), where the path passes 0.6-1 m away.

**Leaving the path at home loses** (24 seeds against 659):

| | Score | Shift 2 | Shift 4 | End Game |
|---|---|---|---|---|
| `zone_sweep` (0.9 m/s) | -13 (±14) | +5 | -16 | -3 |
| `zone_sweep` at 1.8 m/s | -54 (±17) | -9 | -22 | -22 |
| `zone_sweep` at 2.6 m/s | -42 (±17) | -11 | -18 | -11 |
| `zone_sweep` at 1.8 m/s, 14 FUEL and a margin of 10 | -35 (±16) | -5 | -16 | -13 |
| `zone_sweep` with `zone_hold` | -50 (±16) | +2 | -6 | -46 |

`recirc` never triggered (exactly the base). A sweep that leaves the path costs the route's timing afterwards, and End Game starts late.

**The dark shifts are not limited by the hopper.** In the neutral zone the hopper holds 80 or more for only 2-3 s of each dark shift, and pick-up falls only from 10.6 to 7.0 a second as it fills (shift 1), so passing more would deliver little more. Pick-up in shift 3 (5-7 a second) is about half shift 1's: the FUEL our shift-2 scoring sends out of the HUB lies thinner than the expert's.

**The simulator and live disagree on lit shifts.** Live, the current model scores 243 in shift 2 and 192 in shift 4; the simulator 179 and 154. It was also wrong about `always_shoot` (-40 in the simulator, level live) and `track_gain` 2.8 (+29, then lost live). Every idea left is a lit-shift one, so the simulator's lit shifts need calibrating against live before more of them are judged there.

## Calibrating the simulator's lit shifts (2026-12-14)

**The live periods were misfiled, not the simulator's.** 36 FRSim replays of trainer matches (`frsim-replays/`, 12-08 and 12-09) give FRSim's own score events. Against their logs, the HUD's score never moves while our HUB is dark: it stood at 132 from 33 s to 60 s in one match while FRSim's score reached 154 by 39 s. The first reading in the next lit shift then carried the end of the transition and the grace after it.

| Mean over 36 matches | Replay | Logged HUD (old split) | New split |
|---|---|---|---|
| Transition | 60 (+22 in shift 1's grace) | 28 | 89 (grace included) |
| Shift 2 | 172 (+9 in shift 3's grace) | 222 | 181 (grace included) |
| Shift 4 | 129 | 142 | 122 |
| End Game | 99 | 96 | 96 |

`period_points` in `frsim-train.py` now gives that first reading after a dark shift to the lit period before it, and the reports and mutation aiming compare each dark shift's grace with the lit period before (`fold_grace`), for the expert and the plan too. Totals were always right.

**The simulator's misses.** FRSim scores what it fires: in the replays shift 2 fired 187 and scored 193 (its scoring trails a shot by about 2.5 s), shift 4 and End Game 259 and 258. The simulator scored 90-92% of what it fired in lit shifts. With every shot logged (`FRSIM_SHOTS=path` on `frsim-transfer.mjs`), standing shots went in 98.5% of the time and shots at 2-2.5 m/s 86.5%: the robot aimed from this game's noisy pose estimate (js/localize.js). FRSim's robot aims from the truth. The benchmark now does too (`--aim truth`, the default; `--aim estimate` for the old way): 97-98% of shots in shifts 2 and 4 go in.

| Focus model, 24 seeds | Total | AUTO | Transition | Shift 1 | Shift 2 | Shift 3 | Shift 4 | End Game |
|---|---|---|---|---|---|---|---|---|
| Live, 40 matches (periods corrected from the replays) | 704 | ~79 | ~74 | ~22 | ~192 | ~9 | ~180 | ~149 |
| Simulator, pose-estimate aim (before) | 659 | 71 | 84 | 17 | 179 | 4 | 154 | 149 |
| Simulator, true aim (now) | 702 | 72 | 87 | 13 | 204 | 5 | 168 | 152 |

Two past disagreements, rechecked with true aim: `track_gain` 2.8 now comes out level (+4 ±12; it was +29, and lost live). `always_shoot` still loses 47 (±15) against `full_return` alone, where live it was level: its help says the loss is in the dark-shift passing, so the simulator's passes are the next thing to check against the replays.

## Overnight work (2026-12-14)

All numbers are the calibrated simulator's live mode (`--aim truth`), paired on the same seeds.

### Where the expert's points come from

Per period, from the hopper count in the replays (the expert's 11-05 replay against our 12 replays of 12-09):

| Period | Picked up (expert / ours) | Fired in our zone | Passed from outside it |
|---|---|---|---|
| AUTO | 188 / 161 | 147 / 74 | 3 / 4 |
| Transition | 79 / 2 | 89 / 86 | 2 / 0 |
| Shift 1 | 219 / 178 | 21 / 4 | 148 / 92 |
| Shift 2 | 191 / 102 | 236 / 183 | 0 / 0 |
| Shift 3 | 176 / 151 | 39 / 2 | 92 / 78 |
| Shift 4 | 154 / 82 | 231 / 148 | 0 / 0 |
| End Game | 239 / 103 | 186 / 109 | 45 / 2 |

These count the hopper's net change, so they undercount a robot that picks up while it fires; the expert does that most. Where it shows: at the start of shift 2 the expert's zone held 311 FUEL and the neutral zone 37; ours held about 180 and 144-158. A lit shift scores about what the zone holds plus the load carried home, so shift 1's passing sets shift 2.

### AUTO and the transition

FRSim freezes every robot from 20 to 23 s. The expert fires three loads by 34 s (first volley from 5.0 s while still driving, a 4 s second trip at 12.5-16.5, 3 s of firing before 20, the rest at 23-26, a third trip at 26.5-29.5). Ours fires two: about 14 s of firing against the expert's 19, because our second trip runs 12.5 s to the freeze and comes home at 23.5.

Tried, against the focus model's 702 (opening is AUTO, transition and shift 1):

| AUTO opening | Opening | Match |
|---|---|---|
| The expert's own first 35 s as the route | -24 | -5 ±14 (AUTO 102, transition 18) |
| Second and third trips behind our HUB | -26 | -47 ±19 |
| Second behind our HUB, third to the far column | -23 | -31 ±13 |
| The seeing AI's AUTO, then a transition trip behind our HUB | -19 to -21 | -30 to -72 |

The code's own first sweep and full return override the first seconds of any opening, so the expert's opening rejoined its route 5 m away. Behind our HUB lie only about 40 FUEL at 23 s; FUEL out of the HUB lands at x -2 to -1, beyond a sweep at x -2.5. Every version gained AUTO and lost more in the transition.

### Options on the calibrated simulator

| Setting | Match | Notes |
|---|---|---|
| `alt_trip_delay_s` 2 | +10 ±14 | opening +22 ±3, shift 2 -18 |
| `route_retime` | +9 ±16 | shift 4 +16, shift 2 -20 |
| `pile_seek` (28/17, 18/8, 12/4) | +3 to +10 | noise |
| `play_endgame` | -2 ±5 | |
| `field_play` | -12 ±12 | |
| `always_shoot` | -22 ±13 | live was level |
| `zone_sweep`, faster | -28, -56 | |
| `ai_auto` | -42 ±13 | AUTO 112, transition 24 |
| `recirc` | 0 | never triggers |

### Passes from the TOWER half

FRSim aims a pass at the nearer corner of our zone. In 9 live replays, 69% of passes came from the half with our TOWER and DEPOT (z < 0), and a quarter of those ended pressed against the alliance wall beside them, out of reach (17% of all passes; 3% of passes from the other half). Holding passes on that half until the hopper is nearly full lost 12 ±10.5: the robot fills up and picks up less. Removed.

### The route learner

`frsim-learn.py --target route` learns the focus model's timing and follower settings from each generation's best fifth, like the seeing AI's learner. Its first run reached 738 on its 24 check seeds in 10 generations, but moved `track_gain` to 2.82, which cost 100 live on 2026-12-10, so `track_gain` is no longer tuned and the run restarted from the rest. The first run's settings with `track_gain` 3.35, on 40 held-out seeds:

| | Match | AUTO | Transition | Shift 2 | Shift 4 | End Game |
|---|---|---|---|---|---|---|
| Focus model | 697 | 72 | 87 | 194 | 174 | 149 |
| Learned settings | **727** (+30 ±11, better on 27/40) | 83 | 80 | 195 | 189 | 160 |

They are now in `frsim-focus.json`: the second AUTO trip 0.6 s later, full returns from 0.77 full, the robot home 0.36 s before the light, 2.34 s of grace shots, a 2.28 m rejoin gap. Some are lag settings, which the simulator has misjudged once (`track_gain`), so a live batch decides.

The restarted run (without `track_gain`) hovered at 722-737 on its check seeds and ended at 744 after generation 10, with `route_retime` on and the second AUTO trip 1.1 s later. On the 40 held-out seeds those settings scored 723: level with the focus model (-4 ±14, better on 19/40). AUTO rose to 100, but the transition fell to 66 and shift 2 to 188, the same trade the delayed trip always makes. The 744 was luck on the check seeds, so the focus model keeps the first run's settings.

### The seeing AI

On the calibrated simulator the saved AI scores 541 (547 under the old noisy aim). In shift 1 it spent up to 8 s inside our zone switching between the TRENCH and a BUMP as its way out: one high hopper frame shut the TRENCH, which dropped the departure. With the route's steady TRENCH (`steady_trench` weight): **566** (+25 ±11), now in `frsim-brain.json`.

Time use per period, 24 seeds (seconds firing / empty at home / away from home):

| | Shift 2 | Shift 4 | End Game |
|---|---|---|---|
| Route | 16.2 / 6.8 / 0.5 | 12.9 / 7.8 / 0.6 | 11.5 / 9.3 / 10.2 |
| Seeing AI | 11.9 / 6.0 / 6.8 | 8.5 / 11.7 / 6.9 | 9.1 / 10.3 / 11.1 |

The route stays home in lit shifts and keeps firing; the AI leaves for the neutral zone and still sits empty longer. It isn't the dry-zone rule: never leaving on it (`home_dry_s` 30) scored +5 ±8, and shift 2 didn't move. In shift 2 the AI leaves empty with 8-12 s of light left and comes back near the close; in shift 4 its trips are early End Game refills.

Shift 1 sets shift 2, and there the AI falls short (6 traced seeds each):

| | Away from home | Passed | Picked up | Our zone at shift 2 | Load at shift 2 |
|---|---|---|---|---|---|
| Route | 84% | 74 | 167 | 144 | 92 |
| Seeing AI | 70% | 41 | 140 | 109 | 105 |

Both leave home 2.5-3.5 s into shift 1. The AI heads home with 9.1 s left (its learned `reserve_min_s`): it stops passing, fills up, and is home 2-5.5 s before the light, where the route is still out. A shorter reserve doesn't help: 5 and 6.5 s left shift 1 and 2 level and lost 25 in shift 4. Passing at a lower hopper reading (`feed_fill` 0.35) changed nothing: most passes come from sweeps in the pass lanes, not from that rule. Also tried: heading home earlier in dark shifts (`reserve_min_s` 5 and 6.5: -36 and -39, all in shift 4), and a longer run-up to BUMPs (2.1 m: -34). The BUMP stall remains: a robot that lines up after a turn reaches the ramp under 2 m/s and backs off it.

### Competitive play

`frsim-transfer.mjs --opponent scorer|defense|hybrid [--opp-robot KEY]` puts a red AI robot on the field (matchMode 1v1) and reports red's score and the margin. 6 seeds each:

| | vs scorer (1678) | vs defense (8793) | vs hybrid (1690) |
|---|---|---|---|
| Route: won, margin, our FUEL | 1/6, -88, 388 | 6/6, +516, 466 | 6/6, +233, 500 |
| Seeing AI | 1/6, -94, 377 | 6/6, +432, 356 | 6/6, +171, 418 |

Both lose to a scorer: it takes the neutral zone's FUEL and our robot scores about 300 below its solo score. A defender cuts the route by 230 and the AI by 210, and gives away 13-15 fouls.

## The learned settings live, and the AUTO opening (2026-12-14)

The learned route settings played 40 live matches: 720 (707-733), against 704 for the version before and a forecast of 727 (713-741). Counted the same way from the logs (the trainer now books a dark shift's grace with the lit period before, so the older batch's own breakdown isn't comparable):

| Period | Before | Learned | Live | Simulator said |
|---|---|---|---|---|
| AUTO | 74 | 74 | -1 (±12) | +11 (±3) |
| Transition and shift 1 | 99 | 96 | -3 (±8) | -9 (±5) |
| Shift 2 and 3 | 206 | 213 | +7 (±9) | +2 (±14) |
| Shift 4 | 171 | 172 | +1 (±8) | +15 (±11) |
| End Game | 151 | 163 | +12 (±10) | +11 (±11) |

**AUTO gained live, inside each kind of opening.** The route sweeps the whole midfield line and turns home at about 3 s; live the robot runs about 1.3 s behind it. A full hopper reading halfway along the line sends it straight home (`full_return`, home by 5.5 s); otherwise it follows the expert to the far end and back over the BUMP, home 2 s later.

| Opening | Before | Learned |
|---|---|---|
| Turned home on a full reading | 84 (29 matches) | 91 (23) |
| Followed the expert to the far end | 44 (6) | 56 (8) |
| Lost the position fix over 1 s | 42 (5) | 45 (9) |

The learned batch drew 17 failed openings against 11 (chance: p about 0.24), and each costs 35-45 AUTO points, which hid the gain. The simulator fails about as many: 32% of 120 fresh tracks scored under 75 in AUTO. In the ablation the whole AUTO gain comes from `alt_trip_delay_s` (AUTO 83 -> 74 without it).

**Shift 4's +15 was mostly luck on those 40 tracks.** Reverting any one learned setting dropped the simulator's shift 4 by 6-10, even AUTO-only ones (`alt_trip_delay_s`, `route_lead_s`): small changes re-roll shift 4. The real gain is probably about 5, which fits live.

**Three learned settings do nothing in the simulator:** `edge_lead_s`, `edge_grace_s` and `delay_comp_max_s` give the same match on every held-out seed at the old and learned values, so the learner moved them at random and only live play can judge them.

**Why openings fail live.** Of 80 openings, 52 turned home on a full reading, 14 followed the expert to the far end, and 14 lost the position fix for over a second.
- *The hopper reading:* the filtered fill (0.48 s median, rising at most 0.6 a second) peaked at 0.6-0.7 in the far-end openings checked and never reached `full_fill`, because the opening reading jumps between 0.3 and 1.0. A replay of the logged observations through `frsim-live-policy.mjs` reproduces the controller's decisions frame for frame (`live_replay.py` in the session scratchpad).
- *The position fix:* with no tags in view in midfield, the runner releases every key, flips the camera, then turns on the spot to find tags. One opening stood still from 2.5 to 5.9 s.

Live, matches with a failed opening scored about 50 less overall (680 and 673 against 731), but matches that lose the opening may be worse for other reasons too.

**`opening_cut_s`** (off by default): on AUTO's first trip, from this many seconds into the match, go straight home whenever the hopper reads any load. Live, good openings that turned at 3.3-3.9 s scored 92-93 in AUTO, those at 3.9-4.2 s 83, so turning earlier costs nothing there. In the simulator it lifts AUTO but the transition gives it back:

| Cut | Tracks | Match | AUTO | Transition |
|---|---|---|---|---|
| 3.4 s | 40 held-out | +2 (±20) | +11 | -9 |
| 3.8 s | 40 held-out | -18 (±19) | +7 | -4 |
| 4.2 s | 40 held-out | -9 (±13) | +8 | -3 |
| 3.5 s | 120 fresh | -11 (±13) | +8 (±3) | -8 (±4) |

On failed openings it adds 23-29 AUTO points and the match comes out level (±22); on good ones the match loses 19 (±15) with AUTO unchanged. So it stays off until a live batch can judge it.

**`pose_bridge_s`, now 1.0 in the focus model:** the controller drives through position dropouts. Live, the pose dropped out about 10 times a match (791 in 80), mostly for a single frame, and each time the runner released every key; the 52 dropouts of 0.7 s or more were half in AUTO at midfield, where the follow camera (always facing +x, 3.8 m behind the robot) sees only the far wall's tags. Now `frsim-live-policy.mjs` carries the last position on at the last measured velocity for up to 1 s (`dead_reckoning`), with no camera so the FUEL map erases nothing, and steers by the last camera direction. After 1 s it answers `no_pose` and the runner flips the camera and turns to find tags as before. The simulator's pose gaps (2.1% of frames, three times as often in AUTO) go through the same bridge.

| Simulator, live mode | Match | AUTO | Transition | AUTO under 75 |
|---|---|---|---|---|
| 0.6 s, 40 held-out tracks | -3 (±26) | +8 | -7 | |
| 1.0 s, 40 held-out tracks | -1 (±26) | +9 | -8 | |
| 1.0 s, 120 fresh tracks | +5 (±14) | +9 (±4) | -6 (±4) | 14% against 32% |

In the simulator, anything that raises AUTO gives part of it back in the transition (the later second trip, the opening cut and the bridge all do), but live the transition scored the same after failed and good openings (98.5 and 98.8). Replaying three live matches with dropouts through the bridged controller answered every frame: dropouts up to 1 s were bridged, the rest fell back to the tag search.

## Where the expert's points come from, and the dark-shift tries (2026-12-14)

The second batch of the learned settings (2c38389b20, 40 more live matches, 79 of 80 counted) averaged 719; its best match scored 848. Read keyframe by keyframe (FUEL positions every 1.3 s), that 848 replay, a simulator trace of the same settings and the expert's 1238 replay show the same flaws the eye sees:

* **Empty wall runs.** At the start of shift 1, shift 3 and End Game the route leaves home along the right TRENCH (z +3.4) and collects 0-15 FUEL on the way, while 55-80 FUEL lie in piles 1-3 m past our HUB (around x -2.2 to -0.8, z ±0.8). Those piles are the FUEL our HUB returns during every lit shift. The simulator builds them too (60-77 by the end of shift 2).
* **Passing time.** 4414 fires 14 FUEL a second, whether scoring or passing. Over both dark shifts our robot is loaded but not passing for about 24 s a match: about 11 s because the route passes only inside the recorded match's feed windows (shift 1 35.7-54.2 s, shift 3 84.8-103.6 s), and about 5.5 s because a pass within 1.12 m of the centre line is refused (`feedLane`). In shift 3 it sits full (115) for about 9 s.
* **The expert's economy.** In shift 1 the expert stocks our zone from 52 to 296 FUEL, plus 90 in the hopper at the light (ours: about 150 plus 110). It passes for about 17 of the 25 s, from just past our HUB, while it rakes the piles there. Its passes land along the right wall and corner, and in shift 2 it laps that wall at about 0.5 m/s, clearing about 10 FUEL a second while it shoots at 14 (ours: about 4.5). It scores 322 in shift 2, against our 214-234. The two robots score at the same rate; the expert's lit shifts never run dry.

What I tried on the 40 held-out tracks (base: the focus model with `pose_bridge_s`, 725.9):

| Change | Score | Notes |
|---|---|---|
| `ai_dark`: the seeing AI drives the dark shifts | -37 (±24) | It stocks less (249 and 223, against 272 and 267) and heads home 4-5 s early |
| `dark_harvest`: rake the piles past our HUB, facing midfield, passing | -197 (±26) | Approaching sideways pushes the pile away; the hopper stays at 0-22 |
| `dark_harvest` with `harvest_face_travel` | -158 to -187 | |
| `dark_pass`: pass whenever loaded and safe in a dark shift | -7 (±31) | More FUEL in our zone (190 against 160) but less in the hopper (45 against 112) |
| `dark_pass` with `center_pass` | -27 (±25) | |
| `dark_pass` with `pass_pack_s` 8, `pass_min_fill` 0.5, or 0.7 with `pass_pack_s` 7 | -1 to -5 | Level |

Why they fail:
* **The camera map forgets.** It keeps only what it saw in the last 4.8 s, and the camera looks along +x, so a robot in the neutral zone has no record of the piles behind it. In view, live vision detects each FUEL with a chance that falls with range (99% within 2 m, about 50% at 6-8 m, 1% behind a HUB), so a 60-FUEL pile shows as about 20-35. (An earlier note here said 7-9: that compared a 0.5 m square with a 1.5 m one.)
* **Periods are linked.** FUEL on our carpet at the light is worth far less than FUEL in the hopper, because the lit-shift laps clear it slowly. More passing only pays if the passes land where the lap goes, and the hopper still comes home full.

All of these stay off; `ai_dark`, `dark_harvest`, `dark_pass` and `center_pass` remain as options for the trainer.

### The FUEL world model, `pile_seek`, and the trainer

`fuel_world` keeps a FUEL world model (`frsim-fuel-world.mjs`): a count on every 0.25 m square, predicted from the game's rules and corrected by the camera.
* It starts from the game's staged slots (400 in the neutral zone, 24 in each DEPOT).
* It takes away what the intake drives over (unless the hopper is full) and pushes aside what the bumpers hit.
* It adds every FUEL we score back out of our HUB, from 2001 rests measured in two real replays (a median 2.5 m past the HUB's centre, 0.9 m to the side), and our passes near the alliance wall on the passer's side (254 landings).
* Each square the camera sees moves toward k / p, where k is the FUEL detected and p the chance live vision detects one there.

Against every true FUEL position in a traced simulator match, it finds the three biggest piles on our side 97% of the time (1.5 m squares, within one square), with counts close to the truth (54 against 57, 65 against 70). It puts about 29% of the FUEL in the wrong square. On its own it changes nothing the robot does (726 with or without it).

Used by the planners, it doesn't help yet. The thresholds were tuned to camera counts, which see about half of each pile, so with full counts the robot detours too often.

| On the 40 held-out tracks, against 725.9 | Score |
|---|---|
| `dark_harvest` planning straight sweeps on the world model | -110 to -153 |
| `fuel_world` feeding the route's own pile choices (LiveCycles, End Game refills) | +0 |
| ...with `pile_seek` | -9 |
| ...with `pile_seek`, in the dark shifts only | -9 |
| ...also with `pile_min_fuel` 40 and `pile_margin` 30 | +9 (±11) |
| **`pile_seek` on the camera map** | **+16 (±10)**, shift 2 +29 |
| `pile_seek` on 40 fresh tracks (against 729.0) | **+16 (±12)**, shift 2 +31, shift 4 -11 |

`pile_seek` makes the route leave its path in a dark shift for a pile that holds clearly more than the path ahead. On 80 tracks it gains about 16 (±8), mostly in the shift 2 it stocks for. It is on in the focus model from 2026-12-14. On 2026-12-09, with older code, it scored -5 under live vision, so the next batch decides.

The dark harvest's sweeps turn the robot often, and our controller refuses a pass while the turret swings or the robot crosses the centre line, so it collected but passed little (stock at the light 214 against 272).

The route learner (`frsim-learn.py --target route`) now also searches `pile_min_fuel`, `pile_margin`, `pass_pack_s` and `pass_min_fill`, and switches `dark_pass`, `center_pass`, `fuel_world` and `world_dark_only`, starting from the focus model.

Its 16-generation run (2026-12-15) kept generation 10, 757 on its 24 check seeds against the focus model's 726. On tracks it never saw it came out level: +9 (±11) on the 40 held-out tracks (751 against 742) and -8 (±11) on 40 fresh ones (737 against 745). It raised `route_lead_s` to 0.18 and set `pile_min_fuel` 24 and `pile_margin` 22, and left every new switch off. The focus model stays as it was.

### Faster AUTO and transition cycles (`auto_cycles`, 2026-12-15)

Where the shooter's time goes, focus model, 12 held-out tracks, from the first shot (6.3-7.5 s) to 35 s, leaving out the post-AUTO gap (20-23 s, robots disabled; `TIMING.autoGap`):

| Per match | Seconds |
|---|---|
| Shooting | 13.3 |
| Outside the zone with more than 40 aboard | 8.0 |
| At home, empty | 3.1 |
| Outside the zone with less | 2.2 |
| At home, loaded, not shooting | 1.5 |

It shoots 148-223 FUEL by 35 s (about 182). The second trip leaves at 13.5-14 s, collects 60-80 around the middle of the field and is still outside the zone when AUTO ends, so its load is shot at 24-31 s and there is no time for a transition trip.

4414 shoots 14 FUEL a second at best (12-14 in its team's binder), so 100 FUEL take 7 s. With the first shot at 6.5 s and the 3 s gap, AUTO and the transition leave about 25 s of shooting: 350 FUEL if the shooter never stopped. The 300-400 that some players reach in AUTO and the transition fits robots that shoot 23-26 a second (`js/robotConfigs.js`), not 4414.

`auto_cycles` (frsim-decisions.mjs `AutoCycles`, off by default) takes over when the route sets off on its second trip. On the FUEL world model it sweeps the densest 0.5 m squares within `cycles_max_x`, comes home once the load is all it can still shoot by `cycles_until_s` (or `cycles_load`), shoots it, and goes again while a trip can still score `cycles_min_fuel`. It drives into each sweep from 0.8 m behind its start, already facing along it: turning inside a pile under the live lag overshot by 30-50 degrees and missed most of the FUEL.

| 40 held-out tracks, against 741.7 | Match | AUTO + transition |
|---|---|---|
| `auto_cycles`, sweeps in front of our HUB (`cycles_max_x` 0.5) | -30 (±11) | -15.5 (±3.3) |
| ...out to 2 m past the centre line, 3 m sweeps | -15 (±11) | -7.5 (±4.2) |

The FUEL our HUB returns lies thin: 0-10 FUEL per 0.5 m square, spread over 1-4 m past the HUB and 3 m either side (the world model matched it square by square). The trips there collected about 7 FUEL a second, against 16 for the route's midfield trip through the staged rows. A return also stalled 2.5 s against the BUMP's edge. Shorter trips only pay where the FUEL is dense, and in AUTO and the transition that is the middle of the field, where the route already goes.

## The learned driver (`frsim-driver`, 2026-12-15)

A network that plays the whole match from what the robot knows, in place of the route. `learned_driver` (off by default) makes the live runner play it from `tools/nn/frsim-driver-policy.json`.

**What it sees** (207 numbers, `driverObservation`): the period and the time left in it, the HUB lights, the robot's pose and speed, the hopper reading, whether it is home or under a TRENCH, the FUEL taken in the last 2 s and the points scored in the last 3 s, and the FUEL world model's counts: field-wide on a 16 x 8 grid, and close up on 7 x 7 squares of 0.5 m around the robot. Never the route.

**What it chooses**, on every camera frame (about 6 a second), like the Rocket League bots' discrete sticks: field speed along x and along z (13 steps each), one of 32 headings, and whether to fire. Wall and structure clearance, stall recovery, the post-AUTO pause, the intake's unjamming and whether a shot or pass is safe now stay with the live controller (`frsim-expert-cycles.mjs`).

**How it learns** (`frsim-driver.py`):

1. **Copying** (`demos`, `bc`). The route plays live-mode matches and its own command is the answer for every frame. Some matches knock it off its path every 7 s or so.
2. **Correction rounds** (`dagger`). A copy that drifts gets into states the route never visits. So the newest driver drives about 60% of each match, in turns of 3-10 s, while the route keeps answering; the network retrains on everything recorded so far.
3. **Playing** (`ppo`). It plays matches itself, sampling its choices, and PPO improves it from the reward: in FUEL, 1 for each scored, 0.25 for each collected and 0.15 more for each beyond 2 in one frame (piles, not singles), 0.1 for each passed, minus 0.15 for pushing the stick without moving. A pull toward the demonstrations fades over the rounds.

The saved driver is replaced only when a greedy check on the 24 check seeds beats the best so far.

### The choices decide what training can reach

The first version chose a 1 m grid cell, one of 3 headings and one of 2 speeds, twice a second, and copied the route's cell within one step 96% of the time. It scored 272 on the held-out tracks (293 with knocked demonstrations). `--driver-policy route` showed why: it plays the route itself through the driver's choices, so it scores the most a perfect copy could.

| Choices (24 held-out tracks, route 741) | The route through them |
|---|---|
| 1 m cells, 3 headings, 2 speeds, every 0.5 s | 437 |
| Speeds, 16 headings, every 0.33 s, headings labelled from the turn the route had *sent* | 373 |
| ...labelled from the heading the route is *turning to* | 628 |
| ...and 32 headings | 605 |
| ...or 41 speeds | 607 |
| ...or every frame | 711 |
| **Every frame, 32 headings, 13 speeds** | **733 (-8 ±14)** |

The sent turn ramps up over several frames, so its first frames rounded to "don't turn" and the robot drove through piles sideways. Run this check before training on any new set of choices.

### Results: copying (2026-12-15)

The route scores 725.8 on the 24 check seeds (live mode).

| | Check seeds |
|---|---|
| Copied from 180 of the route's matches and 166 knocked ones | 671 |
| Correction round 1 (+150 shared matches) | 708 |
| **Correction round 2** | **718** |
| Correction round 3 | 713 |

On the 40 held-out tracks round 2 scores **715 without the route, against its 742 (-27 ±13)**: AUTO +7, transition +10, shift 2 -7, shift 4 -7, End Game -34. Played through `learned_driver`, as the live runner would, all 40 scores are the same. Copying levels off there, since the route is the answer key; PPO is what can pass it.

### PPO

`ppo` starts from the best copy. Its critic has its own layers: sharing them with the driver, rounds meant to train only the critic changed 20-36% of the driver's choices. Separate, it explains 88-96% of the points to come. Sampling its choices costs the driver about 65 points (653 against 718), and each round moves it at most `--target-kl` from where it was. A round is 64 matches and about 2 minutes.

| | Exploring (new tracks each round) | Check seeds, greedy (route 725.8) |
|---|---|---|
| Start (best copy) | 653 | 718 |
| Round 5 (2 rounds of learning) | 664 | 738 |
| Round 10 | 679 | 759 |
| Round 15 | 699 | 781 |
| Round 20 (learning rate raised from 1e-4 to 2.5e-4 after 15) | 721 | 782 |
| Round 25 | 745 | 802 |

On 80 tracks no training or saving decision used (40 held-out and 40 fresh), against the route with the focus settings (743.4):

| | Driver | Difference | Better on |
|---|---|---|---|
| Round 15 | 767 | +24 (±9) | 49 of 80 |
| **Round 25** | **812** | **+69 (±8)** | 67 of 80 |

Round 25 scored 728-880. By period, against the route: AUTO 104 (92), transition 91 (76), shift 1 20 (14), shift 2 230 (220), shift 4 205 (178), End Game 158 (160).

**On real camera data.** Four live matches of 2026-12-14 replayed through the driver frame by frame (it answers, but the robot in the log does not follow it): it answered every frame with a position, drove within 45 degrees of the route's direction on 91-92% of the moving frames, fired when the route did on 93-95%, and stood still while the route drove on 1%.

`learned_driver` is on in `frsim-focus.json` from 2026-12-15, so the next focus batch plays it. The trainers (`frsim-driver.py`, `frsim-learn.py --target route`, `frsim-ppo.py --base route`) leave that switch out and keep playing the route. To go back to the route, set it to false.


### It had learned the route's path, not to look for FUEL (2026-12-15)

Round 35 (843 on the check seeds) played side by side with the route on 8 tracks was a mean 0.3-0.9 m from it at the same moment in every period, and drove outside our zone without picking FUEL up for as long (9.1 s a match against 8.0). It scored more by making the same trips better. FRSim stages the same FUEL in the same rows and we always start under the same TRENCH, so a path that worked once keeps working, and PPO still pulled the driver toward the route's answers.

Practice fields (`frsim-practice.mjs`, `--vary SEED`) show it. They put the FUEL in 4-11 piles at random places (70-370 of the 392 FUEL leave the middle rows), start the robot anywhere along the line and change how far and wide the HUB rolls FUEL back out. The FUEL world model starts from the new layout, as it knows FRSim's own.

| 40 held-out tracks | Our field | Practice FUEL, our start | Practice FUEL and start |
|---|---|---|---|
| The route | 742 | 671 | |
| Driver, round 35 | 828 | 716 | 682 |

From here `ppo` trains **without the route**: no copying, no pull toward its answers, none of its matches.

- 60% of the matches are on practice fields, the rest on ours.
- **Turns at a pile** (`SeekTurns`, `--seek`): about every 28 s of exploring, for 2-5 s, the robot drives through a pile picked from the world model. Small random changes to the sticks six times a second cancel out, so on its own the driver only tries its usual path a little to the left or right. Such a turn teaches only where it did better than the critic expected (about 40% do). At first these lessons were six times stronger and twice as frequent; two rounds took the check from 843 to 801.
- Driving outside our zone without picking up FUEL costs 0.15 FUEL a frame. Every reward but the points fades by 1.5% a round, so in the end only the score counts.
- Discount 0.997 a decision (about 55 s ahead, was 24 s), so FUEL passed home in a dark shift is credited for the lit shift after it.
- The saved driver is the best on the 24 check seeds by three parts our field (the one FRSim plays) and one part practice fields.

| Round | Our field | Practice fields | Drives empty, our field |
|---|---|---|---|
| Before (round 35 of the earlier run) | 843 | 660 | 7.9 s |
| 5 (2 rounds of learning) | 835 | 680 | 8.1 s |
| 10 | 816 | 696 | 8.0 s |
| 15 | 841 | 715 | 7.2 s |

Round 15 on the 40 held-out tracks, against round 35 of the earlier run:

| | Before | Round 15 | Change |
|---|---|---|---|
| Our field | 828 | 840 | +13 (±9) |
| Practice FUEL, our start | 716 | 753 | +37 (±13) |
| Practice FUEL and start | 682 | 695 | +13 (±23), one match stuck at 23 points |

### What 1,000 takes, and faster training (2026-12-15)

Round 35 in 8 simulated matches: 99% of its shots at the HUB score, from 2 to 5 m, moving or not. What it lacks is time spent shooting: 61 of the 110 s our HUB is lit. 1,000 points take about 74.

| Seconds of each lit period | Shooting | Away | Home, empty | Home, loaded, not shooting |
|---|---|---|---|---|
| AUTO (20) | 7.9 | 11.2 | 0.0 | 0.4 |
| Transition (10) | 8.0 | 1.0 | 0.1 | 0.7 |
| Shift 2 (25) | 17.4 | 0.0 | 5.9 | 1.6 |
| Shift 4 (25) | 16.3 | 0.3 | 4.4 | 3.9 |
| End Game (30) | 11.4 | 10.8 | 6.5 | 0.9 |

Empty at home does not mean there is nothing there: 60-100 FUEL still lay in our zone when its hopper ran dry. Started where the expert stood as our HUB lit (295-304 FUEL at home, 81-90 aboard), round 20 scored 253 and 206 in shifts 2 and 4; the expert scored over 300. So it is slow at clearing a full zone as well as short of stock.

**Practice from moments.** `startMoment` (frsim-practice.mjs) starts a match anywhere from the transition on, with a saved moment's FUEL, robot, hopper and clock. `ppo` saves moments from its own matches (the last 60) and `frsim-driver.py moments REPLAY...` takes them from replays: the expert's, and our 848 match of 2026-12-14. 72 clips a round: 45% a dark shift and the light after it, 15% a light, 40% End Game; a quarter start from a replay. A clip that is cut short is credited with what the critic thinks it was still worth. (FUEL must not be placed under the robot: the replays list the hopper's FUEL too, and it wedged the robot. A practice pile on the start did the same: the 23-point match.)

**Credit for stock.** FUEL at home or aboard that can still be shot counts 0.35 at once and is paid back when it is shot or lost, so over a match only points add up. It replaces the fading rewards for pickups and passes.

**Longer physics steps.** 60% of a match's time is the physics step. `SIM_HZ` sets its rate (js/constants.js; the game always runs at 120). 36 held-out tracks, round 20:

| Steps a second | Matches a minute | Score |
|---|---|---|
| 120 | 24.7 | 835 |
| 80 | 29.0 | 854 |
| 60 | 35.5 | 833 |
| **48** | **40.8** | **834** |
| 40 | 47.5 | 814 |

Practice runs at 48; every check runs at 120. Fewer solver iterations, no continuous collision detection and 24 matches at once made no difference.

With the learning rate up from 2e-4 to 3.5e-4, a round (48 matches and 72 clips) takes 1.3 minutes, was 3.3 (80 matches).

| Round of this run | Our field | Practice fields |
|---|---|---|
| Before (round 20 of the last run) | 831 | 700-718 |
| 5 | 831 | 727 |
| 10 | 855 | 729 |
| 15 | 845 | 755 |
| 20 | 859 | 723 |

Round 20 on the 40 held-out tracks:

| | Our field | Practice FUEL and start |
|---|---|---|
| The route | 742 | |
| Copied run, round 35 | 828 | 682 |
| First route-free run, round 15 | 840 | 695 |
| **This run, round 20** | **841** (+100 ±9 on the route, better on 38 of 40, best match 951) | **748** |

It drives around empty for 6.7 s a match (8.3 in round 35). From the expert's positions at the light it scores 245 and 197, no better yet. Leaving the intake on while it shoots slowly (the live shaping turns it off for about 24 s a match) and lifting the 2.9 m/s limit while shooting changed nothing beyond noise: 847, 856, 845 and 859 over 36 matches, 221-227 from the expert's positions.

From round 20 the checks come every 12 rounds: every 5, they took a third of the time.

Round 60 checked at 879 on our field and 767 on practice fields.

**More replays (2026-12-16).** `frsim-driver.py moments FOLDER` adds every solo blue 4414 replay in a folder that scored at least `--least` (800). Seven more went in: 945 to 1,331 points. The seven matches over 1,000, by period, against round 60's check:

| | AUTO | Transition | Shift 1 | Shift 2 | Shift 3 | Shift 4 | End Game |
|---|---|---|---|---|---|---|---|
| Matches over 1,000 (mean of 7) | 164 | 44 | 58 | 284 | 58 | 283 | 292 |
| Our driver, round 60 (simulator) | 108 | 91 | 26 | 262 | 6 | 213 | 174 |

(The HUD books the shots just after a HUB goes dark to the dark shift.) In End Game these players are away for 11 of the 30 s and home with an empty hopper for 0.2; our exploring driver is away for 16 and empty at home for 4.

### Learning from players' moves: tried, off (2026-12-16)

`frsim-lessons.mjs` turns a solo 4414 replay into steps in the shape of the driver's own rollouts: what it would have known, what the player did (retraced to a median 5 cm a step) and what came of it. `ppo --lesson-coef` then drew the driver toward a player's action only where the player did better than the driver's own critic expected, and only at the 40% of moments that made the most difference. Unaided, that picked End Game (55% of its moments), shift 4 (53%), the transition and AUTO, and little of shift 1. A driver that expects to do better than the players learns nothing from them.

Two runs of 24 rounds from the same driver (round 60), 11 matches of 1,056-1,333 points as lessons:

| Round 84, 40 held-out tracks | Our field | Practice FUEL and start | Best match |
|---|---|---|---|
| **Without lessons** | **887** (+145 ±11 on the route, better on 40 of 40) | **794** | 1,002 |
| With lessons (0.05) | 812 | 765 | 907 |

(These lessons were backwards: see the next section for the fair test.) With them it picked up less (994 FUEL a match against 1,060) and its worst match was 440. Single moves from another player's line do not fit the line the driver is on. The replays stay in use as places to start practice from, where it finds its own way on. `--lesson-coef` is 0 by default.

### The simulator's intake and heading were wrong, and the lessons were backwards (2026-12-16)

**Not what it sees.** Round 84 with perfect information, 40 held-out tracks (882.8 as it is): the true FUEL map 857, the true hopper 879, both 857. It has learned to play with its own map.

**From the same spot.** Started from 11 players' own moments (1,056-1,333 points), round 84 picked up far less than they did from there: 173 FUEL against 273 in shift 2, 158 against 279 in shift 4, 150 against 265 in End Game.

**`--driver-policy player:LESSONS.json`** drives our robot along a player's recorded path from that player's moment, so it measures the simulator and not the driver. It showed two mistakes:

1. **The replays count 4414's shooter end as its front**, this game its intake end: in 18 replays all of the 26,000 pickups were behind the robot. The lessons of 2026-12-16 therefore taught the driver to turn its intake *away* from the FUEL, and replay moments started it facing the wrong way. Both are turned round now.
2. **The simulator's intake was too weak.** FRSim takes any FUEL whose centre is in a box reaching 0.71 m ahead of the robot's centre, 0.52 m to either side and 0.21 m up, one a tick (99% of 7,677 pickups in 5 replays, ours the same as the players'). This game's has to touch it with a 30 in roller. The benchmark's 4414 now has FRSim's box (`FRSIM_INTAKE`).

| Along the players' own paths | FUEL in the first 8 s | Shift 2 points | Shift 4 points |
|---|---|---|---|
| The players | 87-92 | 305 | 314 |
| Roller intake | 48 | | |
| FRSim's box | 69 | | |
| FRSim's box, no live lag | 78 | 310 | 303 |

Along our own live match's path it takes 135 FUEL a period where the live robot took 151 (97 with the roller).

**The live heading.** With the right intake the route scored 896, about 150 more than live, so the weak intake had hidden another error. Lined up with their replays, live matches know the position to 0.12 m, but half their headings are estimated from the turns sent, and 15-22% of all headings are off by over 20 degrees, for about a second at a time and up to 8 s. The simulator added a small new error every frame. `live_heading` (frsim-live-flaws.mjs) plays back the errors of three live matches frame by frame (`frsim-live-heading.json`).

| 40 held-out tracks | Roller intake | FRSim's intake | ...and live headings | Live |
|---|---|---|---|---|
| The route | 742 | 896 | 835 | 719 (79 matches), 737 (the last 8) |
| Round 84 | 887 | 924 | 902 | not played |

What is left of the route's gap is even over the periods (about 12%). The robot's answer to its sticks (0.3-0.4 s late) and its rate of fire at every speed match live. The players fire 13 a second while they drive, our robot 11.

Scores from before 2026-12-16 03:00 are from the old simulator and don't compare with later ones. New baselines on the 24 check seeds: round 84 scores 892 on our field and 878 on practice fields.

**Lessons again, the right way round.** Two runs of 24 rounds from the same driver (round 114) in the corrected simulator:

| Round 138, 40 held-out tracks | Our field | Practice FUEL and start | Best match |
|---|---|---|---|
| **Without lessons** | **936** | **919** | 1,039 |
| With lessons (`--lesson-coef` 0.03) | 898 | 902 | 991 |

So they stay off. The replays go on as places to start practice from.

From the players' own moments, round 138 scores 283 in shift 2 (round 84: 258; the players 305), 266 in shift 4 (230; 314) and 192 in End Game (156; 270).

**Without the turns at a pile.** They began when the driver only knew the route's path. By round 138 it found piles by itself, only a third of the turns paid, and they took 10% of its practice. Two runs of 24 rounds from round 138:

| Round 162, 40 held-out tracks | Our field | Practice FUEL and start | Exploring, our field |
|---|---|---|---|
| With a turn about every 28 s | 948 | 947 | 814 |
| **Without (`--seek` 0, the default now)** | **975**, worst 841, best 1,062 | **963** | 913 |

**Round 204 averages over 1,000 in the corrected simulator** (40 held-out tracks, the route 835):

| | Mean | Worst-best | Matches of 1,000 or more |
|---|---|---|---|
| Our field | **1,015 (±7)**, ahead of the route on 40 of 40 | 898-1,094 | 29 of 40 |
| Practice FUEL and start | **1,005 (±8)** | 877-1,114 | 22 of 40 |

By period: AUTO 108, transition 88, shift 1 28, shift 2 278, shift 3 9, shift 4 254, End Game 250. From the players' own moments: 303 in shift 2 (they 305), 255 in shift 4 (314), 207 in End Game (270). The corrected intake is worth about 20-40 of the points gained since round 84's 887; the rest is learned (round 84 scores 902 in the same simulator). The same simulator puts the route about 12% above its live scores, so expect less than 1,015 live. It has not played live yet.

### Its first live batch: 614, because it played on bad information (2026-12-16)

40 matches of the learned driver, PPO round 20 (2b87dad; rounds 84 and 348 were committed but not merged into the checkout that played). `frsim-match.py` now prints the round: `Learned driver active, round N.`

| Points by period | AUTO | Transition | Shift 1 | Shift 2 | Shift 3 | Shift 4 | End Game | Match |
|---|---|---|---|---|---|---|---|---|
| Live (37 full matches, FRSim's results screens) | 45 | 81 | 13 | 190 | 3 | 175 | 108 | 614 |
| The same driver in the simulator that trained it | 103 | 93 | 26 | 269 | 6 | 214 | 193 | 904 |
| ...with the live errors below put in | 59 | 83 | 13 | 253 | 5 | 221 | 178 | 811 |

Of the other three, two stood still from 0:03 of AUTO to the end (80 and 71 on the HUD), and the last one's results screen wasn't captured (627 on the HUD).

A recorded live match (2026-12-14, 17:27) and its replay gave 972 camera frames with the true FUEL, load and pose. Live vision was wrong in five ways:

1. **It couldn't see a packed pile.** It looked for separate round FUEL, and a pile is one yellow patch. In the first 2 s of AUTO it found 0.1 of the 400 staged FUEL a frame, so the world model erased them (448 to 128 before the robot got there) and the driver turned round halfway across. `visible_fuel` now also fills patches wider than one FUEL: 92% of the staged pile, 77-92% of any pile beyond 4 m (was 3-17%).
2. **The hopper reading was off by 35 FUEL on average** (correlation with the true load 0.35). It looked at one patch above the rear light bar, which is the hopper from one side only. A full hopper read under half in 52% of frames. `hopper_fill` now looks over the whole robot through a small network (`frsim-hopper.json`): off by 16 on average, half the readings within 10, a full hopper under half in 13%.
3. **Its "overfull" flag came on in 10-41% of frames** and switched the intake off whenever the robot drove toward home, in the middle of the AUTO sweep too. It now means a reading of 0.85 or more. The driver never had it in training, so it no longer gets it.
4. **The position was 0.10 m and 0.07 m off, always the same way.** The follow camera is straight behind the robot, 3.64 m back (`FOLLOW_OFFSET`).
5. **The heading was unknown for the first 1.2 s.** FRSim always puts 4414 at (-3.757, -3.637), facing -90.7 degrees, so live vision starts from that (`START`). The simulator had started it 0.22 m off the wall and facing the field.

| The FUEL map in that match | Before | Now | The simulator's map now |
|---|---|---|---|
| FUEL in the wrong 1 m square, of about 400 | 183-254 | 147-207 | 168-221 |
| FUEL in it that isn't there | 65-189 | 57-105 | 59-99 |
| Hopper in shift 2 (true 0.40) | 0.15 | 0.37 | |

Behind a HUB the world model now ignores the camera: believing it put 76 of the 79 FUEL there in the wrong square, not 46.

**Standing still for two minutes.** Between the HUBs the follow camera is inside a HUB's net and reads no tag: the position is missing in 13-41% of frames within 0.8 m of the middle line there, and in under 1% everywhere else. The flipped camera is in the other HUB's net, and turning doesn't move it. `frsim_match_drive.py` now drives out sideways first (`leaving_the_net`).

**Stuck.** The learned driver had no stall recovery. `Unstick` (frsim-driver.mjs) backs it off after 1.2 s of pushing without moving, or 7 s (4 until 2026-12-17) lit without moving or scoring, trying every way while turning. One simulated match wedged in our TOWER goes from 740 to 945.

**"hud_score_misread_at_start" was the Winter Pass level.** The menu shows it where the HUD's score goes, and 37 of 40 matches began with a score of 32-34, so they didn't count. Scores read before the countdown are now dropped.

**The simulator now plays with all of it** (`frsim-live-flaws.mjs`): both detectors' measured chances, the recorded hopper readings, the heading errors in step with the match, position gaps between the HUBs, the real start. With the old flaws in, AUTO, the transition and the dark shifts come within 14 points of live. The lit periods don't: 253, 221 and 178 against 190, 175 and 108. The live map then held far more FUEL at home that wasn't there (132 against 93 in shift 2), which the fixed vision shouldn't, but only a live batch can tell. For the rest, every practice match now varies the robot a little (`vary_robot`): its intake's reach, width and rate, its answer to the sticks, and a quarter of them start without a heading.

Scores from before 2026-12-16 13:00 don't compare with later ones.

| 40 held-out tracks, this simulator | Our field | Worst-best | Practice FUEL and start | A weaker robot |
|---|---|---|---|---|
| Round 20 (the batch) | 857 (±9) | 728-966 | | |
| Round 348 (overnight, before all this) | 1,073 (±10) | 917-1,186 | 1,043 (±12) | 914 (±18) |
| **Round 396 (saved)** | **1,073 (±10)**, 35 of 40 at 1,000 or more | 922-1,166 | **1,054 (±12)** | **920 (±16)** |

Rounds 369-396 trained with the live errors and varied robots. They are level with round 348 on unseen tracks, so what today changed is what the robot sees, not how it plays. On the 24 check seeds round 396 looked 52 points better with the weaker robot (939 against 887); the held-out tracks put it at 6.

The saved driver is now picked on three things (`blend`): 40% our field, 25% practice fields, 35% our field with one of three weaker robots (`weaker_robot`).

**What to expect live.** The simulator with the batch's own errors in it still gave 811 where FRSim gave 614. If that ratio holds, round 396 scores about 800 live.

**It only knows one order of shifts.** One weaker-robot match scored 2 in AUTO, so our HUB was lit in shifts 1 and 3 instead of 2 and 4; the driver passed and waited at the wrong times and scored 419. Playing alone we always win AUTO. Against opponents it has to learn both.

### Its second live batch: 815, and a simulator that now says so (2026-12-16)

40 matches of PPO round 396 with the vision fixed the day before (3b9c634): 815 on average, 697-876, all 40 counted. Round 20 had averaged 614, the route 737.

The simulator still said 1,073. What was left between them:

1. **The heading was never read in shifts 1 and 3.** 4414's light bar is green while our HUB is lit, violet in End Game, and cream while it is dark. Only green and violet were read, so through 25 s of collecting the heading was a guess from the turns sent: off by a median 50-105 degrees when it was next read.
2. **It turned round when the robot drove at a pile.** Front was told from back by which side of the bar the robot's position was on, and the position lagged (3). Driving intake first above about 2 m/s put it on the wrong side. Of the live frames above 2.2 m/s with the bar read, 2% said intake first and about 55% shooter first.
3. **The position was behind the robot.** The follow camera trails it with a time constant of 0.15 s, so at 3 m/s the position was 0.36-0.48 m behind.
4. **The sticks have a dead zone of 0.12**, then scale: 0.12 gives no speed, 0.25 gives 0.15 of full speed, 0.40 gives 0.31 (80 live matches). The driver's slow, careful moves hardly happened. Turning is the same.
5. **The score went unread while our HUB was dark**, when its digits dim from 230 to 78. The FUEL map counts on it for what the HUB rolls out.
6. **The simulated robot wasn't FRSim's.** FRSim's drives at 4.3 m/s and takes 0.53 s from rest to 3 m/s. Ours topped out at 3.54 and was there in 0.30.

| Live vision against the recorded match's replay | Before | Now |
|---|---|---|
| Light bar read: shifts 1 and 3 / the rest | 0% / 63-77% | 88-89% / 92-100% |
| Heading, median (over 20 degrees) | 50-105 degrees at the end of a dark shift | 1-3 degrees (0-5%) |
| Position, median / 90% | 0.15 / 0.38 m | 0.02-0.04 / 0.09 m |
| Hopper, on average (of 115) | 16 FUEL | 10 |

`light_bar` (frsim_world_pose.py) fits the bar's line in any of its three colours and knows where on the robot it is, so it also gives the robot's position. The learned driver's sticks allow for the dead zone (`gamepadControl`, `exact`); the route and the adaptive controller keep theirs, which were tuned live without it.

**The simulator now agrees with live play.** Round 396 on 40 held-out tracks, with that batch's own errors put back (`--live-flaws '{"live_heading":2,"follow_lag_s":0.15,"score_dark":1,"pose_noise_m":0.06,"stick_dead":1}'`):

| | AUTO | Transition | Shift 1 | Shift 2 | Shift 3 | Shift 4 | End Game | Match |
|---|---|---|---|---|---|---|---|---|
| Live (39 results screens) | 99 | 71 | 8 | 241 | 5 | 237 | 152 | **812** |
| Simulator, that batch's errors | 109 | 69 | 14 | 186 | 19 | 223 | 165 | **785** |
| Simulator, all of it fixed | 106 | 77 | 28 | 242 | 18 | 258 | 250 | **979** |

Scores from before 2026-12-16 20:00 don't compare with later ones: the robot is different.

**What perfect readings are worth** (`frsim-transfer.mjs --truth`, round 396, 40 held-out tracks, before the fixes above): the true heading +58 (±11), the true hopper +11 (±13), the true position +13 (±14), every true FUEL position -30 (±11: the driver has learned to play with its own map), all four +56 (±11). Reading the game's own state would need a third-party extension that patches FRSim as it loads (`window.__nixGame` isn't in the stock game), for what the light bar now gives.

**36 rounds on FRSim's drivetrain** (PPO 397-432), 40 held-out tracks in the corrected simulator:

| | Our field | Worst-best | Practice FUEL and start | A weaker robot |
|---|---|---|---|---|
| Round 396, that batch's errors | 785 | 528-1,015 | | |
| Round 396, errors fixed | 979 (±16) | 748-1,147 | 968 (±19) | 868 (±16) |
| **Round 432 (saved)** | **1,073 (±12)**, 32 of 40 at 1,000 or more | 832-1,196 | **1,016 (±16)** | **987 (±11)** |

By period: AUTO 120, transition 82, shift 1 32, shift 2 269, shift 3 17, shift 4 277, End Game 277. Round 432 has not played live. The simulator came within 4% of the last batch, so about 1,000 live is the forecast, if the fixed readings work live as they do on the recording.

Twelve rounds later the trainer's check put round 444 ahead (1,034 against 1,001 for all three together). On the 40 held-out tracks it wasn't: 1,072, 1,011 and 941 against round 432's 1,073, 1,016 and 987. A check is 72 matches, so its best of several rounds is partly luck; score a new best on the held-out tracks before shipping it. Round 432 stays the driver.

Training now holds back its next matches within about 10 s of a live batch starting (`room_for_live_play`). It used to look only between rounds, so the batch's first match ran short of CPU.

### Its third live batch: 905, and five things FRSim does that the simulator didn't (2026-12-17)

20 matches of PPO round 432 on 5bf07e0: 905 on average (±10), 811-972, all counted. Round 396 had averaged 825 counted the same way. The trainer recorded 891: 7 of the 20 were read before their last shots had landed (see `settled_score` below).

What the robot saw was right. Against the replays of three of the matches its position was off by 0.03 m at the median (90%: 0.07 m), its heading by 1.2 degrees (5.4), its hopper by about 6 FUEL, and 94% of the FUEL it saw was there. The simulator still said 1,071. 53 replays at 30 frames a second, three of them this batch's, showed why:

1. **FRSim's HUB counts a FUEL 2.5 s after it leaves the robot** (the middle half 2.4-2.6 s, from any distance), as it rolls out of the HUB; the simulator's counted it after 1.3 s. It scores if it is counted between our light coming on and 4.3 s after it goes out. So the first shot that scores leaves 2.5 s before the light, and the last 1.8 s after it (`FRSIM_HUB`).
2. **The shooter slows down whenever the robot changes speed or direction.** Its aim leads the shot by the robot's velocity and has to catch up: 14 a second while the velocity is steady, 10.5 at 5.4-6.8 m/s2, 8.1 at 6.8-9, 5.9 at 9-11.4 and 2.1 past that. Turning costs nothing. Our driver nudges its sticks six times a second and fired 11.9 a second where the players fire 13.3 (`FRSIM_AIM`, fitted again the same day: see "Where live play loses its shots").
3. **Shots miss with speed**: 1% standing still, 5-7% at 1 m/s, 10% at 1.6, 25% above 2, for the players as for us. The simulator missed almost none.
4. **Passes get home from anywhere.** Of 4,519 passes 95% landed in our zone: 96% from within 1.1 m of the middle, 98% while turning faster than 3 rad/s. Our controller allowed them only from lanes round the HUBs, and live that blocked the trigger for 5 s of the two dark shifts.
5. **FRSim takes a stick that is already held** the moment the robots are enabled. Every player is moving 0.07 s into AUTO. Ours waited for the HUD to say AUTO had begun (first moving 0.33-0.67 s in), spent the next third of a second going sideways because its starting spot counted as blocked, and moved 0.4-1.2 s into TELEOP, with a full hopper 1-2 m from home.

With the first three in, round 432 scores 982 (±12) in the simulator, not 1,071, and its periods match the three replays:

| | AUTO | Transition | Shift 1 | Shift 2 | Shift 3 | Shift 4 | End Game | Match |
|---|---|---|---|---|---|---|---|---|
| Live, the 3 matches with replays | 100 | 67 | 43 | 240 | 32 | 222 | 239 | **942** |
| Simulator until now | 120 | 87 | 27 | 282 | 12 | 280 | 263 | **1,071** |
| Simulator with 1-3 | 112 | 65 | 40 | 235 | 26 | 237 | 267 | **982** |

**Where the points are.** Our three matches against 12 of the players' over 1,000:

| A match | Ours | Players |
|---|---|---|
| Picked up in shifts 1 / 3 | 256 / 211 | 258 / 274 |
| Passed home in shifts 1 / 3 | 148 / 92 | 160 / 163 |
| FUEL lying at home as shifts 2 / 4 begin | 211 / 139 | 276 / 282 |
| Shots from home in shifts 2 / 4 | 285 / 254 | 318 / 308 |
| Shot in AUTO | 98 | 151 |

In shift 3 ours was full after 7 s and then took in 9 FUEL every 2.5 s: it chose to hold its load 40-77% of the time through the first 8 s. The players pass from the start and never carry more than about 70.

**What changed in how it plays:**

- **Held starts** (`hold_starts`): the driver's own first move, worked out from where the robot is, is held through the countdown and the 3 s after AUTO (`ExpertCycles.holdStart`). `alongTrench` drives straight along a TRENCH where the move would cut its corner.
- **Passing**: `passClear` asks only whether our HUB is dark and the robot stays out of our zone. `dark_pass_fill` (0.4) passes whatever the driver chose while the hopper is that full and over 8 s are left. In the simulator it now passes 386 a match, not 257, and takes in 1,502, not 1,350.
- **Sticks between steps** (`DriverPolicy.between`): the driver still picks one of 13 steps, but drives between it and its neighbours by how likely each is. +32 (±15) over 32 tracks for round 516.
- **Shots at the light's edges** use FRSim's 2.5 s and 4.3 s (`scoreTiming`).

**More decisions a second don't help by themselves.** With the same total delay as live, round 432 at 12 frames a second scored -0 (±13) against 6, at 20 +4 (±17), and choosing 12 times a second +1 (±19). Live vision takes 58 ms a frame, so about 15 a second is the most it could do.

**Training** starts some of its practice with a player driving (`GuidedStart`): the first 3-20 s of an opening, or 3-15 s from a player's own moment in a later period. It isn't the driver's choice, so it is learned from only where it turned out better than the driver expected (30-60% of it). The best openings push 80-100 FUEL home in front of a loaded robot and shoot 195 in AUTO.

`settled_score` (frsim-train.py) reads the final score from the HUD after the buzzer when the results screen goes unread. Up to 65 points are still to come then: 2.5 s of shots on their way and a HUD read 2.2 s late.

#### What a review found before it was played

Four reviewers read the night's changes, and four more tried to refute what they found. What held up, and is fixed:

| Found | What it did | Fix |
|---|---|---|
| `Unstick` counted the 3 s pause after AUTO as pushing | TELEOP began with the robot backing away from home for 0.8 s: in 7 of the 20 live matches of 2026-12-17, replayed through the new code | It forgets what it saw before a gap of 0.7 s. Now 0 of 20 |
| Its 4 s without a point is shorter than a shot takes to show (2.5 s to count, 2.2 s to read) | It stopped 27 volleys in those 20 matches, 20 of them in End Game | 7 s, and an unread score doesn't count as none |
| The countdown's held move starts the input watchdog early | A blink of lost focus during the countdown ended the match as AUTO began | The match loop starts a new one |
| The simulator's clock was never part of a second old | The trigger opened up to a second later before a light than live | `clock_age_s` as LiveHud reports it. The trigger may go down 3.0 s before the light and comes up 1.35 s after it (`LEAD_S`, `RELEASE_S`, `edge_lead_s`, `edge_grace_s`) |
| Standing still, the blended sticks asked for 0.2 m/s, which live play raises until the robot moves | 169 single-frame jolts of up to 0.9 m/s while shooting, in 20 matches | Standing still is exactly that |
| Practice clips that start just after our light goes out had no grace | Shots FRSim counts scored nothing there | `startMoment` sets when the light went out |
| Clips ended with FUEL still on its way | Their last 2.5 s of shots looked worthless | They play on for `COUNT_S`, and nothing is learned from those seconds |
| `best.json` didn't say which rules its score came from | Round 480's 1,057 from before would have kept out every later driver | It keeps a hash of the simulator and settings; `ppo` checks the saved driver again when it differs |
| A new best replaced the driver in the middle of a live batch | Matches recorded under the wrong version | It waits in `runs/driver/best-policy.json` until the batch ends |
| The final score took any HUD read up to 70 points higher | A menu's 724 after a 697 | From 1.35 s after the buzzer it goes up by 16 at most. Over all 172 logs that keep these reads only the two wrong ones change |

Together they are worth +11 (±9) over 80 tracks to a driver that hadn't practised with them.

#### How FUEL rolls

The best players' AUTO is one trip: they come home with about 95 FUEL aboard and 80 more rolling ahead of them, then shoot while they sweep it up, 195 shots by 20 s. Ours stood still to shoot its 115, left about 70 lying at home and went out again: 119.

Our robot couldn't learn that in the simulator, for two reasons.

1. **FUEL stopped too soon.** Over 8,558 rolls in six replays it slows by 0.23 m/s2 (0.40 at 3 m/s, from the air); the simulator had 0.36 and 0.53. A FUEL at 1 m/s rolls 2.2 m, not 1.4. The HUB's roll-out had been fitted to that by slowing it less than it should: FRSim's leaves the ramp at 1.3 m/s, the simulator's at 1.6. With both right (`FRSIM_FUEL`: 0.225 and 0.6) FUEL out of the HUB stops 2.4 m past its centre (2.6 live, 2.9 a player's), and round 432 still scores 981.
2. **The guide drove behind the player.** `GuidedStart` steered by the sticks, with their lag, so it ran a second late, took the pile in and brought 30 home. It now moves the robot along the path itself (`carry`). From the same path it has 104 FUEL at home at 5 s, as the player had 102, and 163 points in AUTO, as they had 163.

A driver that has never practised from there gets nothing more out of it yet: +6 (±16) when it takes over at 6 s, -85 at 14 s. That is what the training now in progress is for.

The average of the networks after PPO rounds 573-612 scored 1,084 (±7) on the held-out tracks with all of the above in. Round 432 scored 981 (±12) in the same simulator and 905 live.

#### Where live play loses its shots

The three replays of the 2026-12-17 batch line up with their own logs to 4 cm, so for the first time the sticks, the robot and the shots could be put side by side (14 replays in all, at 30 frames a second).

While it stands loaded at home with the light on, the best two players fire 13.8 and 13.6 shots a second. Ours fired 11.9. It isn't away or empty longer than they are. It turns back and forth:

| A match, at home with the light on | Sharp turns | Shots lost to every sharp change |
|---|---|---|
| Players | 10 | 48 |
| Round 432 live | 54 | 142 |
| Round 432 in the simulator | 27 | 73 |

Those 69 shots are the 76 points between its 981 in the simulator and its 905 live. Live, its choices reverse half as often again (31 a match against 20), and the robot answers each about a fifth more sharply. More noise or more delay in the simulator doesn't reproduce it.

What changed:

1. **The firing rule is steeper and no longer charged twice** (`FRSIM_AIM`). The simulator's own turret and flywheel also made a moving robot wait, 9 s a match, on top of a rule that has FRSim's in it already. A player's own path now fires what it fired in FRSim, within 2%.
2. **The sticks glide** (`glide_s`, 0.08 s). While the driver shoots at home, each new choice is approached as a thumb would, about 60 times a second, in place of a jump every sixth of a second. Under live play's jitter that is worth 12 (±6) over 32 tracks; on the simulator's usual steadier robot a longer 0.1 s cost 18 (±9), so it is kept short.
3. **Practice robots jitter too** (`vary_robot`): some answer the sticks more sharply and see themselves less steadily. Fed the same recorded live frames, round 708 turns back on itself 17.7 times a match and round 432 26.7.
4. **The robot stays square between our wall and the TOWER** (`alongTower`). In 1 simulated match in 20 it turned in there, was pinned, and stood for 14 to 85 s. With it 1 in 70 does, for 4 to 10 s. It has not happened in 99 live matches.

Two changes are for learning only. Exploring draws now have a memory (`EXPLORE_MEMORY`): drawn afresh six times a second they cancel out, and nothing ever tries pushing a pile for a whole second. And a quarter of the practice openings play AUTO at home as the driver plays late in shift 2 (`LateShift`). From 5 to 14 s of AUTO it parks among 60 FUEL and takes in none; shown shift 2's clock it sweeps as it shoots, and scores 148 in AUTO, not 116. It then stands empty as TELEOP begins, which is what it has to learn. AUTO is still 115.

Tried and dropped: evolving an opening as a fixed path from the players' eleven. It got to 241 points by the end of the transition (the driver: 237), and to 155 when the physics step changed, because where FUEL comes to rest is chaotic. AUTO has to be driven by what the robot sees.

**The driver as it stands** is PPO round 708. On the 40 held-out tracks:

| | Average | Over 1,000 |
|---|---|---|
| Our field | 1,134 (±11), 841-1,219 | 38 of 40 |
| Practice fields | 1,077 (±12), 904-1,188 | 32 of 40 |
| A weaker robot | 1,017 (±10), 884-1,106 | 25 of 40 |

In this simulator round 432 scores 1,032 (±19, 8 tracks), so it stands 127 above live, and about 1,000 live is a fair guess for round 708 if nothing here helps more live than it does in the simulator. Nothing here has been played live yet.

Scores from before 2026-12-17 14:00 don't compare with later ones.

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

**Train one model.** Plays the model in [frsim-focus.json](frsim-focus.json) on the current code in every match, with the same arming, F8 stop and Play again handling as `live`. Code changes don't need a commit: each version gets its own line in the report. On Windows, use `py` where `python` isn't found.

```powershell
py tools/nn/frsim-train.py focus --sim
py tools/nn/frsim-train.py focus --screen 0,0,2560,1384 --matches 20
py tools/nn/frsim-train.py focus --report
```

`focus --sim` forecasts the focus model in the simulator's live mode in about 10 minutes, without FRSim: run it before a batch. It came within 10 of live for the models tried so far (see [the live-mode section](#a-simulator-that-plays-like-live-2026-12-09-night)). `--params '{"full_return": true}'` tries other settings without editing frsim-focus.json. Nothing it does counts toward the record.

A batch stops early once its matches settle which side of the target the model is on (`--target`, 700 by default; `--target 0` plays every match). Matches vary by about ±55, so after each one the trainer works out the range the model's true average lies in (95%). It stops once that whole range is below the target, or above it, after at least 4 matches. Both 20-match batches of 2026-12-09 would have stopped after 4 matches, below 700. `--report` shows the range too, and the difference from the version before with its own range. A gain of 40 takes about 12 matches to settle, so when that comparison matters more than the target, play the whole batch with `--target 0`.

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
   1. Field play for big piles, with the score trigger held (`field-play-always-shoot`).
   2. The champion's settings with the score trigger held (`always-shoot`), then with pre-spin.
   3. Eager field play with smoother crossings, then with AUTO's second trip brought home.
   4. Field play, full return and zone sweep.
   5. Eager field play: it leaves the route for smaller advantages.
   6. Tighter route rejoin with full return.
   7. Zone sweep with full return.
   8. Tighter route rejoin.
   9. Eager zone sweep: smaller piles, a smaller margin over the route.
   10. Pile seek in the dark shifts.
   11. End Game recirculation with a tighter rejoin, then the other recirculation ideas.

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

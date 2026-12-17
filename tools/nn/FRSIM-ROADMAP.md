# FRSim 4414: roadmap to 1,000 points and multiplayer

The goal is a 4414 driver that averages 1,000 points and decides on its own, so it can play with other robots on the field. 1,000 is the first milestone, not the ceiling: the human match the route came from scored 1,266. Today it replays a recorded route and only departs from it in a few situations. This page starts from where things stand on 2026-12-08, then lays out the plan in order of points gained per unit of work. [FRSIM-TRAINER.md](FRSIM-TRAINER.md) covers how to run the trainer.

## Where we are

| | Score |
|---|---|
| Live, 17 valid matches | median 524, best 650 |
| Live, 20-match batch on 2026-12-08 (19 valid) | `field-play-eager` 552 over 6, now the champion |
| Live, fourth batch on 2026-12-09, 8 replays | 458 to 657, average 572 |
| Live, fifth batch on 2026-12-09, 3 replays | 499 to 507 |
| Live, 20-match `focus` batches on 2026-12-09 | `always_shoot` with `full_return` 607, `full_return` 604 |
| Simulator's live mode (the flaws measured live), `full_return`, 16 seeds | 595 |
| Same code, different matches | 459 to 578 (about ±60 of noise) |
| Route replay in the simulator | 624 |
| Simulator with the live AUTO opening, `full_return` and `always_shoot`, 16 seeds | 687 |
| …with the 4414 matched to FRSim's shooter | 792; `full_return` alone 834; with `edge_shots`, `steady_trench` and `home_by_light` 851 |
| Simulator's own route-free 4414 AI, 1v1 against a 2910 scorer, 5 seeds | 563 average (529 to 601) |
| The human match the route was recorded from | **1,266** (1,251 FUEL) |

Three facts set the plan:

1. **The robot can score 1,000.** A human driving 4414 scored 1,266. Replaying that human's path gets about 520 live and 624 in the simulator. The missing points come from what the human did differently in the moment, not from the path.
2. **Route-free play doesn't cost points.** The simulator's tactical 4414 AI (`tactical4414` in `js/opponent.js`) uses no route. With an opponent competing for FUEL, it scores about what the route replay scores alone.
3. **Neither one gets near 1,000.** Both top out around 550 to 650, so a better replay isn't enough. The bot needs better decisions about where FUEL is and when to collect it.

Points per period in the 19 valid matches of the 2026-12-08 batch, from the HUD score changes in each log, compared with the trainer's 1,000-point plan (`PLAN_1000` in `frsim-train.py`). A volley that lands across a period boundary counts in the later period, which moves some transition points into shift 2:

| Period | Seconds | Blue HUB | Batch average | 1,000 plan | Gap |
|---|---|---|---|---|---|
| AUTO | 20 | lit | 54 | 120 | −66 |
| Transition | 10 | lit | 34 | 50 | −16 |
| Shift 1 | 25 | dark | 1 | 25 | −24 |
| Shift 2 | 25 | lit | 213 | 250 | −37 |
| Shift 3 | 25 | dark | 0 | 25 | −25 |
| Shift 4 | 25 | lit | 151 | 250 | −99 |
| End Game | 30 | lit | **71** | 280 | **−209** |

End Game is still the biggest gap. The HUB is lit for all 30 seconds, yet the robot was empty for 11.6 of them on average. AUTO is next: the human's AUTO scored 155 and the replay scores 54.

## What 1,000 points takes

- Each FUEL is worth about 1 point. The blue HUB is lit for 110 of the 160 seconds.
- 1,000 points means about **9 FUEL per second across every lit second**.
- The shooter fires about 14 FUEL per second and the hopper holds 88, so the robot has to be shooting for about two-thirds of lit time.
- It can't find 1,000 FUEL by driving around while the HUB is lit. Most of the FUEL has to come from two places:
  - **Dark shifts.** Shifts 1 and 3 give 50 seconds that score nothing directly. They are for filling the hopper and building a pile near the shooting spot, so each lit window opens with a full volley and more FUEL close by.
  - **HUB outflow.** Scored FUEL leaves the HUB just past the alliance line. A short shoot → collect outflow → shoot loop keeps the shooter busy without long trips.

## Architecture: from route replay to decisions

Today the route replay (`frsim-expert-cycles.mjs`) is the driver. `field_play`, `recirc`, `zone_sweep` and `full_return` only step in when they see something better. For multiplayer, that has to flip: decisions drive, and following the route becomes one option among several. A route is only good when FUEL is where it was in the recorded match and nobody is in the way. With other robots on the field, neither holds.

| Layer | Today | Needed |
|---|---|---|
| Perception | Pose from the camera; HUD phase, clock and score; hopper fill; FUEL seen by the camera | Other robots (bumper colours); FUEL memory that forgets FUEL another robot took |
| World model | `FuelMap`, lit-window timing (`litSecondsLeft`) | FUEL piles with confidence that fades, obstacles, partner and opponent positions |
| Decisions | Route plus override modes | Every ~0.25 s, score each option and pick the best, with hysteresis so it doesn't flip back and forth |
| Control | Field navigation, keep-home shooting | Navigation around robots, shooting on the move, recovery when stuck |
| Learning | Trainer tunes settings on live matches | Same, plus a simulator pre-screen on random fields and a value model learned from logs |

The options the decision layer compares:

- collect a pile
- collect HUB outflow
- stage FUEL during a dark shift
- volley
- return home
- follow the route
- yield to another robot

Each option's value is the FUEL it's expected to score before the current or next lit window ends, per second spent. The route's value comes from `routeOutlook`, the FUEL it will pass, discounted when the camera shows that FUEL is missing. On the recorded field the route keeps winning; on a changed field it loses on its own merits, with no special case needed. Every option's value is logged each tick, so a bad decision can be traced to the estimate that caused it.

## Next: an AI that plays from what it sees (2026-12-10)

The route can't react to another robot, a different FUEL layout or a lost second, and it tops out at the match it was recorded from. Phases 3 and 5 come forward: a decision layer that drives from what the robot sees, with weights learned from its best matches. Live mode now forecasts live scores within about 10, at about 8 matches a minute on this PC, so the AI can be built and trained in simulation and only confirmed live.

Where it starts, live mode, 24 seeds:

| | Score | AUTO | Transition | Shift 2 | Shift 4 | End Game |
|---|---|---|---|---|---|---|
| Route (focus model) | 699 | 75 | 92 | 189 | 176 | 152 |
| Adaptive planner (`--adaptive-cycles`) | 344 | 59 | 6 | 123 | 100 | 49 |
| Solo planner (`--solo-feed`) | 323 | 53 | 14 | 114 | 106 | 34 |
| The network alone, 1 seed | 140 | | | | | |

**How it learns from its best matches.** A single match's score swings about 55 by luck, and every live match so far played the same route, so copying the best of them only teaches the route. Instead, each generation plays 48-96 live-mode matches with its weights varied around the current ones, keeps the top fifth by score, and moves the weights toward what those matches used (the cross-entropy method). Seeds are paired across generations to cut the luck. Live matches do the same with small variations: the trainer logs each match's weights and score, the best live matches pull the weights between batches, and a change is kept only if live mode confirms it on paired seeds, so the model doesn't regress. Later, the best matches' observations and actions can train the network itself.

- [ ] A decision layer that drives with no route: every ~0.3 s, value each option (collect a pile the map knows, go home and shoot, keep shooting, pass home in a dark shift) from pile size, travel time, hopper load and lit time left, with hysteresis. Navigation, crossings, aiming and the shot trigger stay as they are. Start with hand-set weights; beat the adaptive planner's 344.
- [ ] The learning loop in live mode (cross-entropy method on the decision weights): beat 500, then the route's 695. Built 2026-12-10: the adaptive planner's 27 decision constants are weights (`--brain-weights`), and `frsim-learn.py` learns them from each generation's best fifth, saving to `frsim-brain.json` only what beats the best 24-seed check.
- [x] Let the live trainer play learned weights: `frsim-match.py --adaptive-cycles --brain-weights tools/nn/frsim-brain.json`.
- [ ] Vary each live match's weights a little and feed the best live matches into the same learning.
- [x] PPO over the seeing AI's behaviours, the RLGym recipe (`frsim-ppo.py`, 2026-12-13).
- [ ] Behaviours PPO can't build from these options: the route's 4-5 FUEL a second in our zone. `wall_run` now faces along the wall like the route (2.3-3.0 a second, +10 ±15 forced in shifts 2 and 4); the route's own run reaches 28 a second on dense stretches.
- [ ] The seeing AI's BUMP crossings: about 44 s a match departing and returning against roughly 22 for straight runs. It reaches the lane sideways and overshoots it under live lag, then backs up to the approach point; four fixes tried, none helped (FRSIM-TRAINER.md, 2026-12-13).
- [ ] The seeing AI's AUTO: take the DEPOT while firing and fire the whole load (`load_count`, AUTO 79 -> 105), without losing the transition trip, which then leaves at about 17.5 s and often doesn't get back.
- [x] Combine the route and the seeing AI (2026-12-13). The AI playing AUTO for the route (`ai_auto`, `ai_auto_until_s`) never beat the route: its extra AUTO points come out of the route's own double sweep (623-646 against 659). PPO with the route as the base (`frsim-ppo.py --base route`) didn't either: with half-second hand-overs it settled on the route (659), with 4 s ones on the AI (525-535), because each AI stretch leaves the route off its time-indexed plan.
- [x] Let the route rejoin from anywhere (`route_retime`, 2026-12-13): level on the route alone (+5.5 ±23 over 48 seeds), and random 4 s hand-overs cost about as much with it. Fixed on the way: an AI pick at AUTO's first decision made the route give up for the whole match, in every earlier route-base PPO run.
- [x] Stop counting HUD misreads from after the buzzer (2026-12-13). With the results screen unread, a steady 713-720 read once the HUD went became the final score of 54 of 120 matches on 2026-12-10. The current focus model averages about 704 live, not 726; the `track_gain` 2.8 version about 602, not 659. New matches are capped at +30 within 4 s of the buzzer; `revalidate` corrects the history.
- [x] Study AUTO against the expert (2026-12-13). Mostly bookkeeping: our second trip scores in the transition. From AUTO to shift 1 the route scores 173 in live mode, the expert's replay 268: the DEPOT (on the far side from our start) and a full transition trip. Delaying the second trip 2 s (`alt_trip_delay_s`) gains 17 there but gives back about 12 in shift 2.
- [ ] Make the delayed AUTO trip pay: finish the transition volley by 33 s (it fires while moving, 11-12 a second against 14 standing) so shift 1 starts on time, then confirm live.
- [x] Check the HUB grace and End Game (2026-12-13). The robot already fires 2 s past each close (`edge_shots`); live it has 0.03-0.05 left in the hopper then, so 2-15 FUEL land after it against the expert's 50. Closing refill trips (-2.8 ±9) and End Game sweeps along the outer bands (-8 ±4.5) were tried and removed. End Game's second trip finds 14-26 FUEL: the field is thin by then.
- [x] Calibrate the simulator's lit shifts (2026-12-14): the live periods were misfiled (the HUD's score stands still while our HUB is dark; `period_points` fixed against 36 replays), and the simulator's robot aimed from a noisy pose estimate (`--aim truth` now; forecast 702 against live 704).
- [ ] Check the simulator's dark-shift passes against the replays: `always_shoot` still loses 47 there and was level live.
- [x] Check leaving the path to clear our zone in lit shifts (2026-12-14): `zone_sweep` at 0.9-2.6 m/s lost 13-54, `recirc` never triggers. The robot spends about 10 s of each lit shift empty at home, and 35-106 FUEL are left in our zone at End Game (up to about 35 trapped at the TOWER and DEPOT).
- [ ] Make our scored FUEL pile where End Game can sweep it, as the expert's scoring did behind our HUB: map where the HUB puts FUEL from each firing spot, and choose firing spots in shifts 2 and 4 for End Game's supply.
- [x] Learn the route's settings in the simulator (2026-12-14): `frsim-learn.py --target route`. The first run's settings (with `track_gain` kept at 3.35) scored 727 against 697 on 40 held-out seeds (`focus --sim --held-out`), and are now the focus model. Confirm live.
- [x] AUTO with three loads, as the expert's (2026-12-14): the expert's own opening, trips behind our HUB and the seeing AI's AUTO all gained AUTO and lost more in the transition (-5 to -72). Robots freeze 20-23 s, and only about 40 FUEL lie behind our HUB at 23 s.
- [x] Hold passes on the TOWER half (2026-12-14): live, a quarter of the passes from there end out of reach by the TOWER or DEPOT, but holding them lost 12: the robot picks up less.
- [ ] Stock our zone like the expert in shift 1: 311 FUEL at shift 2's start against our 180, with 37 left in the neutral zone against our 150. It's the biggest gap to the expert, and it sets shift 2.
- [ ] Beat a scoring opponent: route and seeing AI both lose 5 of 6 to a red 1678 scorer (`frsim-transfer.mjs --opponent scorer`), scoring about 300 below their solo scores. They beat defense and hybrid opponents.
- [ ] Route-base PPO with re-timing and the start fix (runs/ppo-route-route-retime/): if it beats its starting check, confirm it live (frsim-match.py needs `--option-policy` for the route).
- [ ] Let a hand-over to the AI last a whole AI trip (until it's home and has fired, with a cap) instead of 4 s: a 4 s stretch is too short for the AI's plans.
- [ ] Clear our zone as fast as the route (AI 1.8-2.6 FUEL a second in lit shifts after the 2026-12-10 fixes, route 4.2-4.8): the route drives straight to the alliance wall firing, then runs along it facing it. 511 on the check seeds; route 699.
- [x] Steady TRENCH for the seeing AI (2026-12-14): it no longer swaps between the TRENCH and a BUMP leaving home in a dark shift. 541 to 566 on the calibrated simulator.
- [ ] Keep the seeing AI home in lit shifts, as the route: it leaves for the neutral zone about 7 s of shifts 2 and 4 and fires 4-5 s less.
- [ ] Fix the seeing AI's BUMP stall: after a turn it reaches the ramp under 2 m/s and backs off it, then times out and tries the other BUMP. A longer run-up (2.1 m) lost 34.
- [ ] A FUEL map learned across matches: where piles lie, by period, from every match's detections, so the robot goes for piles the camera can't see from where it is.
- [ ] Play it live once it beats the route in live mode on paired seeds, with small variations each match and the best live matches steering the next batch.

## Roadmap

### Phase 0: reliable data

- [x] The restart no longer stalls the second match (2026-12-08).
- [x] Record the period breakdown in every match. When the results screen is missed, the trainer bins the HUD score changes in the log instead: 19 of 19 valid matches in the 2026-12-08 batch.
- [x] Run 20-match batches, with about 5 matches per candidate, so a 60-point difference shows up through the noise (first batch 2026-12-08, 19 of 20 unattended).
- [x] Turn in place to find a tag when the pose is lost, instead of standing still (one match stood for 55 s).
- [x] Calibrate the simulator's FUEL against FRSim replays (2026-12-08). Its HUB rolled scored FUEL to 4.2 m past the centre; in our live matches it stops at 2.9–3.2 m. The benchmark now uses `--hub-exit-scale 0.75`, and the rest matched already. See the trainer guide's calibration section.
- [x] Line up replays of live trainer matches with their logs (6 matches, 2026-12-08). Pose and shooting are fine. The robot moves half as much FUEL as the expert on the same path, because the intake leads the motion only 37% of the time: the live heading is unknown or wrong between rear-rail sightings. See the trainer guide's replay section.
- [x] Reliable heading (2026-12-08). Green rear-indicator readings in shifts 1 and 3 were false and End Game had none. Vision now trusts green readings by phase, reads the violet indicator in End Game, and carries the heading between readings with FRSim's fitted turn response. On the six logged matches the dark-shift heading error fell from a median of 38° to 15°. See the trainer guide's heading section.
- [x] Count every match: after the match ends every HUD read is a score read (12 of 20 final scores went uncounted in the fourth batch), and a champion match that settles a race promotes the challenger, pinned to the commit it was measured on (2026-12-09).
- [x] Count a match whose results screen was missed, using the HUD score's rises (2026-12-09). 16 of the 40 matches of batches 4 and 5 hadn't counted. Over 47 counted matches the rises came within 35 below to 13 above the counted score.
- [x] Train one model at a time (`focus`, 2026-12-09). A `live` batch spread 20 matches over four models, a quarter of them on the champion's older code. `focus` plays the settings in `frsim-focus.json` on the current code in every match and reports each code version on its own line.
- [x] Match the simulator's 4414 to FRSim's (2026-12-09): 14 FUEL a second standing, 10–12 driving, 115 aboard, nearly every shot scoring. It's the benchmark's default (`--shooter frsim`). The fifth batch's model scores 792 there against 575 live, and shift 2 matches live (207 against 203).
- [x] Try `full_return` without `always_shoot` live: 604 against 607, level. The matched simulator had said 834 against 792.
- [x] Stop a batch once it's settled which side of the target the model is on (`focus --target`, 2026-12-09). Both 20-match batches would have stopped after 4. `--report` shows the range of the true average and the difference from the version before.
- [x] A simulator that plays like live (`--live`, `focus --sim`, 2026-12-09): the late first frame, input lag, late HUD, position gaps and false hopper readings, all measured. `full_return` 595 against 604 live, with the same spread; it forecast the late-2026-12-09 settings at 609, and live had them at 605 after 9 matches. See the trainer guide's live-mode section.
- [x] Fix what the live flaws cost (2026-12-09): `hopper_spikes` and the phase taken from the HUD clock, 650 against 607 in live mode on 48 seeds. Leading the input lag lost 43 and was dropped.
- [ ] Confirm the fixes live (`hopper_spikes`, the phase from the HUD clock, AUTO from the countdown, `track_gain` 2.8, `endgame_trips`): live mode forecasts about 695. Check in the logs when the first AUTO frame comes (live mode assumes 0.45 s), and whether the robot leaves home again in End Game's last 7-9 s.
- [x] Find why the robot stops before the match ends (2026-12-10): it doesn't; the trainer drives to the end, but the robot sits home and empty for the last 5.7 s (median of 50 live matches). `endgame_trips` makes another End Game trip when the second load is out with 6.5 s or more left; it never fires in live mode, where the load lasts longer. `play_endgame` lost 18, and the hopper's remaining false zeros cost nothing.
- [ ] Learn the field from every match: build a FUEL map from each live match's detections (where piles lie, by period), and use it to choose piles the camera can't see from where the robot is. Each match logs thousands of sightings, so the map improves every match; one match's score (sd about 55) can't tell a 20-point setting change from luck, so settings should still change only between batches.
- [x] Re-tune the route follower for live lag (2026-12-10): `track_gain` 2.8 instead of 3.35, 695 against 666 in live mode on 48 seeds, better on 33. 2.4 scored about the same; 4.0 lost 51; `route_lead_s` 0.15 added nothing on top. Live mode's distance from the route's target matches live's in every period.
- [x] FUEL world model (`fuel_world`, 2026-12-14): staged layout, intake, HUB returns and passes from two real replays, camera correction by live detection chance. It finds the top-3 piles 97% of the time in the simulator; as a drop-in for the camera map it scores level.
- [ ] Re-tune the pile thresholds (`pile_min_fuel`, `pile_margin`, the End Game refill picks) for the world model's full counts, then let a policy trained in the simulator choose piles, passes and laps on it. The route learner now searches these.
- [ ] Confirm `pile_seek` live (on in the focus model from 2026-12-14: +16 ±8 on 80 simulator tracks, shift 2 +30).
- [ ] Concentrate passes where the lit-shift lap goes: the expert's land along one wall and corner, and its lap clears about 10 FUEL a second against our 4.5. `dark_pass` alone stocks the zone but empties the hopper (level overall).
- [x] A driver that plays without the route (`frsim-driver`, 2026-12-15): copied from the route with correction rounds, 715 against its 742 on 40 held-out tracks.
- [x] PPO on the driver (`frsim-driver.py ppo`): after 25 rounds 812 against the route's 743 on 80 unseen tracks (+69 ±8).
- [ ] A live batch with `learned_driver` on (it is, in the focus model). Keep PPO running.
- [ ] Train the driver without the route on practice fields (`frsim-driver.py ppo`, running from 2026-12-15) until it finds FUEL wherever it lies.
- [x] Faster training: clips from saved and expert moments, credit for stock, 48 Hz physics. 1.3 minutes a round, was 3.3.
- [x] The simulator takes FUEL as FRSim does, and its heading is off as it is live (2026-12-16). Scores before then don't compare.
- [x] 1,000 points on average in the simulator: 1,015 on 40 unseen tracks (round 204).
- [x] The learned driver's first live batch (2026-12-16): 614, against 904 in the simulator. Live vision missed packed piles, misread the hopper and was 12 cm off; all fixed, and the simulator now makes the same errors.
- [x] A live batch with the fixed vision (round 396, 2026-12-16): 815, all 40 matches counted.
- [x] Find why the lit periods fell short live: the heading was unread in the dark shifts and turned round when driving at a pile, the position trailed the robot, the sticks have a dead zone, and FRSim's robot is faster than ours was. The simulator with those errors gives 785 where live gave 812.
- [ ] A live batch with all of that fixed. The simulator should now forecast it to within about 5%.
- [ ] Save a replay from it, ideally with a screen recording, to check the readings against the truth again.
- [ ] Shift 4 and End Game from the players' positions: 255 and 207 (round 204) against their 314 and 270.
- [ ] Keep firing while driving: the players 13 a second, our robot 11.
- [ ] Train the driver against opponents, for competitive play. First train it with our HUB lit in shifts 1 and 3, as when the other side wins AUTO: it has never seen that order and scored 419 in it.
- [x] AUTO and transition cycles on the world model (`auto_cycles`, 2026-12-15): -15 to -30 on 40 held-out tracks. The shooter idles about 12 s of AUTO and the transition, but the FUEL in front of our HUB is too thin to fill a hopper quickly. Next: get the second AUTO trip home before the post-AUTO gap with a part load, so the transition has room for a third trip to the middle of the field.
- [ ] Confirm `pose_bridge_s` (1.0, in the focus model since 2026-12-14) live: the controller drives through position dropouts on a dead-reckoned position instead of stopping (simulator +5 ±14, AUTO +9, failed openings 32% -> 14%). Check the bridged frames in the logs (`bridged` in each proposal) and whether the robot hits anything while bridging.
- [ ] Judge `opening_cut_s` live (3.5 s): it rescues the 14 in 80 openings where the hopper never reads full (+23 AUTO there), but the simulator gives the gain back in the transition (-11 ±13 on 120 tracks).
- [ ] `edge_lead_s`, `edge_grace_s` and `delay_comp_max_s` change nothing in the simulator, so only live play can tune them.
- [ ] Re-tune the rest of the numeric settings in live mode: `delay_comp_max_s`, `rejoin_gap_m`, `settle_min_fill`, `full_fill`, `edge_lead_s`, `edge_grace_s` (the 2026-12-10 sweep was stopped before them).
- [x] Re-test the other on/off settings in live mode (2026-12-09): none settled as better on 24 seeds; `steady_trench` off (+19) and `pile_seek` (+16) came to +1 and +5 on 48, so the focus model stays. Wall sweeps for the FUEL against the alliance wall lost 45-65 and were dropped. See the trainer guide.
- [x] Measure what live vision misses and add it to live mode (2026-12-09): live detects 46% of FUEL in clear view, falling from 99% within 2 m to under 15% past 14 m, 1% behind a HUB, and none of the pile in our corner in 64% of keyframes. Live mode now detects a median 110-116 a frame against live's 113 (it was about 250); the models played live score 587 and 603 in it against 604 and 608 live, and the focus model still 650.
- [x] Measure the FUEL the robot knocks away (2026-12-09): of the FUEL it drives near, live takes in 44%, pushes 45% (a median 0.9 m, more the faster it drives) and loses under 1 a match off the field; the simulator takes 36% and pushes 53%, so it already scatters FUEL as FRSim does.
- [x] Re-test the FUEL-hunting settings with live vision and try covering the blind spots (2026-12-09): `pile_seek` −5, `zone_sweep` −34, `field_play` −32; remembering piles 15-30 s +1, slower End Game sweeps −3, End Game sweeps along a side wall −3. All dropped. Live, our corners keep at most 14 FUEL in big piles; the big piles left alone are in the neutral zone, about 150 FUEL each dark shift and 215 in End Game.
- [x] Find why less FUEL comes home in the dark shifts (2026-12-09). Intake is the limit, not hopper room: passing lighter loads took in no more. On the same route the expert met 28 FUEL a second and took in 12.5; ours meets 19 and takes 7.9, because FRSim's HUB spreads our shift-2 volley wide (1.2 m to the side) where the expert's dense pile sat on the route. The simulator dropped it in a 0.5 m strip and built the expert's pile; `--hub-exit-spread` 80 and `--hub-exit-scale` 0.85 now match FRSim (live mode: 595 against 604 live, 613 against 608). Lighter passing (−18 against `always_shoot`) and `pile_seek` (+8 ±17) did not help.
- [ ] Find live mode's missing AUTO points (56 against 87 live), and why it scores `always_shoot` about 40 low where live had it level: by period it loses in the lit shifts where live gained 9-13. Match the simulator's shooter spin-up and spin-down to FRSim's, and its lit-shift shot yield (about 90% of FUEL fired score, against nearly all live).
- [x] Check the dark-shift sweeps against where our own HUB outflow lands (2026-12-10). The route already crosses the pile behind our HUB three times in shift 3, and live mode meets 21 FUEL a second on its path against live's 19. The pile is smaller than the expert's because less FUEL goes through our HUB in shift 2, so there's nothing for a new sweep to find.
- [ ] Track seconds doing neither collecting nor firing, from 2–3 saved replays a batch: 68 a match against the expert's 12 (2026-12-09). It moves before the score does.
- [ ] Brake for home earlier, on the pose it predicts. Commands reach FRSim about 0.3 s after their frame (0.13 s to send, 0.17 s for FRSim to act), and the robot overshoots home by 0.5–1.7 m.
- [ ] Run a live batch with the new heading, saving a few replays. Check that the intake leads the motion past the alliance line far more than 37% of the time, and how much more FUEL reaches the zone in shifts 1 and 3.

**Gate:** 20 matches in a row with no manual input, and a period breakdown in at least 90% of them.

### Phase 1: End Game (50 → 150+)

- [x] Use the logs to find where the robot is and how full it is each second of End Game. In the 549 match it sat empty for 16 lit seconds, and 11.6 on average in the 2026-12-08 batch.
- [x] Go for big piles: field-play trips now reach any pile from the alliance line to 2 m past the centre line, value it by FUEL per second of the whole round trip, and only go when there is time to get back and shoot.
- [x] Steady the hopper reading that decisions use (median of half a second), so one bad frame doesn't send an empty robot home.
- [ ] Start End Game full: the end of shift 4 should go to a refill, not a last volley.
- [ ] Clean up big piles on both sides. The mirrored route collects on the driver's left, and at End Game 66–152 FUEL lay in the blue half on the right. `play_chain` chains passes through a pile while the hopper has room; it made no difference in the simulator, so it needs live matches.
- [ ] Run the HUB-outflow loop in End Game. The `recirc-endgame` challengers are already queued.
- [x] Keep End Game's phase between HUD reads (2026-12-09). Its gold clock can't be read, so the clock carry lapsed 5 s into End Game and every late read after that stopped the robot and dropped the trigger: 28% of End Game frames in the fifth batch. The carry now runs from the last fresh read.
- [x] Keep the triggers held 0.6 s when a late frame expires the input lease (2026-12-09). It expired about 16 times a match, each time dropping a volley or the intake.

**Target:** about 650 total.

### Phase 1b: smoother driving, then AUTO and transition

- [x] Back off, square up and retry when a command pushes into a BUMP or TRENCH without moving. Line up on the TRENCH lane before the opening (`smooth_crossings`, seeded as `field-play-eager-smooth`). In the batch, pushes at a BUMP edge lasted up to 5 s and off-centre TRENCH entries caused 87 turn-backs.
- [x] Bring AUTO's second trip home before the post-AUTO pause (`play_auto`, seeded as `field-play-eager-smooth-auto`). Simulator: 644 against 619, 7 of 8 seeds better; transition 67 → 72. Live, the batch's AUTO plus transition averaged 88 against the simulator's 134.
- [x] Stop AUTO turning home on a false full reading (2026-12-08). The hopper reading jumps to 0.55–0.85 as the robot reaches the centre pile, so AUTO came home with ~40 FUEL instead of ~100. The opening now turns on intake time, and every "full" check uses a reading that rises no faster than the intake can fill.
- [x] Keep a loaded robot out of the TRENCH: 2 s of intake on a trip shuts it until a volley empties the hopper. In the third batch, loaded robots hit the arm and stuck about 60 times.
- [x] Keep driving and shooting while the HUD lags: the match clock carries between reads, and score reads no longer hold up clock reads.
- [ ] Find why the game ignored the gamepad for the whole AUTO in 3 of 45 matches, and fall back to the keyboard there.
- [x] Run the live AUTO opening in the simulator (2026-12-09). Its start rule never fired there, so the simulator replayed the route's opening. Simulator 687 against 650.
- [ ] Make AUTO's second trip a short one. It follows the route out past the centre line and takes 8 s, so its load is shot in the transition. The expert's takes 4 s and is shot in AUTO, which leaves the transition for a third trip. A fifth-batch replay confirms it: the shooter fires from the moment the robot is home (the HUD score trails by 3–4 s), and the second load of 90 reaches home 0.7 s after AUTO ends, then waits out the 3 s gap. Following the expert's own opening instead (2026-12-09) lost 152 in the simulator: it doesn't fit our first trip or the FUEL that trip leaves, so the short trip has to be planned from the FUEL the robot sees.
- [ ] Redesign AUTO and the transition in the simulator: search start lanes, first pile and return path for the most FUEL scored by the end of the transition, then confirm the best two or three openings live. AUTO is 54 against the human's 155. The simulator now runs the live opening (`LiveCycles.openingTrip`: diagonal, midfield sweep, return over a BUMP), so it can search openings. Two leads from the live logs: after the first return the route rejoins at x = −6.7 and drives back to x = −5.8 before shooting, and in the transition it overshoots to x = −6.1 and first scores 7 s in.
- [x] Shoot through the edges of lit windows (`edge_shots`, 2026-12-09). FRSim credits FUEL up to 4.3 s after the HUB goes dark, and a shot takes 2–2.5 s to be credited, so the trigger is held from 1.5 s before the light until 2 s after it goes off. Live only: the simulator shows it costs nothing (842 against 834).
- [x] Keep the TRENCH open through single noisy hopper readings (`steady_trench`, 2026-12-09). They made the robot back away from the opening for 1–2 s, mostly in End Game.
- [x] Leave the neutral zone in time to be home when the HUB lights (`home_by_light`, 2026-12-09). The route comes home with no margin, and live the robot was on the BUMP at 108 s in 6 of 9 matches. Simulator 851 against 834, within the noise.
- [x] Start AUTO from the countdown (2026-12-10). The countdown lasts exactly 3 s, so the HUD reader starts AUTO 3 s after its first `starting` read, never early, instead of waiting for the AUTO label: the first frame should come about 0.45 s in instead of 0.93 s. Live mode, 48 seeds: 666 against 646, AUTO 72 against 52.
- [ ] Act a little before the predicted start, so the robot moves the moment AUTO starts, as the expert's does (0.1 s in). Worth about 12 more in live mode (678 at 0.10 s). Only if FRSim ignores input during the countdown: our logs never held input then.

**Gate:** no stall longer than 2 s in a 20-match batch, and AUTO plus transition at 120 or more.

### Phase 2: dark-shift staging (shifts 2 and 4 → 200+ each)

- [ ] Use shifts 1 and 3 to fill the hopper and leave a pile just inside the zone near the shooting spot. The tactical AI's `_stockpile4414` is a reference. The expert ends shift 1 with 295 FUEL in the blue zone and shift 3 with 314; we end with about 140.
- [x] Keep stockpiling all dark shift (`always_shoot`, 2026-12-09): pass a load home from the neutral zone instead of carrying a full hopper (63–89% of shift 3 in the fourth batch), and repeat the TRENCH-lane push. Simulator 650 against 638.
- [ ] Confirm live that `always_shoot` raises shift 3's FUEL out (3–24 in the fourth batch) and the zone's FUEL at the start of shifts 2 and 4.
- [ ] Track FUEL in the hopper plus the staged pile at the start of each lit window, and make it a trainer metric.
- [ ] Score our own pile in lit shifts. The route sweeps where the expert's pile was: in the fifth batch ours scored ~10 FUEL a second in our pile, then 1–3 a second for the last 10 s of shift 2 in the corner the expert's pile had been in. The expert creeps through its own pile at 0.1–0.7 m/s and keeps the hopper full while it shoots. `zone_sweep` and `field_play` chase visible FUEL but lose to the route in the simulator (672 and 657 against 687). A wall patrol round the TOWER lost too (431) and was removed. The simulator's shooter scores about 7.5 a second, so a lit shift tops out near 190 there: this needs `focus` matches live.

**Target:** about 750 total.

### Phase 3: decisions drive (multiplayer-ready)

- [ ] Flip the structure: the decision layer drives, and the route is one option valued by `routeOutlook`.
- [ ] Detect other robots from bumper colours, steer around them, and let the FUEL memory forget FUEL they took.
- [ ] Add a simulator benchmark with random FUEL layouts and an opponent. `tools/match.mjs` already runs 1v1 matches against the simulator's AIs.
- [ ] Track the route's share of lit seconds and watch it fall.

**Gate:** match the route on the recorded field and beat it by 10% or more on random fields and in 1v1.

**Target:** 800 or more alone, and full multiplayer matches without getting stuck.

### Phase 4: throughput (toward 9 FUEL per lit second)

- [ ] Shoot on the move while collecting near the HUB, and shorten cycles.
- [x] Keep the shooter spun up (`always_shoot`, 2026-12-09). FRSim's 4414 seemed to fire only after the trigger had been held about 1.2 s. Measured by the FUEL count, it fires a median 0.4 s after a press, and the FRSim-matched simulator scores `always_shoot` below `full_return` alone.
- [ ] Confirm live that shift 4 fires far more than 39–72% of the time (the expert: 100%).
- [ ] Choose among the AUTO openings from Phase 1b by start lane, and against where the partner robots start.

**Target:** 900 to 1,000.

### Phase 5: learned decisions

- [ ] Log each option's estimate and what it actually scored over the next few seconds. Fit a value model to that, and let the trainer tune it.
- [ ] Train in the simulator against random fields and opponents, then confirm live.

**Target:** 1,000 or more on average, alone and in multiplayer.

## Measured every match

- Total and points per period
- FUEL per lit second, and the share of lit time spent shooting
- Hopper fill at the start of each lit window
- Lit seconds with an empty hopper, and seconds stuck
- The route's share of lit seconds compared with the decision layer's

Targets are estimates from the arithmetic above. A phase is done only once its live numbers clear the gate.

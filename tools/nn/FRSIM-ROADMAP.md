# FRSim 4414: roadmap to 1,000 points and multiplayer

The goal is a 4414 driver that averages 1,000 points and decides on its own, so it can play with other robots on the field. Today it replays a recorded route and only departs from it in a few situations. This page starts from where things stand on 2026-12-08, then lays out the plan in order of points gained per unit of work. [FRSIM-TRAINER.md](FRSIM-TRAINER.md) covers how to run the trainer.

## Where we are

| | Score |
|---|---|
| Live, 17 valid matches | median 524, best 650 |
| Same code, different matches | 459 to 578 (about ±60 of noise) |
| Route replay in the simulator | 624 |
| Simulator's own route-free 4414 AI, 1v1 against a 2910 scorer, 5 seeds | 563 average (529 to 601) |
| The human match the route was recorded from | **1,266** (1,251 FUEL) |

Three facts set the plan:

1. **The robot can score 1,000.** A human driving 4414 scored 1,266. Replaying that human's path gets about 520 live and 624 in the simulator. The missing points come from what the human did differently in the moment, not from the path.
2. **Route-free play doesn't cost points.** The simulator's tactical 4414 AI (`tactical4414` in `js/opponent.js`) uses no route. With an opponent competing for FUEL, it scores about what the route replay scores alone.
3. **Neither one gets near 1,000.** Both top out around 550 to 650, so a better replay isn't enough. The bot needs better decisions about where FUEL is and when to collect it.

Points per period come from the 5 live matches with a period breakdown, compared with the trainer's 1,000-point plan (`PLAN_1000` in `frsim-train.py`):

| Period | Seconds | Blue HUB | Live average | 1,000 plan | Gap |
|---|---|---|---|---|---|
| AUTO | 20 | lit | 55 | 120 | −65 |
| Transition | 10 | lit | 76 | 50 | +26 |
| Shift 1 | 25 | dark | 4 | 25 | −21 |
| Shift 2 | 25 | lit | 131 | 250 | −119 |
| Shift 3 | 25 | dark | 2 | 25 | −23 |
| Shift 4 | 25 | lit | 138 | 250 | −112 |
| End Game | 30 | lit | **50** | 280 | **−230** |

End Game is the biggest gap. The HUB is lit for all 30 seconds, yet the robot scores less than a third of what it manages in a 25-second shift.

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

## Roadmap

### Phase 0: reliable data

- [x] The restart no longer stalls the second match (2026-12-08).
- [ ] Record the period breakdown in every match. Only 5 of 17 have one, and the trainer's focus on weak periods depends on it.
- [ ] Run 20-match batches, with about 5 matches per candidate, so a 60-point difference shows up through the noise.

**Gate:** 20 matches in a row with no manual input, and a period breakdown in at least 90% of them.

### Phase 1: End Game (50 → 150+)

- [ ] Use the logs to find where the robot is and how full it is each second of End Game. In the 549 match it sat empty for 16 lit seconds.
- [ ] Start End Game full: the end of shift 4 should go to a refill, not a last volley.
- [ ] Run the HUB-outflow loop in End Game. The `recirc-endgame` challengers are already queued.

**Target:** about 650 total.

### Phase 2: dark-shift staging (shifts 2 and 4 → 200+ each)

- [ ] Use shifts 1 and 3 to fill the hopper and leave a pile just inside the zone near the shooting spot. The tactical AI's `_stockpile4414` is a reference.
- [ ] Track FUEL in the hopper plus the staged pile at the start of each lit window, and make it a trainer metric.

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
- [ ] Choose among two or three AUTO openings by start lane (AUTO 55 → 100+).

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

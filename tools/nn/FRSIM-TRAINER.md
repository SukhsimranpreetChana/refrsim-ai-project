# FRSim champion/challenger trainer

`frsim-train.py` improves the live 4414 driver in FRSim without losing ground. It keeps the best controller found so far as the **champion**. It tries one change at a time as a **challenger**, and promotes a challenger only after several live matches beat the champion's recent average.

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

The current champion is the 549-point controller at `da62140`. `parity` confirms that today's code with default settings makes the same 942 of 942 decisions as that commit on the 549 log.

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

**Train unattended.** This plays champion and challenger matches back to back and restarts each match with **R**. Start the first match yourself after arming with F8. Leave the PC alone while it plays. Press **F8** to stop; progress is saved after every match and the next run continues from there.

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
   1. Champion settings on today's code. Commits since `da62140` changed the route tracker in ways the 549 log never exercised, so this measures that drift live.
   2. End Game recirculation.
   3. Tighter route rejoin.
   4. Both of the above.
   5. Recirculation, parking for the End Game volley only with a real load.
   6. Recirculation in every lit window.
   7. Eager recirculation.
2. **Then random mutations.** It changes one to three settings of the current champion, within the ranges in [frsim-params.mjs](frsim-params.mjs). The step size grows after a promotion and shrinks after rejections. Rejected settings are not retried. Recirculation settings are left out while recirculation is off, since they would do nothing.

Simulator screening from today, run against the champion's settings on 4 paired seeds (604 FUEL average):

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
2. **Use it** through `this.params.<name>` in [frsim-expert-cycles.mjs](frsim-expert-cycles.mjs) (or `frsim-recirc.mjs`).
3. **Add a test** to [frsim-recirc.test.mjs](frsim-recirc.test.mjs), and confirm the default setting changes nothing:
   ```powershell
   node --import ./tools/node-env.mjs --test tools/nn/frsim-recirc.test.mjs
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
cd tools/nn; python -m unittest test_frsim_vision test_frsim_gamepad test_frsim_train
```

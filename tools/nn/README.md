# Neural-network driver (end-to-end)

A neural network that drives the robot directly, the way you do with a controller. Ten times a second it chooses:
- how fast to move and in which direction,
- how fast to turn,
- whether to hold the intake, shoot, pass, or spit FUEL out (outtake).

It drives the whole match, AUTO included. Nothing is scripted for it. Aiming works the same as when you hold the trigger: the turret, or the chassis on the 2910, aims itself.

It learns by playing hundreds of thousands of matches with the game's own physics. It can start by copying your recorded driving, then improves against the scripted AIs and against older copies of itself.

## How it uses your computer
| Part | Job |
|---|---|
| **CPU, all threads** | One simulation worker per hardware thread, minus one for the trainer. On an i7-11700F (8 cores / 16 threads) that's **15 workers**, each playing full matches back to back. Each worker runs the network itself, so no worker ever waits on another. |
| **GPU (CUDA)** | PyTorch updates the network on your graphics card (an RTX 3070 here) while the workers keep playing. The new weights reach the workers between their chunks of play. |
| **RAM** | About 260 MB per worker, so roughly 4 GB with 15 workers. |

The workers run at below-normal priority, so the PC stays usable while training. Pass `--full-priority` to squeeze out the last few percent.

**What sets the speed:** the physics simulation of 504 FUEL balls on the CPU. The network math is tiny next to it, so the GPU spends most of its time waiting; that's normal for this kind of training.
- On 3 cores of a cloud machine: about 15–35 decisions per second per worker with an opponent robot, more when it plays alone. (The detailed robot and FUEL physics cost more than they used to.)
- On your i7, expect very roughly **300–800 decisions per second** in total, which is about 700–1,800 matches per hour. Check the dashboard for the real number.

## How long it takes
These are rough expectations, not measurements on your PC. End-to-end learning is slow compared with the scripted AI, which already knows how to play.
- **Lifting its score** past the human-player points takes a few million decisions: a few hours.
- **Learning to collect and score** on its own takes tens of millions of decisions: one or more nights.
- **Beating the Champs and Trained scripted AIs** is likely to take several nights.

Starting from your recorded driving (`--bc`) saves a lot of that.

The dashboard shows whether it's improving. If points per match stay flat for many hours, see Tips below.

## Fast training on the GPU (recommended start)
`nn-train-gpu.bat` runs `tools/nn/train_gpu.py`, which trains in a **simplified copy of the game that runs on the graphics card**. It plays 4,096 matches at once as tensor math, so the RTX 3070 does both the simulation and the learning. The full game, by contrast, needs one CPU thread per match.

**Match sizes:** 1v1, 2v2 and 3v3 (by default 25% / 15% / 60%). Teammates are the same network, so it learns to play together: splitting up, staying out of each other's way, and taking defense when that helps the alliance.

**How it's simplified** (`tools/nn/gpusim.py`):
- **Robots:** the real speed, acceleration and turning limits, and the real sizes, intake width, capacity, shot rate, flywheel spin-up and aiming. Each robot's numbers are exported from the real game into `tools/nn/gpusim-params.json` by `tools/nn/gpusim-export.mjs`.
- **Collisions:** robots are boxes. They collide with the walls, HUBs, TRENCH skirts, TOWERs and each other, so they can push, block and pin. Robots too tall for the TRENCH are stopped by its arm.
- **Intake:** matched to the real robots (`tools/intake-test.mjs`):
  - up to about 70 FUEL/s driving through a pile;
  - the rollers grip about a row at a time;
  - packing hoppers jam at about 80% of their listed capacity, as they do in the real game.
- **FUEL:**
  - rolls and slows down, and bounces off walls, field elements and bumpers;
  - pushed FUEL takes momentum from the robot;
  - FUEL can't stack: crowded FUEL is pushed apart, so a pile spreads instead of being swallowed in one spot.
  - It's still simpler than the real game, which simulates every FUEL-FUEL contact.
- **Shots and passes:** timed flights with a hit chance instead of full ballistics. The hit chance per robot and speed is measured in the full game by `tools/nn/shoot-test.mjs` (saved in `tools/nn/shoot-calib.json`). Turret robots score nearly every shot even at full speed; robots that aim with the chassis (2910, 1678) drop to about 60–70% at full speed. Scored FUEL goes through the HUB and comes back out the exit opening into the NEUTRAL ZONE.
- **Match rules:** the real ones: AUTO, the gap, the TELEOP shifts with the active-HUB rules, the 3 s scoring grace, and human players throwing from the CHUTE. Fouls, the TOWER and BUMP slopes aren't modeled.
- **Domain randomization:** each robot's speed, acceleration, intake and accuracy, and the carpet's rolling resistance, vary a little from match to match. That way it learns habits that still work when the real game differs a bit. `--no-randomize` turns this off.

**Same network:** the observation is built exactly like the real game's. All 482 numbers match real-game snapshots in 1v1 and 3v3; the only difference is the score when fouls happened. The controls are the same too. So `js/nn/driver.json` from the GPU trainer drives in the real game as is.

**Opponents:**
- **To start:** scripted bots (80%, some of them defending) and nobody (20%). The scripted bots fill their hoppers before a trip and head in with less only when time runs short: at the last moment they can still empty the hopper before their HUB turns off, or in time to be staged when it turns on. (They used to head in with a few FUEL whenever their HUB was active; filling up more than doubled their score, from about 150 to 350–380 points per alliance in 1v1.)
- **Self-play:** once it beats the bots 60% of the time, it switches to:
  - 35% of matches against itself, with both alliances learning;
  - 35% against older versions of itself (a new one is saved every 50 updates; it keeps the last 16);
  - 25% against the bots;
  - 5% alone.
- **Older versions it loses to come up more often** (prioritized self-play). It keeps a win rate against each one and picks the ones it struggles with. Every 25 updates the console lists them as `v<version> <its win rate>/<share of those matches>`. `--no-pfsp` plays them all equally.

**Team critic:** the value network (the critic, which judges how well things are going during training) sees the robot's own view and both teammates' views. It can judge the alliance as a whole, so credit for teamwork lands where it belongs. Only the driving network goes into the game; it still sees just its own view.

**Winning, not just points:** while it learns the game, the reward is the points margin. Once self-play is on, the reward shifts over 50M decisions (`--win-ramp`) toward winning:
- a squashed margin, so closing a 10-point gap in a close match counts far more than adding 10 to a blowout;
- a bonus for winning, or a penalty for losing, at the final buzzer.

The console shows the current `win-weight` (0 = points only, 1 = mostly winning). `--win-weight 1` sets it straight away. As the win weight rises, it also looks further ahead: `gamma` goes from 0.995 to 0.998, which is about 20 s to 50 s of match time.

**Real-game scoreboard:** while the GPU trains, the CPU has little to do. So the trainer runs 2 full-game matches at a time there, at low priority: the latest network against the Scorer, Defense and Hybrid AIs at Champs skill, 1v1 and 3v3, with every robot on its alliance driven by the network. The dashboard shows its real-game win rate over time and by opponent, and a table comparing the simulator with the real game: FUEL picked up, shots, how much it turns, and how often it flips its turn direction. A big difference there points to what the simulator gets wrong. A full match takes a minute or two of CPU. `--eval 0` turns this off; `--eval 4` plays more at once.

**The dashboard** (`nn-dashboard.bat`, the page `nn.html`) follows a run as it trains. It opens the run updated most recently (pick another in the Run menu) and says whether it's training right now. The Range and Across controls scope every chart (all of it or the last 24 / 6 / 1 hours; by training hours or decisions), every chart has a Table button, and the settings stick in your browser.
- **Headline numbers:** points per match, win rates against the scripted bots, its older versions and (real game) the Champs AIs, speed, training so far, each with its change over the last hour of training.
- **What's going on:** plain-language notes read from the log: improving or flat, the stage it's in (self-play, win weight, teacher), how it does against its older versions, how well its critic predicts, warnings (stopped, exploration nearly gone, slower than earlier, wasted FUEL, a big gap between the simulator and the real game) and its best and weakest robot.
- **Is it getting better:** points per match (its alliance and the opponents), win rates over time, where its points come from (AUTO / TELEOP), runs side by side (tick runs to compare), win rate by match size and opponent, and its win rate against each older version it keeps.
- **How it plays:** FUEL picked up, shot and passed per match, where it drives (own zone / NEUTRAL ZONE / their zone), FUEL carried, distance, FUEL put into an inactive HUB, and a table by robot (GPU simulator and real game).
- **Real game, learning health and speed:** the full-game record against the Champs AIs, the simulator-vs-real table, critic accuracy, step size, exploration, losses, the win weight and teacher pulls, decisions per second, and where the time goes (playing vs learning).

It reads only what the logs gained since its last look, so a log of several nights stays quick. If the dashboard's port is taken (an older dashboard still running, maybe from another copy of the project), it uses the next free one, and it shows which folder's runs it's reading.

**Live view:** the dashboard shows a grid of the matches the trainer is playing right now, as a bird's-eye view: robots in alliance colors, learning robots outlined, FUEL, HUB lights, score and clock. It shows 4 matches by default; `--live 0` turns it off and `--live 9` shows more, at a small cost in speed.

**Your earlier network carries over.** The observation grew for 3v3: teammates and the 2nd and 3rd opponents were added at the end. When you `--resume` a run trained before that, it's upgraded automatically with zero weights on the new inputs, so it plays exactly as before until it learns to use them. The same goes for the team critic. Older driving recordings still load too.

**How it uses the GPU:**
- Every match has the same array sizes at every step, and no step waits for the CPU. So the trainer records a whole decision once as a **CUDA graph** and replays it: the networks, the physics, the resets and the observations for all 4,096 matches in one go, without Python in between.
- `--compile` also fuses the simulator's math into a few large GPU kernels. The first start with `--compile` takes a few minutes; later starts reuse the cache.
- The rollout is stored in half precision, and only one minibatch at a time is normalized. That uses about half the memory, which leaves room for more matches (`--envs 8192`).
- If the graph can't be recorded on your setup, the trainer says so and trains without it.

**Then fine-tune in the real game.** The two trainers save the same checkpoint format, so `nn-train.bat --resume --level 3` continues the same run (`runs/driver`) in the full game. It plays 1v1 and 3v3 there (`--teams`), with its teammates driven by the network too.

**Learning from the pre-programmed AIs** (imitation, then training on top). Recordings made before the AIs learned to fill their hoppers (October 2026) show them heading in with a few FUEL: delete the `recordings-ai` folder and record them again.
1. `nn-record-ai.bat` records the Champs-level AIs (mostly Scorer, some Hybrid and Defense) playing full matches in the real game, 1v1 and 3v3: what each robot saw and did, every 0.1 s. It uses every CPU thread and saves 1,000,000 decisions to `recordings-ai` (about 15–40 minutes). Running it again adds more, up to `--samples`.
2. `nn-train-from-ai.bat` starts a new network in its own run (`runs\from-ai`), so your current one stays as it is. It first copies the AIs' driving, so it starts out playing like them instead of twitching randomly. Then it trains on the GPU as usual, imitating them a little less as it goes (`--bc-weight 0.5`, fading over `--bc-steps` 300M decisions). Pick `from-ai` on the dashboard to compare the two runs' real-game records.
3. To have your current network learn from them too, add `--bc recordings-ai` to its usual command. It doesn't start over, it just gets pulled toward the AIs' habits while it keeps training. `--bc-pretrain` copies them outright first, which overwrites much of what it learned.

`nn-train.bat --bc recordings-ai` works for the real-game trainer as well.

**All of it at once (overnight):** `nn-overnight.bat` continues `runs\driver` on the GPU (8,192 matches, `--compile`) while 10 CPU threads record the AIs in the background (`--record-ai 10`, into `recordings-ai`, up to `--bc-max` 2,000,000 decisions) and 2 play scoreboard matches. It picks up new recordings every 20 minutes (`--bc-reload`) and keeps imitating them with weight 0.3, fading out over 2 billion decisions (a few hours). Ctrl+C saves; double-click again to continue.

**Continuing a trained network** (double-click):
- `nn-continue-gpu.bat`: resumes `runs\driver` on the GPU with `--compile` and a mix of mostly older versions of itself, itself, and the bots. Add options after it, for example `nn-continue-gpu.bat --envs 8192`.
- `nn-overnight.bat`: the same, plus learning from the pre-programmed AIs recorded in the background (see below).
- `nn-train-pro.bat`: the strongest recipe (see below), in its own run `runs\pro`.
- `nn-train-memory.bat`: a network with attention and memory (see below), in its own run `runs\memory`, learning from `runs\pro` or `runs\driver` first. `nn-train-memory-large.bat`: the large one (`runs\memory-large`).
- `nn-train-cpu.bat`: training on real matches only, no GPU simulator at all: the scripted AI evolves first, then a new network learns from it and goes past it (see below), in its own run `runs\cpu`.
- `nn-train-real.bat`: training on real matches (the full game), starting from your best GPU-trained network (see below).
- `nn-continue-champs.bat`: backs up `runs\driver` to `runs\driver-gpu`, then trains in the full game against the Champs AIs, 1v1 and 3v3. It's slower, but it learns the real physics.

**The strongest recipe** (`nn-train-pro.bat`, its own run `runs\pro`): a bigger network (1024 × 512 instead of 512 × 256) that starts by copying a teacher and then trains past it in self-play.
- If you already have a trained network (`runs\driver`), that's the teacher. The new network copies it first (`--teacher-warmup`, 30 updates), so nothing it learned is lost, then keeps improving with more room to learn. It writes `js/nn/driver.json` like the others.
- Otherwise the teacher is the GPU simulator's scripted robot, so it starts out playing sensibly instead of twitching at random.
- Running it again continues where it left off, teacher included.

**Training on real matches only** (`nn-train-cpu.bat`, its own run `runs\cpu`): for when networks trained in the GPU simulator score far more there than in the real game. Nothing here comes from the simplified simulator, so everything it learns works in the real game. It's slow, so it's built to get the most out of every match, and to keep improving for as long as you let it run:
1. **Generations of the scripted AI** (first time only, an hour or two on 16 threads): `tools/train.mjs` evolves the AI's strategy (its "brain") in 3v3 real matches. Each generation plays variations of it against a league of earlier ones and moves toward the variations that won. Its result goes to `runs\brain.json`; if nothing beat the hand-tuned strategy on held-out matches, that's what it keeps. Delete the file to evolve it again.
2. **A teacher that rides along.** A new attention + memory network starts out by learning from that AI. In every match, a copy of the AI rides along with each robot the network drives, without driving it, and says what it would do right there (`--teacher scorer`). The network learns to do the same in the situations it gets itself into, including its own mistakes, which recordings of the AI's own matches never show. For its first 30 updates it only copies (`--teacher-warmup`); then it also learns by trial and error, and the teacher's pull fades out over 40M decisions (`--teacher-steps`, a day or so), so it can go past the AI.
3. **Judged over the whole match.** `--gamma 0.999`: the value of a decision counts everything that follows over about the next minute and a half (the usual 0.995 counts about the next 15 seconds), so it learns plays that pay off later, like filling up before its HUB turns on. That makes each lesson a little noisier, which more matches make up for.
4. **Then on its own:** the Champs AIs, 1v1 and 3v3 with every robot, and its own older versions, which are the network's generations: each new version plays the ones that still give it trouble.

Starting from scratch here works because of the teacher: it plays like the AI after a few hours, rather than spending weeks learning to drive at all.

**Training on real matches** (`nn-train-real.bat`, its own run `runs\real`): the full game, with its real physics, instead of the simplified GPU simulator. The real game's physics engine (Rapier) runs on the CPU only, so the matches can't move to the GPU: every CPU thread but one plays matches, and the GPU does the learning.
- **Speed:** a full match takes one CPU thread about 40 seconds (1v1) or a minute (3v3), roughly 2.5x real time. (Upgrading the physics engine to Rapier 0.21's SIMD build made matches about a quarter faster. Intake and shooting measure the same as before: `tools/intake-test.mjs` and `tools/nn/shoot-test.mjs` agree within a couple of percent.) Most of a match's CPU time is the physics of the 504 FUEL; it can't be cut further without changing how the game plays. Every robot of the network's ALLIANCE is the network, and it learns from each of them, so a 3v3 match gives three robots' worth of experience. On an 8-core / 16-thread CPU that's very roughly 400–800 decisions a second, a few million an hour: hundreds of times fewer than the GPU simulator, but every one of them real.
- **Start from the GPU simulator.** The first time, it copies your best network trained there (`runs\memory-large`, else `runs\memory`, `runs\pro` or `runs\driver`) into `runs\real`, and carries on from it. Learning the basics from scratch on real matches would take weeks; the GPU simulator teaches them in hours, and the real matches then correct what it got wrong.
- It plays the Champs AIs (Scorer, Defense, Hybrid), 1v1 and 3v3 (one third / two thirds), with every robot, and its own older versions.
- **Bigger networks:** the GPU has time to spare here, so the size of the network is limited by the CPU threads, which run it during the matches: the base attention + memory network adds about 5% to a match, the large one (`nn-train-memory-large.bat`, about 3.1 million weights) about 30%. Train the large one in the GPU simulator first; `nn-train-real.bat` then picks it up.
- Networks with memory learn from each robot's decisions in order: every chunk a worker sends carries the memory it started with, and the trainer replays it and learns from pieces of `--seq-len` (32) decisions.
- `nn-continue-champs.bat` still continues `runs\driver` itself in the full game.

**Attention and memory** (`nn-train-memory.bat`, its own run `runs\memory`; `--arch attn-gru` for a new run): a network built differently from the plain one, for when progress levels off.
- **Attention over the objects on the field.** It reads the same observation, but instead of taking it as one long list of numbers, it treats the other five robots, the 128 cells of the whole-field FUEL map (where each is relative to it, and how much FUEL) and the 8 nearest FUEL as separate objects. A multi-head attention, steered by its own situation (where it is, its load, the clock, the shift), picks out what matters right now: a pile worth the drive, a defender closing in, a teammate already on that pile.
- **Memory.** A GRU carries what it has seen from one decision to the next, so it can tell which way an opponent is heading, whether a defender keeps following it, and what it was in the middle of. Each robot it drives has its own memory, emptied at the start of each match.
- About 820,000 weights (the plain network has about 400,000; the `nn-train-pro.bat` one 1.1 million). It costs roughly three times as much GPU time per decision as the plain network, so it plays fewer matches an hour; `nn-train-memory.bat` runs 4,096 at once. In the game it's fine: about 1.5 ms per robot per decision (six of them use under a tenth of one CPU core).
- It starts by learning from your best trained network as its teacher (`runs\pro`, else `runs\driver`, else the scripted robot), so it doesn't begin from scratch, then trains past it in self-play. The older versions it plays have memory too.
- It trains in both trainers: the GPU simulator, and real matches (`nn-train-real.bat`, below). Learning from recordings (`--bc`) works with the plain network only; use `--teacher` instead.
- `--size large` (or `nn-train-memory-large.bat`, run `runs\memory-large`): about 3.1 million weights and 4x the compute (about 6 ms per robot per decision in the browser; 2,048 matches at once on the GPU).
- It learns from whole stretches of matches (the 32 decisions of each rollout, its memory replayed from where the rollout began), not from single moments.
- `tools/nn/policy-parity.py` checks that the game's JavaScript gives exactly the same answers as PyTorch, memory included.

**Learning from a teacher** (`--teacher`): each decision, the teacher says what it would do in the very situation the network is in, and the network is pulled toward that on top of its own trial and error. This is different from copying recordings (`--bc`): recordings only show the teacher's own matches, so a network that drifts somewhere the teacher never went has nothing to go on. Here it learns from its own mistakes too. The pull fades out over `--teacher-steps` (200M decisions), so it can go past the teacher.
- `--teacher bot`: the GPU simulator's scripted robot.
- `--teacher runs\driver` (a run folder, its `ckpt.pt`, or a policy `.json`, such as a shared network): an earlier network. With a new `--run` and a bigger `--hidden`, this grows a bigger network from a trained one.
- A new teacher starts with `--teacher-warmup` updates of copying only. `--teacher none` stops learning from it.

**How it learns (these are on by default):**
- **The critic sees the whole match.** Besides the three teammates' views, it gets every robot's load, flywheel and readiness, how fast and accurate each robot is this match, who's driving the other alliance, the FUEL in flight (and whether it will score), in the HUBs and in the CHUTES, and the score by period. It never goes into the game, so it may see what the driving network can't. The better it judges a situation, the clearer the lesson from each decision. `--no-priv` turns it off.
- **The critic learns normalized returns** (PopArt). The reward changes scale as the win bonus ramps in, and the critic's targets would change with it; normalizing them keeps its learning steady and keeps its gradients from crowding out the driving network's in their shared gradient clip. `--no-popart` turns it off.
- **Updates stop early** once the network has moved far enough from the one that played the matches (`--target-kl`, 0.02): more passes over the same matches would only overfit them, and they cost time.
- **The older versions it keeps** are the ones that still give it trouble: when the pool is full, a new version replaces the one it beats most easily (of those it has played enough, keeping the 4 newest), not the oldest. So it can't forget how to beat a strategy it once struggled with. `--pool-evict oldest` goes back to dropping the oldest.
- The console shows `critic` (how much of the outcome the critic explains: 1 is all of it, 0 no better than the average) and `epochs` (update passes it made).

Earlier networks carry over: `--resume` adds the critic's new inputs with zero weights, so it judges exactly as before until it learns to use them. `nn-train.bat --resume` (the real-game trainer) still continues a GPU run: it folds the normalization into the critic and drops the inputs it can't fill.

**Options** (`tools/nn/train_gpu.py --help`):

| Option | Default | |
|---|---|---|
| `--envs` | 4096 | matches at once. More means more matches per hour, until the GPU is full. If you get "CUDA out of memory", lower it. |
| `--teams` | 1v1 25%, 2v2 15%, 3v3 60% | match sizes; repeat a size to weight it. `--teams 3` is 3v3 only; `--teams 1 3 3` is one-third 1v1, two-thirds 3v3. |
| `--substeps` | 4 | physics steps per 0.1 s decision. 2 is faster and a bit coarser. |
| `--rollout` | 32 | decisions per match between updates |
| `--robots` | all 11 | robots it learns to drive |
| `--selfplay` | | turn self-play on right away instead of waiting until it beats the bots |
| `--mix A B O I` | 0.05 0.25 0.35 0.35 | during self-play, the share of matches alone / vs the bots / vs older versions / vs itself. `--mix 0 0.1 0.45 0.45` is almost all self-play. |
| `--pool-size` | 16 | older versions kept to play against |
| `--no-pfsp` | | play all older versions equally, instead of the ones it loses to more often |
| `--win-ramp` | 50M | decisions over which the reward shifts to winning once self-play is on |
| `--win-weight` | | fix the win weight (0 to 1) instead |
| `--gamma` | 0.995 → 0.998 | how far ahead it looks; by default it rises with the win weight |
| `--smooth` | 0.005 | cost of changing the drive or turn command between decisions, so it holds a heading instead of twitching back and forth. `--smooth 0` turns it off. |
| `--spin` | 0.003 | cost of turning, so it turns when it needs to rather than all the time |
| `--live` | 4 | matches shown on the dashboard. 0 turns it off. |
| `--eval` | 2 | full-game matches played at a time on the CPU for the real-game scoreboard. 0 turns it off. |
| `--compile` | off | `torch.compile` fuses the simulator into a few GPU kernels. On Windows it needs `.venv\Scripts\pip install triton-windows` first; without it the trainer says so and carries on normally. |
| `--no-graph` | | don't record the decision as a CUDA graph (only to rule it out if something looks wrong) |
| `--no-amp` | | run the critic in full precision instead of bf16 on the tensor cores |
| `--teacher` | | learn from a teacher on its own matches: `bot`, a run folder, its `ckpt.pt`, or a policy `.json` (see above) |
| `--teacher-weight` | 1.0 | how strongly it's pulled toward the teacher |
| `--teacher-steps` | 200M | decisions over which that pull fades out |
| `--teacher-warmup` | 30 | updates at the start of a new teacher where it only copies it |
| `--hidden` | 512 256 | network size for a new run (`nn-train-pro.bat` uses 1024 512) |
| `--arch` | mlp | the network of a new run: `mlp` (plain) or `attn-gru` (attention over the objects on the field + memory) |
| `--no-priv` | | the critic sees only the teammates' views, not the whole match |
| `--no-popart` | | the critic learns plain returns |
| `--target-kl` | 0.02 | stop the update passes early once the network has moved this far (0: always all of them) |
| `--pool-evict` | easiest | which older version a new one replaces: the one it beats most easily, or the `oldest` |

The console prints decisions per second and roughly how many matches per hour that is. On this project's 4-thread cloud CPU, with no GPU, it runs about 1,000–2,500 robot decisions/s with a few dozen matches; the full game manages about 20–50. On an RTX 3070, before the CUDA graph, it ran about 45,000–50,000 decisions/s (about 30,000 matches an hour).

## Setup (Windows)
1. Install **Node.js LTS** (https://nodejs.org) and **Python 3.11+** (https://python.org). In the Python installer, tick "Add python.exe to PATH".
2. Update your **NVIDIA driver** (GeForce Experience or nvidia.com).
3. Double-click **`nn-setup.bat`** in the repo folder. It installs the Node packages and creates a Python environment (`.venv`) with PyTorch for CUDA. Then it prints whether it found your GPU and how many workers it will use.

On macOS or Linux, run the same steps by hand:
```
npm install
python3 -m venv .venv && .venv/bin/pip install numpy torch
.venv/bin/python tools/nn/train.py
```

## Training
| Do this | How |
|---|---|
| Start training | `nn-train.bat` |
| Stop | **Ctrl+C**. It saves `runs/driver/ckpt.pt` and the current network, then exits. Press Ctrl+C twice to quit immediately. |
| Continue later | `nn-train.bat --resume` |
| Watch progress | `nn-dashboard.bat` opens the training dashboard (see below) |
| Watch it play | In the game menu set **Your robot driven by → Neural net (watch)**, or **Opponent → Neural net** to play against it |

While training runs, the newest network is written to `js/nn/driver.json` after every update. The game reloads it after each match, so you can play against it as it learns. Keep the file you like: it's the one the game ships with, the same way `js/trainedBrain.js` is for the scripted AI.

### Learn from your driving first (recommended)
1. In the game, play full matches yourself. Every finished match you drive is recorded for the network: what it would have seen, and what you did, 10 times a second. AUTO is recorded too, as your auto routine drove it.
2. Open **AI TUNING → Download my driving for the neural net** and save the file into a `recordings` folder in the repo.
3. Run `nn-train.bat --bc recordings`. It first learns to copy you, using the GPU, which takes seconds. Then it keeps practicing on its own, and keeps imitating you a little for the first 10 million decisions.
4. To see only the clone of your driving: `nn-train.bat --bc recordings --bc-only`, then pick Neural net in the game.

More matches give a better clone; 10 or more is a good start. Play the way you want it to play.

### Train across chassis with FRSim replays

The live FRSim replays contain scores, clock updates, and game state. Use
`replay_profile.py` to fit scoring pace from their FUEL events and from the
repository's solo scoring CSVs. It holds out whole matches, deduplicates replay
files, and reports solo, 1v1, 2v1, and 2v2 scores by format. The profile gives
extra weight to simulator demonstrations around the windows when players score.
The Scorer demonstration recorder supplies the actual movement and button labels.

From the repository root in PowerShell, place your exported FRSim replays in
`frsim-replays` and choose an unused run name. Set `$base` to your best MLP
policy export.

```powershell
$py = '.\.venv\Scripts\python.exe'
$base = 'runs/4414-real/policy/current.json'
$run = 'frsim-all-robots'
$demos = 'recordings-ai-scorer-all'
$profile = "runs/$run/replay-profile.json"

& $py tools/nn/replay_profile.py --replays frsim-replays --solo-csv expert-replay-data --out $profile
node --import ./tools/node-env.mjs tools/nn/record-ai.mjs --strategy scorer --robots all --teams '1,2,3' --matches-per-robot 2 --workers 12 --out $demos
& $py tools/nn/train.py --run $run --init-policy $base --bc $demos --replay-profile $profile --bc-only --bc-epochs 15 --lr 0.0005 --device cuda --no-publish
```

`--matches-per-robot` makes sure every supported chassis appears at each team
size. `--init-policy` seeds the actor from a policy JSON and starts a fresh
critic and optimizer. The clone is saved in `runs/<run>/policy/current.json`
alongside a resumable `ckpt.pt`.

Train a second clone with uniform demonstration weights as a control. Compare
both clones on held-out matches before choosing whether to use the profile
for the larger run.

For the first million decisions with full physics, start with 12 simulation
workers and use the GPU for learning. After measuring decisions per second,
try 16 workers if they improve throughput on your machine.

```powershell
& $py tools/nn/train.py --run $run --resume --device cuda --workers 12 --robots all --teams 1 1 2 3 --level 3 --teacher scorer --teacher-skill champs --bc $demos --replay-profile $profile --lr 0.0001 --total-steps 1000000 --no-publish
```

The simplified GPU simulator also includes all 17 chassis. Its shooting
calibration includes 6328, 2056, and 7769. On 7769, HUB shots require slowing
to 0.25 m/s or below, as in the full simulator.

Evaluate on held-out setups. For example, 17 rounds with `--robots all` cover
every chassis in 1v1 once per opponent in the current simulator. Inspect each
robot's score differential and FUEL totals in the JSONL before choosing which
policy to continue.

```powershell
node --import ./tools/node-env.mjs tools/nn/eval-paired.mjs --policy-a $base --policy-b "runs/$run/policy/current.json" --robots all --teams 1 --opponents 'scorer,hybrid' --rounds 17 --seed 23001 --out "runs/$run/held-out-23001.jsonl"
```

For transfer, compare against FRSim replays of the same match format. Each
additional chassis needs a simulator configuration and checks that its intake,
shooter, autonomous behavior, and drive limits match FRSim.

### Check transfer to FRSim

In [FRSim REBUILT](https://rebuilt.frsim.com/), open Singleplayer and choose
4414. Use Rules → Free play to record a straight drive from rest at 100% drive
speed. For the scoring test, fill the hopper in the neutral zone, return over a
BUMP, and stop fully inside your alliance zone. In a timed match, wait for your
HUB to turn on before starting a stationary unload. Keep the scoreboard visible
through the last shot. Note the game version and control settings.

A full 4414 hopper pushes its net above the TRENCH clearance. Use a BUMP for
the full-hopper return and save TRENCH routes for loads whose net clears the
arm. Record outbound and loaded return times separately when calibrating trips.

In a recorded FRSim solo AUTO, 4414 drove out under a TRENCH, collected from the
center pile, and returned over a BUMP about six seconds after the start. The
scoreboard added 117 points over roughly 8.5 seconds in the main scoring burst
and showed 119 at the end of the clip. Use this run as a reference for the
return and unload timing.

The FRSim v42.1 robot picker lists about 115 FUEL for 4414 and 100 for 4946.
The local controllers use capacity estimates of 62 and 96, respectively.
The 4414 physical hopper can hold more than its planning estimate. Measure
actual hopper fill and net clearance when comparing the games. The local
controllers read pose, FUEL, and shooter state from our simulator. The
live match runner below uses inputs it can obtain from the FRSim screen.

### Run the trained checkpoint in FRSim v52

On Windows, prepare a fresh **Singleplayer Normal** match with Blue 4414
and no opponent. Choose a normal spawn or any position you can reach in
practice. Use the follow camera used for the captures and maximize it over
the capture area. The default controls use camera-relative driving,
W/A/S/D, J/L, F, Space, O, and the 25%, 50%, and 75% speed keys 1/2/3.
For robot-relative movement settings, add `--drive-frame robot`. The
capture needs Pillow, NumPy, SciPy, and Tesseract. Inference uses Node.

```powershell
python tools/nn/frsim-match.py --screen '0,0,2560,1384' --log runs/frsim-4414-pace-match.jsonl
```

Focus the game and hold F8 once. Arm during the opening countdown to play
AUTO, or while a match is already running. The controller runs through End
Game and reads the scoreboard after play ends. F8 again or loss of game
focus releases its keys. If tracking drops, it can flip the view with V to
reacquire field tags. Robot movement waits for a fresh pose.

The local simulator resolves exported JSON through `js/nn/library.js`.
`NNDriver.update` passes `buildObs` into `Policy.act`, then
`actionToCmd` sets the robot's velocity and mechanism requests. The
live process uses the same observation builder, forward pass, and action
decoder. The default All Robot Model includes a separately trained set
of 4414 output heads. Each inference supplies field X/Z velocity, turn
rate, intake, shoot, and outtake. The keyboard adapter chooses a
direction and speed, routes around known field obstacles, and gates
shooting on the observed scoring window. The model's pass output has no
separate binding in this adapter. Use `--base-policy` to compare the
original heads with the same controls.

The first complete v52 trace scored 202 points with 949 policy decisions.
It spent 44% of driving samples at the 25% speed setting. Several hopper
estimates fell sharply while the robot was still carrying FUEL. The
controller now remembers a high load through those drops and steers toward
a BUMP when a crossing would take a carrying robot into a TRENCH. During a
brief occlusion, a recent high reading also lets the model decide with a
more realistic FUEL estimate. If the robot is already in the opening, it
backs straight out. A light load can still use a clear TRENCH. Clear travel
gets a higher speed setting, and a stalled drive can take a short,
reachable path away from the blockage.
The match log includes the inferred load, selected crossing, and the
reason for any of these changes to the model's requested controls.

The model accepts a v3 observation with 482 values. Field tags supply
position and camera orientation. 4414's rear rail can supply chassis
heading, with a short turn estimate between visible measurements. The
camera also supplies approximate velocity, visible FUEL projected onto
the carpet, and a hopper-fill estimate. Velocity, heading, and hopper
estimates can become unavailable during occlusion. Field rays and nominal
robot properties come from the training simulator. Score and HUB state
come from the game HUD. This mode uses the single-robot roster.

The screen cannot read effective hopper capacity, intake deployment,
hopper deployment, flywheel speed, shooter ready, shot, feeding, or
turret yaw. These use their checkpoint means. The same applies to
unseen FUEL cells, missing nearest FUEL entries, full-zone FUEL totals,
and temporarily unreadable HUD or tracking channels. The log records
the inferred observations and imputation counts with every proposal.

The JSONL starts with the checkpoint path, hash, and version. It includes
the model proposals, executed decisions, actual key down/up events, and
reasons for any fallback or recovery. Its final `match_result` records
whether the match end was seen, how many drive, strafe, turn, intake,
and shoot frames came from the checkpoint, and the final score when confirmed after the
end. `last_confirmed_score` is available when the final display is unreadable.

#### Train and compare the 4414 output heads

`frsim-transfer.mjs` produces demonstrations from Tactical Hybrid in the
project simulator. Its partial observations include modeled camera
visibility, missed FUEL detections, and variation in pose and hopper
readings. With `--benchmark --relabel`, it also collects coaching actions
from positions visited by the learner. `train-frsim-transfer.py` fits new
movement and button heads over the original frozen hidden layers and
validates on separate matches. The resulting heads include the hash of
the checkpoint they require.

```powershell
node --import ./tools/node-env.mjs tools/nn/frsim-transfer.mjs --seed 61001 --start leftBump --out runs/61001.bin
node --import ./tools/node-env.mjs tools/nn/frsim-transfer.mjs --seed 61101 --start hub --out runs/61101.bin
python tools/nn/train-frsim-transfer.py --train runs/61001.bin --validation runs/61101.bin --blend 0.6 --out runs/4414-heads.json
node --import ./tools/node-env.mjs tools/nn/frsim-transfer.mjs --benchmark --seed 61401 --start hub --adapter runs/4414-heads.json
```

The bundled adapter was fit on 24,978 observations from 12 demonstrations
and six learner rollouts. Use fresh runs for comparisons after tuning.
The benchmark runs the complete physics match with the live vision
observation builder and keyboard command adapter. It reports project
simulator scores. The Windows launcher records the actual FRSim scores.

Use `--drive legacy` for the keyboard controller used in the first live
match, `--drive pace` for the current controller, and `--drive analog` to
test unquantized translation with the current planner in the project
simulator. All three take the same checkpoint and adapter. Add
`--hopper-occlusion` to test intermittent false-empty readings when the
hopper is loaded. `commanded_still_s` measures time sampled below 0.25 m/s
while the controller requests more than 0.65 m/s. `loaded_trench_s`
measures time in a TRENCH opening while holding at least 65% of the
simulated capacity.

On held-out seeds 61801 (Right Trench with hopper occlusion) and 61802
(Left Bump), the previous keyboard controller scored 224 and 278.
The current keyboard controller scored 243 and 289 and reduced mean
commanded-still time from 14.05 to 10.15 seconds. Ideal analog
translation scored 196 and 234. Mean AUTO FUEL was 51 with the
previous controller and 32 with the current keyboard controller.
Both scenarios were full solo matches and all six runs had zero fouls.

The bundled heads won all six paired practice benchmarks on fresh seeds
61401–61406. The original heads averaged 149 match points and 32 AUTO
FUEL. The trained heads averaged 281 match points and 46 AUTO FUEL.
The starts included Hub, Right Trench, Left Bump, and three other field
poses with different headings.

#### Replay-informed 4414 solo planning

The archived solo Blue 4414 replay scored 155 AUTO FUEL and 53 during
Transition. In Shift 2 and Shift 4, 37 of its 38 pose samples were deep
enough in its alliance zone to support scoring. The replay records poses
and scoring events. The fitted profile uses the first sweep, the typical
depth of the scoring loop, and the rate of sustained scoring bursts.

In AUTO and Transition, the planner compares the FUEL a return could score
with the FUEL an extra sweep could collect and deliver. Late in AUTO it
can also account for the next scoring window. During later active shifts,
it looks for FUEL it can sweep inside the alliance zone while the turret
shoots. It routes a carrying robot over a BUMP when it needs more
clearance. The live log includes the chosen `solo_plan`, its estimates,
the checkpoint proposal, and the executed inputs. The final summary
counts actions from the checkpoint and the solo planner.

Use this mode in a Blue 4414 solo practice match and arm once with F8.

```powershell
python tools/nn/frsim-match.py --screen '0,0,2560,1384' --solo-plan --log runs/frsim-4414-solo-match.jsonl
```

Refit the profile from the repository's replay extracts and compare the
planner with the same start, seed, checkpoint, and adapter.

```powershell
python tools/nn/fit-frsim-solo.py --out tools/nn/frsim-4414-solo-profile.json
node --import ./tools/node-env.mjs tools/nn/frsim-transfer.mjs --benchmark --seed 62171 --start rightTrench --hopper-occlusion --adapter tools/nn/frsim-4414-transfer-heads.json
node --import ./tools/node-env.mjs tools/nn/frsim-transfer.mjs --benchmark --seed 62171 --start rightTrench --hopper-occlusion --adapter tools/nn/frsim-4414-transfer-heads.json --solo-plan
```

`fuel_by_phase` records the gameplay phase in which the FUEL scored, so
FUEL launched just before a cutoff can appear in the following phase.

The four held-out pairs on seeds 62171–62174 used Right Trench, Left Trench,
Left Bump, and an off-center midfield pose. The planner raised mean match
points from 247.0 to 327.3, AUTO FUEL from 40.0 to 80.0, and
Transition FUEL from 17.3 to 22.8. All four pairs improved in total score
and every run had zero fouls. These are project simulator matches.

#### 4414 solo stockpiling experiment

Two official solo 4414 replays scored 1,282 and 1,266 in Normal mode.
They record 20 seconds of AUTO and 140 seconds of Teleop. The replay
headers identify the robot and replay format and omit the FRSim build.
Both players gathered FUEL in the neutral zone and sent it home during
the inactive shifts. The replay with 1,282 points records 226 passes in
Shift 1 and 214 in Shift 3. The other records 188 and 200. Both then
scored more than 290 FUEL in each of the two active shifts.

`--solo-feed` tries that approach with the saved checkpoint. It looks
for a clear lane to feed FUEL home, budgets time for the loaded return,
and collects inside the alliance zone while scoring. The JSONL records
checkpoint proposals, chosen plans, actual key events, separate feed
and score requests, and the scoreboard readback.

Use this mode in a private Blue 4414 solo practice match with Space bound
to Score, where pressing it outside the alliance zone feeds FUEL home.
Arm once with F8. You can add `--game-build` with the version displayed in
the FRSim menu.

```powershell
python tools/nn/frsim-match.py --screen '0,0,2560,1384' --solo-feed --log runs/frsim-4414-feed-match.jsonl
```

Evaluate both modes from the same starting pose and seed in the project
simulator.

```powershell
node --import ./tools/node-env.mjs tools/nn/frsim-transfer.mjs --benchmark --seed 63421 --start rightTrench --hopper-occlusion --adapter tools/nn/frsim-4414-transfer-heads.json --solo-plan
node --import ./tools/node-env.mjs tools/nn/frsim-transfer.mjs --benchmark --seed 63421 --start rightTrench --hopper-occlusion --adapter tools/nn/frsim-4414-transfer-heads.json --solo-feed
```

The six comparison starts used seeds 63421–63426. After the right
trench with hopper occlusion, they used left trench, left bump with
hopper occlusion, hub, right bump with `--pose=-1.33,1.92,1.26`, and
left bump. Both modes used the bundled transfer heads.

| Project simulator result | Solo plan | Solo feed |
| --- | ---: | ---: |
| Mean match points | 364.0 | 380.8 |
| Mean AUTO FUEL | 80.0 | 84.3 |
| Mean Transition FUEL | 41.0 | 38.7 |
| Mean FUEL passed | 0.0 | 186.2 |
| Fouls across six matches | 0 | 0 |

Solo feed won two of the six comparisons. The official FRSim client on
Windows still needs a fresh match to measure live scoring.

The replay importer fits the first sweep and return timing for the
stockpiling profile. It can also export examples for the same observation
builder used on Windows. Motion targets come from recorded pose and
velocity. Mechanism labels are estimates from hopper and feed counters
and score credits, with an estimated ball flight delay.

```powershell
node --import ./tools/node-env.mjs tools/nn/frsim-replay-learn.mjs --replay official-4414-1282.frcreplay --profile runs/4414-feed-profile.json --out runs/replay-1282.bin
node --import ./tools/node-env.mjs tools/nn/frsim-replay-learn.mjs --replay official-4414-1266.frcreplay --out runs/replay-1266.bin
python tools/nn/train-frsim-transfer.py --prior-adapter tools/nn/frsim-4414-transfer-heads.json --train runs/replay-1282.bin --validation runs/replay-1266.bin --penalty 18 --blend 0.5 --out runs/4414-replay-heads.json
```

Each replay generates four views per sampled position. Keep all views
from a replay together when splitting training and validation. Use
`--adapter runs/4414-replay-heads.json` to try fitted heads in a paired
benchmark.

The saved trial heads combine 24,978 simulator examples with 424 examples
from the 1,282-point replay at 14 times the example weight. The fitter
uses the bundled transfer heads as its prior, a penalty of 18, and a
blend of 0.5. On 424 examples from the separate 1,266-point replay, F1
against inferred mechanisms went from 0.88 to 0.93 for shooting and
from 0.08 to 0.49 for passing. With solo feed on the same six simulator
starts, the trial averaged 355.2 points, 79.0 AUTO FUEL, and 43.7
Transition FUEL with zero fouls. Use
`--adapter tools/nn/frsim-4414-replay-heads.json` to reproduce that arm.
The standard solo feed launch uses the bundled transfer heads.

#### Solo feed control and shift timing

The Windows solo feed controller continues the opening sweep after
clearing its crossing. It lines up before a BUMP, drives straight over
it, and can back up along the lane if it stops making forward progress.
Home scoring sweeps keep the robot in its scoring zone and can steer
away from a blockage while holding Score. The plan can approach FUEL
under the TOWER from outside its footprint.

During inactive shifts, the robot uses clear feed lanes and steers a
loaded robot away from the center line before passing. It can drive
faster between piles and slow while it rotates the intake toward nearby
FUEL. Hopper fullness comes from the live image estimate.

The HUB planner estimates ball flight time so the trigger can open
before activation and stay down briefly after closing. It checks the
observed clock and HUB lights, and only uses these shots from the
scoring zone. The log records `shot_before_open` and
`shot_after_close`. During camera recovery, the launcher tries V
sooner and resumes movement when it has a fresh field pose.

The live match log from commit `a4ebe12` last confirmed 381 points.
Replay of its 902 policy inputs found 79 BUMP overrides during home
scoring sweeps. Replaying those inputs through this update produced
zero such overrides. The same replay exercised three lead and ten
grace decisions. This playback compares controls for identical
observations. Closed-loop scores are measured in the benchmarks below.

The six pairs on seeds 64321–64326 compared the previous and updated
`--solo-feed` with the same checkpoint and transfer heads. The starts
were right trench with hopper occlusion, left trench, left bump with
hopper occlusion, hub, right bump with `--pose=-1.33,1.92,1.26`, and
right trench with hopper occlusion and `--pose=-3.512,-3.500,-1.0`.

| Project simulator result | Previous solo feed | Updated solo feed |
| --- | ---: | ---: |
| Mean match points | 340.7 | 389.2 |
| Mean AUTO FUEL | 91.7 | 91.5 |
| Mean Transition FUEL | 24.0 | 46.3 |
| Mean FUEL passed | 173.0 | 262.0 |
| Mean seconds commanding drive while nearly stationary | 9.5 | 9.4 |
| Fouls across six matches | 0 | 0 |

The updated controller scored higher in every pair. A new Windows
match will measure the live effect.

#### 4414 recovery and live FUEL verification

The first completed live run last confirmed **381** Blue points from
`a4ebe12`. The next run confirmed **262** final Blue points from
`bf6a1d4`. Both logs recorded the HUD total. They lack a final score
breakdown that confirms how many of those points were FUEL.

The 262-point run reversed on the BUMP before reaching the second AUTO
pickup. It later held Score at a fixed location for about 40 seconds
without further credit while the hopper image stayed bright. The
updated planner finishes the crossing before deciding to return,
collects a reserve before the inactive shift ends, and moves to fresh
FUEL when a parked volley stops producing points. The trained 4414
heads help choose which reachable FUEL patch to approach. The log
records the checkpoint proposal and the plan that the bot executed.

Both official reference runs were Blue 4414 solo Normal matches with
20 seconds of AUTO and 140 seconds of Teleop. Their 1,282 and 1,266
points were all FUEL. They began the later active shift with 78 and
69 FUEL, then earned 335 and 298 FUEL credits during that shift. The
262-point live run saw only 32 additional credits in that shift.
The replay headers omit the FRSim build. The live hopper estimate
also lacks a reliable ball count.

| Paired project-simulator result | Live baseline controller | Previous controller | Recovery controller |
| --- | ---: | ---: | ---: |
| Mean total, ordinary starts | 350.8 | 393.7 | 393.5 |
| Mean Transition FUEL | 30.0 | 61.0 | 38.5 |
| Mean FUEL carried into Shift 4 | 60.7 | 37.8 | 71.8 |
| Mean FUEL passed | 195.5 | 280.2 | 189.8 |
| Mean total with persistent false-full readings | — | 315.3 | 359.0 |
| Mean longest parked shot attempt with an empty hopper in the fault tests | — | 39.6 s | 6.2 s |

The ordinary matches used paired seeds 65101–65106. The fault tests
used 65201–65204 and a hopper reading of 83.3% during the late window
even when the simulated hopper was nearly empty. They also injected
the same reading near the BUMP in late AUTO. Neither the ordinary
comparison nor the fault tests use the official FRSim physics.

A longer second AUTO sweep gained 8.8 Transition FUEL and lost 10.3
total points on average across four development matches. The recovery
controller keeps the shorter sweep. Both live controllers use the
existing all-robot checkpoint and their saved 4414 transfer heads.

```powershell
node --import ./tools/node-env.mjs tools/nn/frsim-transfer.mjs --benchmark --solo-feed --seed 65201 --start rightTrench --pose=-3.512,-3.500,-1.0 --hopper-occlusion --hopper-false-full --adapter tools/nn/frsim-4414-transfer-heads.json
```

#### Shift 4 pickup and return

The first batch finished its `a4ebe12` baseline and lost focus before
the restart. The saved FRSim results screen shows 287 personal FUEL,
291 Blue alliance points, 73 personal Shift 4 FUEL, 86 FUEL fed, and
287 hits from 379 in-zone shots.

At 108.47 seconds from AUTO start, the logged robot was in midfield.
Replaying that observation through `8faa91b` found a reachable lane
with 11 visible FUEL. The `best && early` condition left the checkpoint
driving forward slowly with the intake off. The new planner drives
toward the pile with the intake on, then commits to home after reaching
the pickup or spending up to 2.2 seconds on the sweep. The same trace
continues the pickup at 109.81 seconds and selects the home route by
111.16 seconds. These are decisions on a fixed trace.

On the original path, the first Score input was sent at home at
118.34 seconds, 9.9 seconds after the Shift 4 opening was observed.
Moving intake resumed by 119.67. The next observed score gain was at
123.85, with a 1.84-second-old HUD reading. On the earlier 262-point
trace, a full-looking hopper kept the robot parked after its last gain
at 122.41 seconds. The `8faa91b` recovery already changes that action
to moving intake at 125.24 on the same observations.

Five project-simulator Shift 4 starts with field positions from the
log and simulated initial loads took 29.1 versus 19.2 seconds to the
first credited robot shot. Mean robot Shift 4 FUEL rose from 11.0 to
14.8. Mean robot FUEL through End Game went from 35.8 to 33.2. The six
ordinary paired matches at seeds 65101–65106 reproduced the previous
393.5 average and all started Shift 4 in their alliance zone. Live
validation measures whether the earlier returns improve FUEL over the
full match.

#### End Game refill

The completed live pair recorded 345 Blue points from `8faa91b` and
371 from `5e55b13`. Both robots were home at the Shift 4 opening, and
the new Shift 4 return sweep never ran. The baseline results screen
confirmed 339 personal FUEL, including 86 in Shift 4 and 24 in End
Game. The second results capture saw the terminal after the match,
so its 371 points are a HUD total.

In the second run, 143.77 seconds after the first AUTO frame, the
robot was shooting while strafing at 363 points. The observations
showed 13 nearby FUEL detections at home and 53 in neutral. The updated
planner chose a reachable 13-detection pickup across the BUMP on the
same frame. The two top 4414 replays also left once nearly empty in
End Game and returned on their last trips with 106 and 108 FUEL.

The new planner keeps one time-budgeted refill for End Game. It
requires low hopper readings, stalled scoring with a recent HUD read,
and a viable pickup with time to return and shoot. It uses a BUMP
route and resumes the normal scoring policy in the alliance zone.

Eleven short project-simulator starts at sparse late positions from
the two live logs used seeds 66401–66411 and initial loads of 0–14.
Mean robot FUEL rose from 2.1 to 6.5, with no fouls. The six ordinary
paired matches at seeds 65101–65106 and two false-full regressions at
65201–65202 reproduced their previous scores. The new refill was
unneeded on those full-match trajectories.

#### End Game rotation and scoring reward

The next live batch completed its baseline with 431 robot FUEL and
36 in End Game. It held Score for about 30 seconds in End Game. The
candidate lost focus before its first AUTO observation, so the
refill's live result is pending.

The rail tracker lost chassis heading in 22 of 28 logged End Game
decision frames on the completed run. The controller now estimates
the angle from its last usable visual heading and the actual time
it held J and L. It uses this estimate only to turn the intake
toward nearby visible FUEL when its hopper reads low on tracked
home carpet in End Game. The estimate expires after 22 seconds
or 0.92 cumulative seconds of turn input since its anchor.
The collector keeps its target while aiming the intake.
With 5 seconds left on the recorded run, the robot approached a
wall pickup with nine detections. Replaying that pickup changed
its empty turn request to a right turn.

The full training pipeline already rewards score margin and wins.
The FRSim transfer benchmark now has a separate solo reward for
comparing controller settings. It adds one per credited robot FUEL
and deducts 0.6 per second after 2.5 seconds of active Teleop with
neither a credited shot nor a pickup. It also deducts foul points
given away. Use `--active-idle-cost` to adjust the time penalty.

The first search compared turn limits of 0, 0.55, 0.92 and 1.35
seconds on seeds 67101–67104. Using estimated heading throughout
the planner scored 7.25 fewer robot FUEL on the next four seeds.
Restricting the estimate to nearby intake turns gained 4.25 FUEL
and about 5.6 reward on the same four regression cases. On four
fresh dropout tests at seeds 67301–67304, the revised controller
improved End Game FUEL in three of four matches. The mean rose
from 23.50 to 24.25, and the mean active time without progress
fell from 14.62 to 11.62 seconds. These are project-simulator
results. This tuning changes the controller over the trained
checkpoint.

#### Tracking through the HUB net

The next live pair scored 393 personal FUEL and 403 total on its
baseline. During the candidate's first off-shift, the bot released
its drive keys at capture 47.98 seconds after it lost the field tags.
Neither camera direction restored a pose. The foreground changed at
126.29 seconds, by which time the last Blue HUD read was 126 points.
The candidate never reached the End Game test and had no final result.

When the tags are obscured around midfield, the tracker can use the
white center line and both far trench arms in the current frame. The
two landmarks constrain the field coordinates and confirm which way
the camera faces. A recovery that cannot follow the previous pose
continuously requires two consistent frames. The saved checkpoint
and pickup and scoring controller are the same in both runs of this
pair. The baseline at `53c89c2` uses the original tag tracker.

Prepare Blue 4414 in Singleplayer Normal and arm once with F8. If
focus is lost, the driver releases the keys immediately. The batch
can retry that match once from a fresh start after the original game
window regains focus. Other windows receive no gameplay inputs.

```powershell
python tools/nn/frsim-match.py --screen '0,0,2560,1384' --solo-feed --compare-baseline --rounds 1 --target-fuel 1000 --log runs/frsim-4414-net-recovery.jsonl
```

The single log includes time without a pose, time localized from
the field markings, and one frame if a tracking outage persists.
It also includes Shift 4 and End Game timing, turn key time,
refill actions, and the FUEL breakdown.
The capture holds onto verified results frames during the post-match
readback. The results distinguish
personal FUEL, alliance FUEL, and alliance total. A candidate with
1,000 confirmed personal FUEL qualifies for five fresh matches.
At least four of those five need at least 1,000 personal FUEL to
verify the milestone.

#### Intake heading and off-shift collection

The live net-recovery pair completed at 396 and 422 HUD points.
The baseline results screen confirmed 388 personal FUEL and 100
FUEL fed. The candidate's final personal breakdown was unavailable.
The two comparable 4414 replays fed 388 and 440 FUEL in the same
off-shift windows. At capture 56.737 in the candidate run, the intake
heading was estimated at about 109 degrees from a nearby pickup.
The planner used the direction of its original approach and executed
a strafe with zero turn. The revised planner uses the visible pile
to turn back toward it before driving through it.

Live vision can use either the green or violet rear indicator. It
updates hidden heading with actual J/L hold times. On 29 pairs of
rear-rail readings from the live log, a 2.0 rad/s key rate reduced
median prediction error from 37.0 to 14.9 degrees compared with 4.8
rad/s applied to the same hold times. The pass guard uses that
keyboard rate and checks measured rotation and lane clearance.
Dense piles can select a longer intake-width path. A loaded return
can push a strip straight home when the robot is already aligned
with the BUMP. In a short test with 80 loaded and 21 loose FUEL,
the new controller moved 21 loose FUEL home compared with 14.

Replay export checks the recorded yaw axis against pickup intervals.
The two top solo replays needed a half-turn to express the intake
heading. Training corrected heads improved agreement with inferred
replay actions but lowered match scores in the four development
simulations, so the live test uses the existing v5805 transfer heads.

Mean results from six paired project-simulator matches
with seeds 68101–68106 and the same robot starts

| Measure | `b76b0b5` | Intake update |
| --- | ---: | ---: |
| Personal FUEL | 392.3 | 392.8 |
| FUEL passed | 179.7 | 233.8 |
| FUEL intaked | 639.5 | 701.2 |
| Shift 2 personal FUEL | 133.0 | 112.7 |
| End Game personal FUEL | 18.5 | 31.8 |

The next live pair starts with `b76b0b5` and records the score,
FUEL fed, and off-shift timing. Keep FRSim focused through the results
readback for both runs. Use the same Blue 4414 Singleplayer Normal
start and arm once with F8.

```powershell
python tools/nn/frsim-match.py --screen '0,0,2560,1384' --solo-feed --compare-baseline --rounds 1 --target-fuel 1000 --log runs/frsim-4414-intake-alignment.jsonl
```

#### Midfield refills in late scoring windows

In the intake-alignment live pair, `b76b0b5` finished at 422 Blue
points and `21f3803` finished at 309. The candidate's results screen
confirmed 291 personal FUEL, 25 of it in End Game, and 159 FUEL fed.
Both matches logged zero `push_fuel_home` commands. At capture 167.621 s,
with 0:12 on the clock and an empty hopper reading, the candidate chose
an estimated eight-FUEL home sweep with 82 FUEL detections beyond the
Blue alliance line. In the supplied 1,119-point solo run, a Blue 4414
made repeated midfield trips around 0:35, 0:21, and 0:09. Its HUD went
from 841 at 0:29 to 1,119 at the finish. The clip shows the same match
length and only supplies the HUD total. The build and personal FUEL
breakdown are unavailable from the clip.

The earlier live controller and v5805 checkpoint and transfer heads
are the starting point for the refill change. In Shift 4 and End Game,
when the hopper reads low and the scoreboard shows a scoring lull,
the planner compares visible pickups against time to make the round
trip and score. It looks toward midfield if the camera faces home and
there is little local supply. With a known heading, it turns the intake
toward its chosen pile before contact. It takes a BUMP on the loaded return.
Fresh low-hopper readings and time for another scoring burst allow a repeat trip.

In a project-simulator reconstruction starting around 0:35 with FUEL
positions from the live observations, the earlier controller scored 0
personal FUEL from that start and the updated controller scored 18.
The 0:19 reconstruction remained scoreless with both controllers.
Braking to turn on off-shift pickups increased collection from 24 to 31
FUEL in one reconstructed pile. Across four paired development seeds,
it lowered average personal FUEL from 392.5 to 377.8. Giving homeward
sweeps preference lowered the average to 368.0. Off-shift feeding in
the release uses the earlier controller.

Paired solo project-simulator matches with seeds 68101–68106 used the
same starts, alternating hopper occlusion, and End Game heading dropout.

| Mean per match | `b76b0b5` | Midfield refills |
| --- | ---: | ---: |
| Personal FUEL | 392.3 | 404.5 |
| Shift 4 personal FUEL | 121.2 | 122.7 |
| End Game personal FUEL | 18.5 | 29.2 |
| FUEL passed | 179.7 | 179.7 |

With six fresh seeds, 68201–68206, mean personal FUEL rose from 374.5
to 382.5. Mean End Game FUEL rose from 16.3 to 26.7. Across both sets the
candidate scored higher in eleven pairs and tied one. On the original
observation trace at capture 154.764 s with 0:25 left, the updated planner
requested the midfield camera where the baseline looked for home FUEL.
The trace retained the camera frames from the original run. The separate
project-simulator reconstruction exercised the camera request and subsequent drive.

Run the FRSim pair from the same Blue 4414 Singleplayer Normal start
with FRSim in focus. Arm once with F8. The report records the final
FUEL breakdown, Shift 4 and End Game timing, midfield refill actions,
camera flips, and passes. It starts five fresh verification matches if
the candidate reaches 1,000 personal FUEL.

```powershell
python tools/nn/frsim-match.py --screen '0,0,2560,1384' --solo-feed --compare-baseline --rounds 1 --target-fuel 1000 --log runs/frsim-4414-midfield-cycles.jsonl
```

#### Experimental full-match expert route

Two completed solo 4414 replays in the 160-second Normal match format
recorded 1,251 and 1,271 personal FUEL. Their final HUD totals were
1,266 and 1,282. Both players entered Shift 2 and Shift 4 with roughly
280 loose FUEL already on Blue carpet and a loaded hopper. They used the
TRENCH while light, collected through midfield while feeding on closed
shifts, and used a BUMP on loaded returns. The FRSim v57 selector lists
4414 at 14.1 ft/s, 14 FUEL/s, and about 115 FUEL of capacity.

`--expert-cycles` tracks the observed six-sample-per-second route from
the 1,266-point replay. It corrects movement using the current pose and
field clock, smooths heading with measured turn rate, and keeps the
v5805 model active for motion adjustments and recovery. Scoring uses
the observed HUB state. The route uses the demonstrated feed windows
and stops feeding in time to return with a load. A missed route can
rejoin through clear space, with the carry-aware planner available for
recovery. The demonstrated start is at the Blue right TRENCH, about
`x=-3.74`, `z=+3.41`, with the intake facing midfield. Other starts
use the carry-aware planner. The two sides of the field place the
TOWER and DEPOT asymmetrically, which makes mirroring the entire route
unreliable.

In the initial three paired project-simulator matches from the supported
side, mean personal FUEL rose from 409.7 to 611.3. The scores were
334 → 567, 426 → 680, and 469 → 587. All three candidates gave zero
foul points. Five fresh pairs with seeds 68491–68495 scored
422.2 → 596.6 mean personal FUEL. The expert controller won every
pair, with paired personal FUEL gains of 151, 176, 176, 212, and 157.
Mean FUEL passed rose from 182.2 to 240.0 and mean End Game personal
FUEL rose from 70.0 to 131.4. These runs used the project geometry and
physics. The cloud FRSim v57 practice match failed to open its WebGL
renderer, so live qualification remains pending.

At the supported AUTO start, one missing hopper reading could send 4414
back out of the TRENCH. In seed 68631 it reversed on the first two
frames and had collected one FUEL by 3 seconds. It now holds the sticks
and triggers neutral for up to 0.65 seconds at that start while it waits
for clearance. A visible load still uses the loaded-TRENCH response.
The same seed recovered from 18 to 91 AUTO FUEL and from 462 to 585
personal FUEL. Seed 68633 recovered from 16 to 103 AUTO FUEL and from
422 to 590 personal FUEL.

Five further paired project-simulator starts used the same pose,
checkpoint, and controller settings. The even seeds included hopper
occlusion. All ten matches incurred zero fouls.

| Seed | Previous AUTO FUEL | Current AUTO FUEL | Previous personal FUEL | Current personal FUEL |
| --- | ---: | ---: | ---: | ---: |
| 68711 | 110 | 110 | 557 | 557 |
| 68712 | 24 | 90 | 512 | 582 |
| 68713 | 104 | 104 | 517 | 517 |
| 68714 | 114 | 114 | 608 | 608 |
| 68715 | 110 | 110 | 583 | 583 |
| Mean | 92.4 | 105.6 | 555.4 | 569.4 |

The alternate off-shift route delivered more passes but incurred two
fouls in its five held-out runs. The three earlier End Game route
variants lost personal FUEL in both trial starts. The current version
uses the original scoring and feeding route.

The Windows mode uses an Xbox 360 virtual device from `vgamepad`.
Install the package and its Windows device support using the
[vgamepad instructions](https://github.com/yannbouteiller/vgamepad).
Select the virtual controller in FRSim if another controller is active.
Use the default sticks and trigger bindings, the camera-relative drive
frame, and the same Blue 4414 right-TRENCH start for the pair. Arm F8
once and keep the game focused through the results readback. Focus loss,
stale capture, and the input timeout neutralize both sticks and triggers.
The expert comparison uses commit `fbcf164` as the baseline and the same
virtual Xbox controller for both runs. The report captures both FUEL
breakdowns, AUTO and Shift 4 timing, and the executed controller
signals. A match at 1,000 personal FUEL triggers the five-match
verification automatically.

```powershell
python tools/nn/frsim-match.py --screen '0,0,2560,1384' --solo-feed --expert-cycles --compare-baseline --rounds 1 --target-fuel 1000 --log runs/frsim-4414-opening-pair.jsonl
```

For a paired offline check, run these from the project root with the same
seed and pose. Add `--hopper-occlusion` to both commands for a vision
stress case.

```powershell
node --import ./tools/node-env.mjs tools/nn/frsim-transfer.mjs --benchmark --solo-feed --seed 68491 --start rightTrench --pose=-3.7415,3.414,.2803 --adapter tools/nn/frsim-4414-transfer-heads.json --drive pace
node --import ./tools/node-env.mjs tools/nn/frsim-transfer.mjs --benchmark --solo-feed --seed 68491 --start rightTrench --pose=-3.7415,3.414,.2803 --adapter tools/nn/frsim-4414-transfer-heads.json --drive analog --expert-cycles
```

### Run the driver in the project simulator

To run a trained checkpoint through a full match, start this repository's
browser game with `python serve.py --open`. Restart the local server if it
was already running when you updated. In **1 v 1 → More options**, set
**Your robot driven by** to **Neural net (watch)**. Set **Neural net** to the
entry for the local run you trained. The menu lists each run that has
`runs/<name>/policy/current.json`. Start a match and the checkpoint drives
AUTO and TELEOP using the game's pose, hopper, FUEL, and robot observations.

For a stronger baseline, choose **Tactical Hybrid (watch)** in the same
menu, **Champs** for **Its AI skill**, and **Best for this robot** for the AUTO
routine. The tactical controller shuttles FUEL into its zone early in an
inactive shift, then leaves time to collect its next load and get home. It
defends a nearby loaded opponent when it has a reserve and time to return.
It also uses wall recovery. Compare it with Scorer on paired seeds and
opponents.

For a solo run, choose 4414 in **Practice**, then select **Tactical Hybrid
(watch)**, **Champs**, and **Best for this robot**. The solo and 1v1 AUTO
takes the outside of the FUEL pile first. After unloading near the crossing,
it chooses a second sweep from the FUEL still on the carpet. It estimates
how much it can shoot before AUTO ends and how much it can carry into Transition.

During Transition, it favors FUEL that it can get home before the HUB closes.
During inactive shifts, it can push a dense strip through a BUMP lane with a
full hopper. It can also bank FUEL in a clear side lane when it has time to
refill and return, including after it has reached home early. It lines up
before taking a low-load TRENCH shortcut and changes lanes when a return stalls.
The shooter estimates flight time to score at reopening and use the scoring
grace after closure.

```powershell
node --import ./tools/node-env.mjs tools/nn/eval-paired.mjs --auto-a best --auto-b best --teleop-a scorer --teleop-b tactical --robots 4414 --teams 1 --opponents 'scorer,hybrid' --rounds 2 --seed 62107 --trace-shifts --out runs/4414-shift-prep.jsonl
```

Use a saved FRSim match to inspect the same checkpoint's decisions on actual
FRSim positions, hopper counts, field FUEL, and HUB states. The replay runner
uses the project's observation builder and produces world-frame velocity,
rotation, and button decisions at each recorded keyframe. The
`tactical_role` field records the tactical controller's role choice from
the recorded robot positions, hopper loads, and HUB schedule.

### 4414 transfer baseline

**Tactical Hybrid (watch)** uses the scripted AUTO runner and the tactical
TELEOP controller. **Neural net (watch)** resolves a selected JSON checkpoint
through `js/nn/library.js`. `NNDriver` calls `buildObs` and `Policy.act` at
10 Hz. `actionToCmd` sets the chassis velocity, turn rate, intake, shoot,
pass, and outtake in the local game. A scripted AUTO uses `AutoRunner` instead.
An NN slot with an explicit TELEOP strategy hands off to that strategy.

The baseline code is `1f4ccc7d7b7d4c0a4856247bfe3923e69a65a7a6`.
The committed `js/nn/shared/all-robot-model.json` is run `driver`, v5805,
an MLP with 482 observation inputs and SHA-256
`4655f0ae2a9bb1e668ccd5742a32d953e2f53cd7a4b1bfd4d08e88f23f795c56`.
The local Windows training run paths live outside the committed source tree.

Export the same tactical AUTO plan to both arms so they also share the actual
robot start. The evaluator records the seed, alliance, roster, AUTO plan SHA,
policy SHA, point breakdown, margin, and fouls in each pair.

```bash
node --import ./tools/node-env.mjs --input-type=module -e 'import { assignStarts } from "./js/auto.js"; const [{ plan }] = assignStarts([{ robot: "4414", driver: "tactical", auto: "best", start: "rightBump" }]); process.stdout.write(JSON.stringify({ 4414: plan }, null, 2) + "\n");' > runs/frsim-4414-auto-1f4ccc7.json
node --import ./tools/node-env.mjs tools/nn/eval-paired.mjs --auto-a best --auto-b best --auto-plan-a runs/frsim-4414-auto-1f4ccc7.json --auto-plan-b runs/frsim-4414-auto-1f4ccc7.json --teleop-a tactical --teleop-b nn --policy-b js/nn/shared/all-robot-model.json --robots 4414 --teams 1 --opponents scorer,hybrid --rounds 2 --seed 59001 --trace-shifts --out runs/frsim-4414-paired-baseline-exact-1f4ccc7.jsonl
node --import ./tools/node-env.mjs tools/nn/eval-paired.mjs --auto-a best --auto-b best --auto-plan-a runs/frsim-4414-auto-1f4ccc7.json --auto-plan-b runs/frsim-4414-auto-1f4ccc7.json --teleop-a tactical --teleop-b tactical-return --policy-b js/nn/shared/all-robot-model.json --robots 4414 --teams 1 --opponents scorer,hybrid --rounds 2 --seed 91380 --trace-shifts --out runs/frsim-4414-collection-exit-holdout.jsonl
```

The baseline seeds were 59001, 59003, 59007, and 59009. The collection exit
evaluation used separate seeds 91380, 91382, 91386, and 91388. In
`tactical-return` the scripted controller delegates one decision. When it
would keep collecting with a partial load in the neutral zone, the policy
can call for an early return using its predicted velocity toward home. The
existing controller drives and shoots. The `collectionExit` trace records
the proposed and executed decision along with the full network action.

| Evaluation | Controller | Mean score | Mean margin | Wins | Fouls |
|---|---|---:|---:|---:|---:|
| Baseline | Tactical | 601.5 | +82.0 | 4/4 | 0 |
| Baseline | NN TELEOP | 221.5 | −225.8 | 1/4 | 1 |
| Held-out Scorer | Tactical | 597.5 | +104.5 | 1/2 | 0 |
| Held-out Scorer | Tactical with NN exit | 579.5 | −14.5 | 0/2 | 0 |
| Held-out Hybrid | Tactical | 609.5 | +106.5 | 2/2 | 0 |
| Held-out Hybrid | Tactical with NN exit | 610.0 | +108.5 | 2/2 | 0 |

The archived 1,242-point solo Blue 4414 export has 20 seconds of AUTO and
140 seconds of TELEOP, plus three seconds each for the AUTO gap and settle.
Its scoring events reconcile to 155 AUTO FUEL and 1,087 TELEOP FUEL, including
53 in Transition. It scored on 24 of the 25 clock seconds in both Shift 2
and Shift 4. The checked-in data establishes the scoring unit and match
shape. The original replay is a Git LFS object, and the exact historical
game build and rules preset still need to be confirmed for a direct
comparison with the local physics.

Replay keyframes carry pose, velocity, hopper counts, field FUEL, HUB state,
and scores. These are state observations. They don't supply synchronized
human buttons and sticks for imitation. The practice capture supplies
timestamped requested and held keys. To inspect the checkpoint's collection
exit next to an observed practice action, pass its solo replay with
`--practice-log` and `--log-offset-s`. The offset is capture time minus replay
time. The join checks timestamp and pose and leaves the executed action
empty when a sample cannot be matched. Live screen capture still lacks the
hopper count, reliable robot yaw and angular velocity, a field FUEL map,
and the turret and intake mechanism channels used by the model.

```powershell
$policy = 'runs/desktop-from-ai-v1/policy/current.json'
$replay = 'frsim-replays/rebuilt-2026-11-25-2021-4414.frcreplay'
node --import ./tools/node-env.mjs tools/nn/frsim-policy.mjs --replay $replay --policy $policy > runs/frsim-4414-policy.jsonl
```

For a multiplayer replay, run once without `--slot` to see the roster, then
pass the 1-based slot you want to evaluate. Keyframes are about 1.33 seconds
apart. The replay runner takes MLP checkpoints and uses their training means
for mechanism state and turn rate when those measurements are unavailable.
The scores in the output belong to the recorded match.

FRSim practice runs check live timing and control through keyboard input.
Live use of a trained checkpoint depends on a state feed with field-relative
pose, hopper load, and the locations of FUEL and other robots.

`frsim-hud.py` samples recordings for displayed time, phase, and HUB lights.
It uses FFmpeg on PATH and finds Tesseract on PATH or in its standard
Windows install folders. Give it the scoreboard crop in source pixels.
For the 2560 × 1384 desktop clips used here:

```powershell
$clip = 'frsim-recordings/4414-auto.mp4'
python tools/nn/frsim-hud.py $clip --crop '1075,118,410,83'
```

The output is one JSON observation per sampled frame. An unreadable field
is `null`. Add `--scores` to read the points on lit scoreboard badges. A
dim badge leaves that alliance’s score `null`. The HUB flags describe the
sampled lights, which can flash around shift changes. The same crop works
across camera views when the scoreboard stays in place. Use the phase and
robot position to decide when a shot is appropriate.

`frsim-chassis.py` tracks blue 4414 by its green rail and blue bumpers in a
fixed view with one blue robot. It reports the colored footprint and whether
it is inside the calibrated blue alliance line. It uses FFmpeg, NumPy and
SciPy. Run this command with the expert overhead recording.

```powershell
python tools/nn/frsim-chassis.py 'frsim-recordings/4414-overhead.mp4' --blue-line '276,144,256,360' --seconds 166
```

The field rectangle and line use the 960 × 520 frame. If the blue zone is on
the left of a vertical line, give the top point first. If it is below a
horizontal line, give the left point first. Use `--seconds` to exclude results
or camera changes. An obscured robot or a footprint at the line can leave
the zone reading `null`. For third-person calibration, capture the normal
driving view and export the same match’s `.frcreplay` so the on-screen
landmarks can be checked against the robot’s route.

`frsim-replay-pose.py` extracts 30 Hz labels from a completed single-robot
RBRP v2 replay. Each row has field position in meters as `x, y, z` with `y`
up, yaw around the vertical axis, and hopper FUEL. It can match the replay
clock to the same match's video by comparing the score changes.

```powershell
$clip = 'frsim-recordings/4414-third-person.mp4'
$replay = 'frsim-replays/4414-third-person.frcreplay'
$hud = 'frsim-recordings/4414-third-person-hud.jsonl'
python tools/nn/frsim-hud.py $clip --crop '1075,118,410,83' --scores | Set-Content -Encoding utf8 $hud
python tools/nn/frsim-replay-pose.py $replay --hud-jsonl $hud
```

Use the scoreboard crop for your recording. The labels use `replay_time_s`
and add `video_time_s` when aligned. You can supply `--video-offset` (video
time minus replay time) for a known offset in a short recording.

`frsim-practice.py` logs scoring windows from 4414's third-person view. It
follows visible field tags and checks your alliance's HUB badge and match
phase. `shoot_window` marks two consecutive samples with clearance and an
active scoring window. The log uses `null` for uncertain zone readings.
Drive and shoot manually during the observer test.

Install NumPy, SciPy, Pillow, and Tesseract. Open 4414 on Red
in a Singleplayer Normal match, with the same third-person camera and browser
layout as the calibration recording. Run this in PowerShell from the repo,
then switch back to the game and make one loaded BUMP return and unload.

```powershell
python -m pip install numpy scipy Pillow
New-Item -ItemType Directory -Force runs | Out-Null
python tools/nn/frsim-practice.py --screen '0,0,2560,1384' --seconds 45 > runs/frsim-practice-4414.jsonl
```

The rectangle matches the calibrated recording with the browser toolbar in
view. Use `--video path/to/clip.mp4` in place of `--screen` to run the same
observer on a recording. The scoring window measures the zone and HUB timing.

For the first input test, keep steering and collecting with the controller
in Singleplayer. Launch the logger before starting the match, focus the
game, and hold F8 for about one second. A chime and terminal message confirm
arming. Then start the match, drive out of Red to fill the hopper, and
return over a BUMP while the Red HUB is active. The test holds the Score
key after it sees the robot outside Red and verifies two fresh scoring
frames. Space is the default. Use `--score-key h` if H is bound to Score
in FRSim. The default hold is 0.35 seconds. The hold ends early if the
scoring window closes, tracking is lost, focus changes, or you press F8.

```powershell
python tools/nn/frsim-practice.py --screen '0,0,2560,1384' --seconds 60 --space-test --score-key h --hold-seconds 3 > runs/frsim-h-hold-4414.jsonl
```

The log includes the selected `score_key`, the accepted press in
`space_pulse`, the time it stayed down in `space_hold_s`, and the
`space_release_reason`. Pause inside Red during the hold and for three
seconds after release so the log can read the score. When the browser tab
has a different title, give that title after `--space-test`.

For an automatic return, use 4414 in a Singleplayer Normal match with the
usual third-person view. Keep the default S (Drive back) and 2 (Speed 2)
keyboard bindings, with Speed 2 at 50%. Set `--alliance blue` or
`--alliance red` to match your robot. Start the capture before the match.

```powershell
python tools/nn/frsim-practice.py --screen '0,0,2560,1384' --seconds 90 --alliance blue --auto-return --require-return --hold-seconds 10 --diagnostic-frame runs/frsim-blue-camera.png > runs/frsim-blue-full-return-4414.jsonl
```

Fill the hopper manually and stop on the neutral side, centered on your
alliance's BUMP. Release the sticks near the start of an active HUB window
and hold F8 for about a second while the game has focus. The test waits for a
stationary pose in the BUMP lane. When it starts driving, the terminal prints
`Returning over the BUMP.` It stops in your zone and waits for 4414 to settle
before holding the Score key for up to ten seconds. The hold ends early if the
HUB goes dark, the phase changes, tracking stays unavailable, focus changes,
or you press F8.
For a shooting-only check, omit `--require-return` and arm while parked well
within your zone.

The JSONL records the selected `alliance`, `position_z_m`, `return_state`,
and `return_stop_reason`. `frame_age_ms` measures capture and processing time
on frames used for input. Phase OCR resumes after the drive keys release.
`adjusted_camera` indicates a pose recovered using the visible tags and
4414's green rail. If tracking stays unavailable while the selected badge is
visible, the test saves a diagnostic image of the game area at the requested
path.

Use `--auto-cycle --verify-cycle` to check one hands-off collect-and-score
trip in Singleplayer Normal. Select blue 4414 and the usual third-person
view. Maximize the game over the capture area and leave PowerShell behind it.
Leave the camera facing midfield. Use the W, S, F, 2, and Space
bindings with Speed 2 at 50%. Stage empty about a robot length inside a BUMP
lane with the intake facing midfield. Arm once with F8 and leave FRSim
focused with the controls released. With the default 10-second hold, the
runner waits until an active alliance shift has at least 20 seconds left.
You can arm during AUTO and let it wait for your shift. A second F8 cancels
that attempt. Wait for the result before returning to PowerShell. Use a
fresh match and the same start for each attempt.

```powershell
$dir = 'runs/frsim-4414-practice-v52-retry'
New-Item -ItemType Directory -Force $dir | Out-Null
$build = Read-Host 'FRSim build shown in the menu'
foreach ($i in 1..5) {
  $id = '{0:00}' -f $i
  Read-Host "Start a fresh match for attempt $id, then press Enter"
  python tools/nn/frsim-practice.py --screen '0,0,2560,1384' --seconds 120 --alliance blue --auto-cycle --verify-cycle --game-build $build --diagnostic-frame "$dir/attempt-$id.png" | Set-Content -Encoding utf8 "$dir/attempt-$id.jsonl"
}
Get-ChildItem "$dir/attempt-*.jsonl" | ForEach-Object { Get-Content $_.FullName -Tail 1 | ConvertFrom-Json } | Format-Table outcome, reason, score_delta, departure_phase, departure_shift_left_s
```

Count the `cycle_result` rows with outcome `scored`. A pass requires four of
five attempts. A result needs confirmed collect, return, and Score key holds,
and two agreeing scoreboard reads before and after the shot. The controls
release on focus loss, stale pose, or F8. The trace includes the capture age,
pose source, focus check, requested keys, held keys, and any abort reason.
The start rows also include the clock, seconds left in the shift, and the
reason the route is still waiting. On the return, the drive keys release
before the robot stops. A fresh stationary pose inside the zone is still
required before scoring.
Use `--hud-crop` if the scoreboard moved relative to the calibrated capture.

### Run the learned return in FRSim v52

For Blue 4414 in Singleplayer Normal, replace `--auto-cycle --verify-cycle`
with `--pilot --game-build v52` and use the same start, camera, and Speed 2
setting. The pilot runs one collect, return, and score cycle. The route
and shot are scripted. The return controller uses a small neural model
fit to measured braking in FRSim to choose when to release S. It projects
the stopping point from successive camera positions, frame age, and
learned coast distance. The scripted release remains available outside
the model's calibration range. The robot checks a stationary pose before
holding Score.

```powershell
New-Item -ItemType Directory -Force runs | Out-Null
python tools/nn/frsim-practice.py --screen '0,0,2560,1384' --seconds 120 --alliance blue --pilot --game-build v52 --diagnostic-frame runs/frsim-4414-pilot.png | Set-Content -Encoding utf8 runs/frsim-4414-pilot.jsonl
Get-Content runs/frsim-4414-pilot.jsonl -Tail 1 | ConvertFrom-Json | Format-List
```

The final `cycle_result` records the executed `return_release`. A reason of
`predicted_stop` means the model released S. Compare with `--auto-cycle
--verify-cycle --game-build v52` under the same conditions. Both modes
release the drive key on a brief tag loss near the pickup line and require
a fresh stationary pose in the collection area before reversing. Both also
allow five seconds for score readback. The robot can shoot after a short
wait for the starting score. The result remains unverified if either score
lacks two agreeing reads.

The checkpoint `frsim-4414-v52-braking.json` was fit on three complete
returns from the five v52 retry logs. Leave-one-return-out stopping error
averaged 0.069 m and reached 0.106 m. In the first live trial, the model
released S at 4.682 m, predicted a stop at 6.893 m, and the camera confirmed
the park at 7.237 m. All three key holds were confirmed, and the visible
score increased from 11 to 55.
Fit again with additional runs using
`python tools/nn/frsim_braking.py attempt-02.jsonl attempt-03.jsonl attempt-05.jsonl --out runs/braking.json`.
The published pilot uses the bundled checkpoint.

Add `--cycles 2` to attempt two trips in the same match. Arm with F8 once.
After cycle one, the pilot checks the parked pose and uses the same BUMP
lane. It can start the second collection with 8 to 10 seconds left in a
closed HUB shift. Shooting still requires a visible open HUB. A second F8
press or lost focus ends the run. Each cycle has its own score verification.

```powershell
$log = 'runs/frsim-4414-two-cycles.jsonl'
python tools/nn/frsim-practice.py --screen '0,0,2560,1384' --seconds 180 --alliance blue --pilot --cycles 2 --game-build v52 --diagnostic-frame runs/frsim-4414-two-cycles.png | Set-Content -Encoding utf8 $log
Get-Content $log | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object type -eq cycle_result | Format-Table cycle, outcome, reason, score_delta, departure_phase, departure_shift_left_s, departure_hub_lit
```

For a timed match, export a completed `.frcreplay` from the results or Replays.
The report also accepts a local `eval-paired.mjs --trace-shifts` JSONL and
matches the robot numbers on both sides. For example, for a 2910 mirror replay:

```powershell
$replay = 'frsim-replays/2910-mirror.frcreplay'
$local = 'runs/frsim-transfer-53001.jsonl'
node --import ./tools/node-env.mjs tools/nn/eval-paired.mjs --auto-a best --auto-b best --teleop-a scorer --teleop-b recover-pass --robots 2910 --teams 1 --opponents scorer --rounds 3 --seed 53001 --trace-shifts --out $local
python tools/nn/replay-benchmark.py $replay --side blue --paired $local --arm b
```

Choose the replay alliance with `--side`. Omit `--paired` to inspect a replay
on its own. The local and FRSim runs can have different starting poses, HUB
schedules, and opponents' decisions, so use differences by shift to decide
what to measure next.

### Compare tactical TELEOP

Keep the same neural AUTO checkpoint in both arms and try the simulator's
Scorer controller for TELEOP. Scorer uses the navigation grid for driving,
picks contested FUEL, and ferries FUEL into its zone while the HUB is inactive.

```powershell
$base = 'runs/frsim-all-robots-v1/baseline.json'
node --import ./tools/node-env.mjs tools/nn/eval-paired.mjs --policy-a $base --teleop-b scorer --robots 4414 --teams 1 --opponents 'scorer,hybrid' --rounds 5 --seed 31001 --out runs/tactical-4414-31001.jsonl
```

With `--teleop-b`, B defaults to the checkpoint passed as `--policy-a`.
The table includes changes in opponent score, TELEOP FUEL points, pickups, and
match margin. Use fresh seeds before promoting a controller and look at the
fouls and pass counts in the JSONL.

Use `--teleop-a scorer --teleop-b route` to isolate the experimental FUEL
selector. It compares a shortlist of clusters using navigable approach and
return distance. The `hybrid` mode can switch to defense when its HUB is
inactive. At a single team size you can assign roles in slot order, for
example `--teams 2 --teleop-a scorer --teleop-b scorer,hybrid`. The opponent,
start, robot model, and seed stay paired when comparing TELEOP controllers
with the same AUTO mode.

### Measure FUEL by shift

Add `--trace-shifts` to a paired benchmark to see AUTO FUEL and all six
TELEOP scoring periods for each opponent. The JSONL records each robot's
pickups, passes, shots excluding passes, and time spent requesting a shot
or carrying FUEL outside its alliance zone while its HUB is active. FUEL
credited during the final scoring settle is included in END GAME.
Each robot's trace includes `hopperAtStart` and `startsInZone` at each
shift change. The alliance's `openingFuel` counts FUEL scored in the first
five seconds of that shift.

```powershell
node --import ./tools/node-env.mjs tools/nn/eval-paired.mjs --auto-a best --auto-b best --teleop-a recover-pass --teleop-b recover-pass --robots 4414,4946 --teams 2 --opponents scorer --rounds 6 --seed 46001 --trace-shifts --out runs/tactical-2v2-shifts-46001.jsonl
```

Identical scripted arms with no override files share one simulation per seed
when this option is enabled.

### Compare AUTO routines

With both arms driving Scorer in TELEOP, use `--auto-b best` to test the
chassis's built-in AUTO against the neural checkpoint. The built-in routine can
choose its preferred start. Check the `robots` entries in the JSONL for actual
starting positions, and read AUTO FUEL together with wins and final margin.

```powershell
$base = 'runs/frsim-all-robots-v1/baseline.json'
node --import ./tools/node-env.mjs tools/nn/eval-paired.mjs --policy-a $base --teleop-a scorer --teleop-b scorer --auto-b best --robots 4414 --teams 1 --opponents 'scorer,hybrid' --rounds 5 --seed 32001 --out runs/tactical-4414-auto-32001.jsonl
```

### Compare AUTO plans in a 2v2 lineup

Use `--auto-plan-a` or `--auto-plan-b` with that arm's `best` AUTO. Each
file maps robot IDs to plans in the `BEST_AUTOS` format (see `js/auto.js`).
Robots absent from the file use their usual `best` routine. The depot-first
plan starts 4946 on the left while 4414 runs its usual opening.

```powershell
node --import ./tools/node-env.mjs tools/nn/eval-paired.mjs --auto-a best --auto-b best --auto-plan-b tools/nn/auto-plans/4946-depot-first.json --teleop-a recover-pass --teleop-b recover-pass --robots 4414,4946 --teams 2 --opponents scorer --rounds 6 --seed 51001 --trace-shifts --out runs/tactical-2v2-depot-51001.jsonl
```

Compare AUTO FUEL with final score, margin, and wins. AUTO also determines
which HUB is active first in TELEOP.

### Compare wall recovery

The `recover` variant steers toward an exit when Scorer is stalled against a
wall. It chooses a waypoint using field clearance and nearby robots. Use the
same AUTO on both sides to measure the TELEOP change.

```powershell
node --import ./tools/node-env.mjs tools/nn/eval-paired.mjs --auto-a best --auto-b best --teleop-a scorer --teleop-b recover --robots 4414 --teams 1 --opponents 'scorer,hybrid' --rounds 5 --seed 33001 --out runs/tactical-4414-recovery-33001.jsonl
```

### Compare 2v2 roles

Keep one controller fixed and change its teammate's role. The list of TELEOP
controllers is in alliance slot order. The lineup rotates the chassis between
rounds so each chassis can try both roles.

```powershell
node --import ./tools/node-env.mjs tools/nn/eval-paired.mjs --auto-a best --auto-b best --teleop-a recover,scorer --teleop-b recover,hybrid --robots 4414,4946 --teams 2 --opponents 'scorer,hybrid' --rounds 3 --seed 37001 --out runs/tactical-2v2-roles-37001.jsonl
```

`Pass FUEL A/B` shows the average points scored from FUEL passed to a teammate
who picked up and scored that same ball. Each robot's `receivedPasses` and
`assistedFuel` counts are also in the JSONL.

### Compare teammate-aware passing

The `pass` controller uses Scorer with a landing point ahead of a teammate
who has room for more FUEL. It prefers a clear lane and falls back to the usual
landing point when no teammate can receive. `recover-pass` adds the same
passing to the wall recovery controller.

```powershell
node --import ./tools/node-env.mjs tools/nn/eval-paired.mjs --auto-a best --auto-b best --teleop-a recover,scorer --teleop-b recover-pass,pass --robots 4414,4946 --teams 2 --opponents 'scorer,hybrid' --rounds 3 --seed 39001 --out runs/tactical-2v2-passing-39001.jsonl
```

Read `Pass FUEL A/B` alongside team points, margin, and wins. The test keeps
the same opening routines and the same Scorer roles on both sides.

### Train the 2v2 scoring strategy

The strategy tuner starts from Recover with teammate passing for both robots.
It searches collection, scoring, and passing settings with built-in AUTO and
full physics. The 4414 and 4946 face Champs Scorer and Hybrid lineups.

```powershell
$brain = 'runs/tactical-2v2-overnight-43001.json'
npm run train -- --profile recover-pass --teams 2 --robots '4414,4946' --gens 16 --pop 6 --scenarios 6 --validate 12 --workers 12 --hours 6 --seed 43001 --out $brain
```

The trainer saves `runs/tactical-2v2-overnight-43001.checkpoint.json` after each
generation. If a run is interrupted, use `--from` with that file to start from
the last completed generation's strategy. The trainer checks the time limit
between generations and runs the paired holdout before saving. The output JSON
records the score, margin, and wins against the starting strategy. A positive
validation margin gain saves the new strategy in the `brain` field.

Add `--score-weight 1` to value your own TELEOP FUEL twice in training. Each
point contributes once through match margin and once through the extra FUEL
term. That run uses the combined objective for validation and also reports
the raw score, FUEL, margin, and wins.

Use `--brain-b $brain` with `--teleop-b recover-pass` to check the fitted
strategy on a new seed.

```powershell
node --import ./tools/node-env.mjs tools/nn/eval-paired.mjs --auto-a best --auto-b best --teleop-a recover-pass --teleop-b recover-pass --brain-b $brain --robots 4414,4946 --teams 2 --opponents 'scorer,hybrid' --rounds 4 --seed 44001 --out runs/tactical-2v2-overnight-holdout-44001.jsonl
```

### Opponent curriculum
It starts alone on the field and moves up a level once it wins at least 55% of matches against everything in the level before it:

| Level | Opponents |
|---|---|
| 0 | Solo (no opponent). Passed at 100 points per match. |
| 1 | Scorer, Rookie |
| 2 | Defense and Hybrid, Rookie |
| 3 | Scorer, Defense and Hybrid, Regional. From here, older copies of itself join the opponent pool (self-play). |
| 4 | Champs |
| 5 | Trained |

Opponents it doesn't beat yet get picked more often. Use `--level N` to start at a higher level.

## Options (`tools/nn/train.py --help`)
| Option | Default | |
|---|---|---|
| `--run NAME` | driver | separate runs live in `runs/NAME/` |
| `--workers N` | CPU threads − 1 | simulation workers |
| `--device` | auto | `cuda`, `cpu` or `auto` |
| `--robots` | 2910 4414 8793 | robots it learns to drive. One network drives them all, because it sees which robot it's in. Add any robot by team number, or `all`. Train on one robot for faster learning. |
| `--teams` | 1 3 | match sizes: half 1v1, half 3v3 (its teammates are driven by the network too). 3v3 matches take about 3× the CPU. |
| `--win-weight` | 0.3 / 0.6 / 1.0 | how much the reward is about winning rather than points, at levels 3 / 4 / 5 |
| `--batch` | 16384 | decisions per PPO update |
| `--hidden` | 512 256 | size of the plain network (this is what runs in the browser) |
| `--arch` | mlp | the network of a new run: `mlp` or `attn-gru` (attention + memory). A resumed run keeps its own: a GPU-trained attention + memory run continues here as it is |
| `--size` | base | size of a new attention + memory network: `base` (~0.8M weights) or `large` (~3.1M) |
| `--seq-len` | 32 | a network with memory learns from pieces of this many decisions |
| `--critic` | 1024 512 256 | value network (GPU only, never exported) |
| `--shaping-steps` | 20M | a small bonus for picking up FUEL that fades out over this many decisions |
| `--no-publish` | | don't overwrite `js/nn/driver.json` |
| `--teacher` | none | learn from a scripted AI (`scorer`, `hybrid` or `defense`) that rides along with every robot the network drives (see `nn-train-cpu.bat` above) |
| `--teacher-skill` | champs | its skill level: `champs`, or `trained` (the shipped evolved strategy) |
| `--teacher-brain` | | its strategy from a file written by `tools/train.mjs --out` |
| `--teacher-weight` | 1.0 | how strongly it copies the teacher |
| `--teacher-steps` | 40M | decisions over which that pull fades out |
| `--teacher-warmup` | 30 | updates at the start where it only copies the teacher |
| `--gamma` | 0.995 | how far ahead each decision is judged (0.995: about 15 s; 0.999: about a minute and a half) |

## Files
| File | What it is |
|---|---|
| `js/nn/obs.js` | What the network sees: its robot, both HUBs, the shift clock and score, the other robot, 16 distance rays, and FUEL around it and over the whole field. It also converts the network's output into a robot command and back. |
| `js/nn/policy.js` | The network run in plain JavaScript, used by the browser and by the workers: the plain network and the attention + memory one. |
| `tools/nn/models.py` | The attention + memory network (`--arch attn-gru`). |
| `tools/nn/policy-parity.py` | Checks that `js/nn/policy.js` and PyTorch agree on the attention + memory network. |
| `js/nn/driver.js` | Lets the network drive in the game (Neural net option). |
| `js/nn/recorder.js` | Records your driving and handles the download. |
| `tools/nn/worker.mjs` | A simulation worker. |
| `tools/nn/gpusim.py` | The simplified game on the GPU (PyTorch). |
| `tools/nn/gpusim-export.mjs` → `gpusim-params.json` | Robot specs, field and FUEL layout taken from the real game. Re-run the export after changing robots or the field. |
| `tools/nn/train_gpu.py` | The GPU trainer (`nn-train-gpu.bat`). |
| `tools/nn/shoot-test.mjs` → `shoot-calib.json` | Measures each robot's shooting accuracy at different speeds in the full game, for the GPU simulator. |
| `tools/nn/record-ai.mjs` | Records the pre-programmed AIs playing full matches, for imitation (`nn-record-ai.bat`). |
| `tools/nn/share.py` (`nn-share.bat`) | Prepares a trained network for sharing and opens the GitHub upload page. Shared networks live in `js/nn/shared/`; the website lists them (`tools/nn/share-index.mjs` writes the list when it's deployed) under **Neural net** in the menu. |
| `tools/nn/eval.mjs` | The real-game scoreboard: full-game matches of the latest network against the Champs AIs, started by the GPU trainer. Results go to `runs/<run>/eval.jsonl`. |
| `tools/nn/train.py` | The trainer: PPO with GAE, observation normalization, the curriculum, self-play, imitation and checkpoints. |
| `nn.html` | The training dashboard. |

## Tips
- **Changing `js/nn/obs.js`** changes what the network sees, so old networks and recordings stop matching. Bump `OBS_VERSION` there and in `tools/nn/train.py`, then start a new run.
- **Score flat for hours:**
  - Train on one robot, for example `--robots 4414` (the turret is easiest).
  - Start from your recordings with `--bc`.
  - Give it longer: the first gains (picking up FUEL, shooting in the ALLIANCE ZONE while the HUB is active) usually show within a few million decisions.
- **Climbing** isn't part of what the network controls. These robots don't climb.
- **3v3 in the game:** in a 3v3 match, set any slot's *Driven by* to **Neural net**.

"""Train the learned driver (frsim-driver.mjs): a network that plays FRSim from what the robot knows, without the route.

Like the Rocket League bots that start by copying play and then learn by playing (Seer, Nexto), in two stages.

Copying. The route plays live-mode simulator matches (FRSim's measured flaws: frame delay, noisy hopper, lost
positions) and its own command is the answer for every frame (demos, bc). A copy that drifts gets into states the
route never visits, so dagger repeats: the newest driver drives part of each match, the route answers every state it
gets into, and the network is retrained on everything so far.

Playing. The route has no part in this: no copying, no pull toward it, no matches of its own. The driver plays matches
itself, sampling its choices, and PPO improves it from the points (ppo). FRSim stages the same FUEL in the same rows
and we always start under the same TRENCH, so there it could go on repeating the path it copied. Most of its matches
are therefore on practice fields (frsim-practice.mjs): FUEL in random piles, other starts, another HUB roll-out. Now
and then it tries a pile it wouldn't have gone to, and learns from that only if it paid.

What it lacks is FUEL to shoot: in round 35 it was home with an empty hopper for 17 of the 110 s our HUB was lit. So
about half of the playing starts from saved moments (moments): just before a dark shift, a light or End Game, from its
own recent matches and from replays, such as an expert's with 300 FUEL waiting at home. FUEL brought home or aboard
counts at once (STOCK), not only when it is shot a minute later. Practice runs the physics at 48 steps a second
(PRACTICE_HZ), which plays the same 65% faster; every check runs at the game's 120.

Other players' matches are places to start practice from (moments), and can be lessons too (--lesson-coef, off: at .03 it
scored 898 on unseen tracks where the same 24 rounds without them scored 936). From each moment of a replay the driver's own critic says what the
driver would expect to score; only where the player did better is the driver drawn toward what the player did there, the
more the better they did. Where it already plays better than them a replay teaches nothing, so as it improves the
lessons switch themselves off. They are also weak beside its own play and fade.

  .venv\\Scripts\\python tools/nn/frsim-driver.py demos --matches 300                # the route, undisturbed
  .venv\\Scripts\\python tools/nn/frsim-driver.py demos --matches 200 --perturb .15  # knocked off its path
  .venv\\Scripts\\python tools/nn/frsim-driver.py bc
  .venv\\Scripts\\python tools/nn/frsim-driver.py dagger --rounds 6 --matches 150
  .venv\\Scripts\\python tools/nn/frsim-driver.py moments REPLAY.frcreplay ...        # moments and lessons from replays
  .venv\\Scripts\\python tools/nn/frsim-driver.py ppo --rounds 200                   # continues where it stopped
  .venv\\Scripts\\python tools/nn/frsim-driver.py eval                               # 40 tracks it never trained on
  .venv\\Scripts\\python tools/nn/frsim-driver.py report

tools/nn/frsim-driver-policy.json is the best driver so far on the 24 check seeds. State: runs/driver/. While a live
batch (frsim-train.py) runs, it plays 4 matches at a time.
"""
import argparse
import threading
import contextlib
import functools
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NN = ROOT / 'tools' / 'nn'
RUN = ROOT / 'runs' / 'driver'
DEMOS = RUN / 'demos'
MOMENTS = RUN / 'moments'
LESSONS = RUN / 'lessons'
LESSON_CAP = 2.
LESSON_SHARE = .4  # at most this share of the players' moments: the ones that made the most difference
LESSON_LEAST = 1000  # points a match needs to be worth learning from
PERIOD_STARTS = {'auto': 0, 'transition': 23, 'shift1': 33, 'shift2': 58, 'shift3': 83, 'shift4': 108, 'endgame': 133}
SAVED = NN / 'frsim-driver-policy.json'
BEST_POLICY = RUN / 'best-policy.json'    # a new best, until it is in SAVED
FOCUS = NN / 'frsim-focus.json'
# frsim-driver.mjs: DRIVER_OBS_DIM, SPEEDS, and HEADS (speed along x, speed along z, heading, fire).
OBS_DIM = 207
SPEEDS = [-1, -.78, -.58, -.40, -.25, -.12, 0, .12, .25, .40, .58, .78, 1]
HEADS = [13, 13, 32, 2]
TOP_SPEED = 4.3
CHECK_SEEDS = list(range(72601, 72625))
HELD_OUT_SEEDS = list(range(72625, 72665))
TRAIN_SEEDS = list(range(90001, 99001))
LIVE_BATCH_WORKERS = 4
LIVE_CHECK_S = 10.
PRACTICE_WEIGHT = .25
WEAKER_WEIGHT = .35
# Reward per decision, in FUEL: 1 for each scored, and STOCK for each brought home or aboard that can still be shot,
# paid back when it is shot or lost (potential-based, so it only moves credit earlier: the best play stays the same).
# The rest fades out: more for pickups from piles, less for pushing a wall or driving around empty-handed.
STOCK = .35
SHOTS_PER_S = 13
REWARD_PILE = .15
PILE_STEP = 2
STALL_PENALTY = .15
EMPTY_PENALTY = .15
ZONE_LINE = -4.2
PRACTICE_HZ = 48
# When a shot from home still scores, in match time: FRSim counts it 2.5 s after it leaves, from our light coming on to 4.3 s
# after it goes out (frsim-4414-model.mjs FRSIM_HUB).
LIT = [(0, 20), (23, 34.8), (55.5, 84.8), (105.5, 163)]
REWARD_SCALE = .02
# Copying: how much each choice (speed x, speed z, heading, fire) counts.
HEAD_WEIGHTS = [1.0, 1.0, .7, .7]


# How much like the last one each exploring draw is (frsim-driver.mjs draw): a leaning lasts about half a second.
EXPLORE_MEMORY = .7
# Practice openings end here: the second load is shot and the driver is off into shift 1, or not.
OPENING_ENDS = (30, 40)
# A clip or opening plays on this long past its end, for the FUEL on its way (2.5 s, give or take) to be counted. Nothing
# is learned from those last seconds: their own shots aren't.
COUNT_S = 2.8


def live_batch_running():
    if os.name != 'nt':
        return 'frsim-train.py' in subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout
    query = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe' or Name='py.exe' or Name='pythonw.exe'\" "
             "| ForEach-Object { $_.CommandLine }")
    out = subprocess.run(['powershell', '-NoProfile', '-Command', query], capture_output=True, text=True).stdout
    return 'frsim-train.py' in out


def workers_now(asked):
    return LIVE_BATCH_WORKERS if live_batch_running() else asked


class LiveWatch:
    """Whether a live batch is running, asked at most every LIVE_CHECK_S, from any thread."""

    def __init__(self, ask=live_batch_running, clock=time.monotonic):
        self.ask, self.clock, self.lock = ask, clock, threading.Lock()
        self.at, self.on = -math.inf, False

    def __call__(self):
        with self.lock:
            if self.clock() - self.at >= LIVE_CHECK_S:
                self.on, self.at = self.ask(), self.clock()
            return self.on


live_watch = LiveWatch()
live_room = threading.BoundedSemaphore(LIVE_BATCH_WORKERS)


@contextlib.contextmanager
def room_for_live_play():
    """Hold back new practice matches once a live batch starts. The number of workers was only looked at between rounds,
    so a batch's first match shared the PC with 20 simulators and got 762 decisions, not 955 (521 points, 2026-12-16)."""
    if live_watch():
        with live_room:
            yield
    else:
        yield


def focus_params():
    """The route's settings. Live batches may play the learned driver instead (learned_driver); this trains on the route."""
    params = json.loads(FOCUS.read_text(encoding='utf-8'))['params']
    return {name: value for name, value in params.items() if name != 'learned_driver'}


def match_cmd(seed, extra):
    return ['node', '--import', (ROOT / 'tools/node-env.mjs').as_uri(), str(NN / 'frsim-transfer.mjs'),
            '--benchmark', '--solo-feed', '--drive', 'analog', '--expert-cycles',
            '--expert-route', str(NN / 'frsim-4414-live-route.json'),
            '--params', json.dumps(focus_params(), separators=(',', ':')), '--pose=-3.757,-3.637,-1.583',
            '--policy', str(ROOT / 'js/nn/shared/all-robot-model.json'),
            '--adapter', str(NN / 'frsim-4414-transfer-heads.json'), '--seed', str(seed),
            '--delay-frame', '--hopper-occlusion', '--live', *extra]


def stock(step, sim):
    """What the FUEL at home and aboard is worth before it is shot: no more than can still be shot."""
    t = step.get('match_t')
    if t is None or 'home' not in sim:
        return None
    left = sum(max(0., b - max(a, t)) for a, b in LIT)
    return STOCK * min(sim['home'] + sim['hopper'], SHOTS_PER_S * left)


def step_rewards(steps, final, shape=1., gamma=1., cut=False):
    """Reward after each decision, from what the simulator knew at each (steps[k]['sim']): the points scored and the
    change in stock, plus shape times the rest (piles, stalls, driving around empty-handed), which fades as it learns.
    cut: the match was stopped, not over, so the stock left at its end isn't lost."""
    sims = [s.get('sim') or {} for s in steps]
    worth, last = [], 0.
    for s, sim in zip(steps, sims):
        last = last if (w := stock(s, sim)) is None else w
        worth.append(last)
    out = []
    for k, now in enumerate(sims):
        nxt = sims[k + 1] if k + 1 < len(sims) else None
        if not now:
            out.append(0.)
            continue
        if not nxt:
            out.append((final - now['fuel'] + (0 if cut else -worth[k])) * REWARD_SCALE)
            continue
        took = nxt['intaked'] - now['intaked']
        moved = math.hypot(nxt['x'] - now['x'], nxt['z'] - now['z'])
        extra = REWARD_PILE * max(0, took - PILE_STEP)
        # Standing still with the stick well over: pushing a wall, a BUMP's edge or the HUB.
        action = steps[k].get('action')
        if action is not None and moved < .03 and math.hypot(SPEEDS[action[0]], SPEEDS[action[1]]) * TOP_SPEED > 1.2:
            extra -= STALL_PENALTY
        if empty_drive(sims, k):
            extra -= EMPTY_PENALTY
        out.append((nxt['fuel'] - now['fuel'] + gamma * worth[k + 1] - worth[k] + shape * extra) * REWARD_SCALE)
    return out


def empty_drive(sims, k):
    """Whether the robot is driving out of our zone and takes no more than one FUEL in the second either side."""
    now, nxt = sims[k], sims[k + 1] if k + 1 < len(sims) else None
    if not now or not nxt or now['x'] < ZONE_LINE or math.hypot(nxt['x'] - now['x'], nxt['z'] - now['z']) < .16:
        return False
    before, after = sims[max(0, k - 6)], sims[min(len(sims) - 1, k + 6)]
    return bool(before and after) and after['intaked'] - before['intaked'] <= 1


def returns(rew, gamma):
    out, running = [0.] * len(rew), 0.
    for k in reversed(range(len(rew))):
        running = rew[k] + gamma * running
        out[k] = running
    return out


def gae(rew, values, gamma, lam, after=0.):
    """Advantages and returns. after: what a match that was cut short was still worth."""
    adv = [0.] * len(rew)
    nxt, running = after, 0.
    for k in reversed(range(len(rew))):
        delta = rew[k] + gamma * nxt - values[k]
        running = delta + gamma * lam * running
        adv[k] = running
        nxt = values[k]
    return adv, [a + v for a, v in zip(adv, values)]


# ---------------------------------------------------------------------------------------------------- demos

def record_demo(seed, out_dir, perturb=0., mix=0., policy=None):
    """One recorded match: what the robot knew at each frame and the route's answer, as arrays."""
    import numpy as np
    out = Path(out_dir) / f'demo{seed}.json'
    extra = (['--record-demo', str(out)] + (['--demo-perturb', str(perturb)] if perturb else [])
             + (['--demo-mix', str(mix), '--driver-policy', str(policy)] if mix else []))
    proc = subprocess.run(match_cmd(seed, extra), cwd=ROOT, capture_output=True, text=True)
    if proc.returncode or not out.exists():
        return None
    data = json.loads(out.read_text())
    out.unlink(missing_ok=True)
    steps = [d for d in data['decisions'] if len(d['obs']) == OBS_DIM and d.get('sim')]
    if len(steps) < 100:
        return None
    return {'seed': seed, 'final': data['final'], 'kind': 'shared' if mix else 'knocked' if perturb else 'clean',
            'obs': np.asarray([d['obs'] for d in steps], dtype=np.float16),
            'actions': np.asarray([d['action'] for d in steps], dtype=np.uint8),
            'rewards': np.asarray(step_rewards(steps, data['final']), dtype=np.float32)}


def record(matches, workers, perturb=0., mix=0., policy=None, stage='demos'):
    """Record matches on training tracks not recorded yet; returns their scores."""
    import numpy as np
    DEMOS.mkdir(parents=True, exist_ok=True)
    have = {int(p.stem.split('-')[-1]) for p in DEMOS.glob('*.npz')}
    seeds = [s for s in TRAIN_SEEDS if s not in have][:matches]
    scores = []
    with tempfile.TemporaryDirectory(prefix='frsim-demo-') as tmp, ThreadPoolExecutor(workers_now(workers)) as pool:
        for demo in pool.map(lambda s: record_demo(s, tmp, perturb, mix, policy), seeds):
            if not demo:
                continue
            # Whole or not at all: a PC crash mid-write once left unreadable files that stopped the training.
            part = DEMOS / f'part-{demo["seed"]}.tmp'
            with part.open('wb') as f:
                np.savez_compressed(f, **demo)
                f.flush()
                os.fsync(f.fileno())
            part.replace(DEMOS / f'{stage}-{demo["kind"]}-{demo["seed"]}.npz')
            scores.append(demo['final'])
    return scores


def demos(args):
    started = time.time()
    scores = record(args.matches, args.workers, args.perturb, args.mix, args.policy or SAVED)
    print(f'Recorded {len(scores)} matches, mean score {statistics.fmean(scores) if scores else 0:.0f}, '
          f'{(time.time() - started) / 60:.1f} min.', flush=True)
    return 0 if scores else 1


def load_demos(top):
    """The best share of the route's own matches, and every knocked or shared one: those are there for their states."""
    import numpy as np
    data = []
    for p in sorted(DEMOS.glob('*.npz')):
        try:
            with np.load(p) as z:
                data.append({'final': int(z['final']), 'kind': str(z['kind']), 'obs': z['obs'], 'actions': z['actions'],
                             'rewards': z['rewards']})
        except Exception as error:
            print(f'Skipping {p.name}: {error}', flush=True)
    if not data:
        raise SystemExit('No demonstrations yet: run  frsim-driver.py demos  first.')
    clean = sorted((d for d in data if d['kind'] == 'clean'), key=lambda d: d['final'], reverse=True)
    return clean[:max(1, round(len(clean) * top))] + [d for d in data if d['kind'] != 'clean'], data


# ---------------------------------------------------------------------------------------------------- network

def build(torch, hidden=384):
    """The driver and, separately, its critic: fitting the points to come must not move the choices."""
    nn = torch.nn
    layers = lambda: nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.body, self.policy = layers(), nn.Linear(hidden, sum(HEADS))
            self.critic, self.value = layers(), nn.Linear(hidden, 1)

        def forward(self, x):
            return self.policy(self.body(x)), self.value(self.critic(x)).squeeze(-1)

        def load(self, weights):
            """Weights saved before the critic had its own layers start it from the driver's."""
            if not any(k.startswith('critic.') for k in weights):
                weights = {**weights, **{'critic.' + k[5:]: v for k, v in weights.items() if k.startswith('body.')}}
            self.load_state_dict(weights)

    return Net()


def split(torch, logits):
    return torch.split(logits, HEADS, dim=-1)


def export(net, path, extra=None):
    linear = [m for m in net.body if hasattr(m, 'weight')]
    rounded = lambda v: [round(x, 5) for x in v]
    dump = lambda m: {'w': [rounded(r) for r in m.weight.detach().cpu().tolist()], 'b': rounded(m.bias.detach().cpu().tolist())}
    part = Path(str(path) + '.part')
    part.write_text(json.dumps({'obs_dim': OBS_DIM, 'heads': HEADS, **(extra or {}),
                                      'hidden': [dump(m) for m in linear], 'policy': dump(net.policy),
                                      'value': {'w': [[0] * net.policy.in_features], 'b': [0]}}, separators=(',', ':')), encoding='utf-8')
    part.replace(path)


def save(torch, data, path):
    """Whole or not at all, so a PC crash mid-save leaves the last good checkpoint."""
    part = Path(str(path) + '.part')
    with part.open('wb') as f:
        torch.save(data, f)
        f.flush()
        os.fsync(f.fileno())
    part.replace(path)


def device_for(torch, cpu=False):
    return torch.device('cuda' if torch.cuda.is_available() and not cpu else 'cpu')


# ---------------------------------------------------------------------------------------------------- bc

def arrays(torch, matches, gamma, device):
    """Every decision of these matches on the device: observations (half precision), answers and returns."""
    import numpy as np
    obs = torch.from_numpy(np.concatenate([m['obs'] for m in matches])).to(device)
    act = torch.from_numpy(np.concatenate([m['actions'] for m in matches]).astype(np.int64)).to(device)
    ret = torch.tensor([r for m in matches for r in returns(m['rewards'].tolist(), gamma)], dtype=torch.float32, device=device)
    return obs, act, ret


def imitation(torch, logits, acts):
    """The copying loss over the four choices."""
    return sum(w * torch.nn.functional.cross_entropy(l, acts[:, i])
               for i, (w, l) in enumerate(zip(HEAD_WEIGHTS, split(torch, logits))))


def clone(torch, device, top, epochs, batch, lr, gamma, name='bc', start=None):
    """Train a copy on the demonstrations so far, keep its best epoch on held-back matches, and export it."""
    keep, everything = load_demos(top)
    random.Random(7).shuffle(keep)
    held = max(1, len(keep) // 12)
    xo, xa, xr = arrays(torch, keep[held:], gamma, device)
    vo, va, vr = arrays(torch, keep[:held], gamma, device)
    kinds = {k: sum(1 for d in keep if d['kind'] == k) for k in ('clean', 'knocked', 'shared')}
    net = build(torch).to(device)
    if start is not None:
        net.load(start)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    n = len(xa)
    steps = max(1, epochs * math.ceil(n / batch))
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=.1)
    best, best_state, line = math.inf, None, ''
    for _ in range(epochs):
        net.train()
        order = torch.randperm(n, device=device)
        for at in range(0, n, batch):
            idx = order[at:at + batch]
            logits, value = net(xo[idx].float())
            loss = imitation(torch, logits, xa[idx]) + .5 * ((value - xr[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
        net.eval()
        with torch.no_grad():
            logits, value = net(vo.float())
            total = imitation(torch, logits, va).item()
            heads = [l.argmax(-1) for l in split(torch, logits)]
            near = [((heads[i] - va[:, i]).abs() <= 1).float().mean().item() for i in range(2)]
            turn = (heads[2] - va[:, 2]).abs()
            near.append((torch.minimum(turn, HEADS[2] - turn) <= 1).float().mean().item())
            fire = (heads[3] == va[:, 3]).float().mean().item()
        if total < best:
            best, best_state = total, {k: v.detach().clone() for k, v in net.state_dict().items()}
            line = (f'check loss {total:.3f}; within one step: speed x {near[0]:.0%}, speed z {near[1]:.0%}, heading '
                    f'{near[2]:.0%}; fire {fire:.0%}')
    net.load_state_dict(best_state)
    save(torch, {'net': net.state_dict()}, RUN / f'{name}.pt')
    export(net, RUN / f'{name}-policy.json', {'stage': name})
    print(f'  copied {n} decisions ({", ".join(f"{v} {k}" for k, v in kinds.items())}; {len(everything)} recorded): {line}',
          flush=True)
    return net


def blend(ours, practice, weaker):
    """What a driver is kept for: mostly our field, which is the one FRSim plays, and partly finding FUEL that lies
    elsewhere. Live FUEL never rolls just as the simulator's does, and one lucky check on our field alone (843, 828 on
    unseen tracks) would have shut out every driver that had learned to look for it. And partly playing our field with a
    weaker robot (weaker_robot), because the live one has scored less than the simulator's every time."""
    return round((1 - PRACTICE_WEIGHT - WEAKER_WEIGHT) * ours + PRACTICE_WEIGHT * practice + WEAKER_WEIGHT * weaker, 1)


def rules_now():
    """What a check score was scored with: the simulator, the code round the driver and the settings, as one short hash."""
    files = sorted([*NN.glob('frsim-*.mjs'), *NN.glob('frsim-live-*.json'), FOCUS, *(ROOT / 'js').glob('**/*.js')])
    digest = hashlib.sha256()
    for path in files:
        if not path.name.endswith('.test.mjs'):
            digest.update(path.read_bytes().replace(b'\r\n', b'\n'))
    return digest.hexdigest()[:12]


def put_best_in_place():
    """The new best driver, to where live matches read it; not in the middle of a live batch, which would play two
    drivers and record both as one. Returns whether one still waits."""
    if not BEST_POLICY.exists():
        return False
    if live_watch():
        return True
    part = SAVED.with_suffix('.part')
    shutil.copyfile(BEST_POLICY, part)
    part.replace(SAVED)
    BEST_POLICY.unlink()
    return False


def check_driver(path, workers, note, again=False):
    """Greedy play on the check seeds: on our field, on practice fields and with a weaker robot; the saved driver is
    replaced when this one beats it. Returns the first two scores. again: this is the saved driver, and the score it is
    known by is from other rules. That score stays until the new one is in: deleted first, a crash in those three minutes
    would have let any next driver replace it."""
    workers = workers_now(workers)
    result, other, weaker = (summary(collect(path, [{'seed': s, **job} for s in CHECK_SEEDS], False, workers))
                             for job in ({}, {'vary': True}, {'weaker': True}))
    if not result['n'] or not other['n'] or not weaker['n']:
        print(f'  check, {note}: no matches finished', flush=True)
        return None, None
    best = RUN / 'best.json'
    before = json.loads(best.read_text()).get('check', -math.inf) if best.exists() and not again else -math.inf
    score = blend(result['mean'], other['mean'], weaker['mean'])
    if score > before:
        saved = json.loads(Path(path).read_text(encoding='utf-8'))
        about = {'note': note, 'check': score, 'ours': result['mean'], 'practice': other['mean'], 'weaker': weaker['mean']}
        BEST_POLICY.write_text(json.dumps({**saved, **about}, separators=(',', ':')), encoding='utf-8')
        if put_best_in_place():
            print(f'  A live batch is running: the new driver waits in {BEST_POLICY.name} until it ends.', flush=True)
        weights = Path(path).with_name(Path(path).stem.removesuffix('-policy') + '.pt')
        if weights.exists():
            shutil.copyfile(weights, RUN / 'best.pt')
        part = best.with_suffix('.part')
        part.write_text(json.dumps({**about, 'by_phase': result['by_phase'], 'rules': rules_now()}))
        part.replace(best)
    print(f'  check, {note}: {result["mean"]} on our field, {other["mean"]} on practice fields, {weaker["mean"]} with a weaker robot, together {score} '
          f'(best {max(score, before)}{", saved" if score > before else ""}); takes {result["intaked"]} FUEL, drives empty '
          f'{result["empty_s"]} s a match; {result["by_phase"]}', flush=True)
    return result['mean'], other['mean']


def bc(args):
    import torch
    device = device_for(torch, args.cpu)
    clone(torch, device, args.top, args.epochs, args.batch, args.lr, args.gamma)
    check_driver(RUN / 'bc-policy.json', args.workers, 'copied the route')
    return 0


def dagger(args):
    """Correction rounds: the newest driver drives part of each match and the route answers every state it gets into."""
    import torch
    device = device_for(torch, args.cpu)
    log = RUN / 'dagger.jsonl'
    done = sum(1 for l in log.read_text().splitlines() if l.strip()) if log.exists() else 0
    for k in range(done + 1, done + args.rounds + 1):
        started = time.time()
        last = RUN / f'dagger{k - 1}-policy.json'
        policy = last if last.exists() else RUN / 'bc-policy.json'
        scores = record(args.matches, args.workers, 0., args.mix, policy, stage=f'dagger{k}')
        print(f'Round {k}: {len(scores)} shared matches, mean {statistics.fmean(scores):.0f}', flush=True)
        clone(torch, device, args.top, args.epochs, args.batch, args.lr, args.gamma, name=f'dagger{k}')
        score, _ = check_driver(RUN / f'dagger{k}-policy.json', args.workers, f'correction round {k}')
        with log.open('a') as f:
            f.write(json.dumps({'round': k, 'shared': round(statistics.fmean(scores), 1), 'check': score,
                                'minutes': round((time.time() - started) / 60, 1)}) + '\n')
    return 0


# ---------------------------------------------------------------------------------------------------- play

def vary_robot(rng=random):
    """A slightly different robot for one practice match. The simulator's is FRSim's as measured, but a driver trained on
    it alone learned moves that only paid there: round 20 scored 904 in the simulator and 614 live (2026-12-16). With
    every live error since found put in, the simulator still gave it 811. Some answer the sticks more sharply, and see
    themselves less steadily, than the usual one: live, round 432 turned back on itself half as often again as here, each
    turn was a fifth sharper, and the shots that cost were the 76 points between 981 and 905. The reach stays over
    0.68 m: the bumper holds FUEL 0.58 m away, and at 0.65 m round 348 scored 333, not 1,080."""
    intake = {'zone': {'ahead': round(rng.uniform(.68, .74), 3), 'side': round(rng.uniform(.46, .54), 3), 'height': .21,
                       'rate': round(rng.uniform(40, 60))}}
    return ['--frsim-intake', json.dumps(intake, separators=(',', ':')),
            '--frsim-drive', json.dumps({'stator': round(rng.uniform(34, 60), 1)}),
            '--live-flaws', json.dumps({'act_delay_s': round(rng.uniform(.12, .27), 3),
                                        'pose_noise_m': round(rng.uniform(.04, .10), 3),
                                        'speed_noise_mps': round(rng.uniform(.3, .8), 2),
                                        'heading_start_s': rng.choice([0, 0, 0, 1.2])}, separators=(',', ':'))]


def weaker_robot(seed):
    """One of three robots that reach less far, answer later or take FUEL in more slowly, the same for every driver."""
    ahead, side, rate, delay, blind = ((.685, .48, 45, .25, 0), (.70, .46, 60, .22, 1.2), (.69, .50, 40, .27, 0))[seed % 3]
    return ['--frsim-intake', json.dumps({'zone': {'ahead': ahead, 'side': side, 'height': .21, 'rate': rate}}),
            '--live-flaws', json.dumps({'act_delay_s': delay, 'heading_start_s': blind})]


def play(job, policy_path, explore, out_dir, seek=0.):
    """One match. job: a track; (track, True) for it on a practice field; or { seed, vary, weaker, moment, until, save, hz }."""
    job = job if isinstance(job, dict) else dict(zip(('seed', 'vary'), job)) if isinstance(job, tuple) else {'seed': job}
    seed, vary = job['seed'], job.get('vary', False)
    out = Path(out_dir) / f'r{seed}_{random.randrange(1 << 30)}.json'
    extra = (['--driver-policy', str(policy_path), '--rollout', str(out)] + (['--explore', '--explore-memory', str(EXPLORE_MEMORY)] if explore else [])
             + (['--vary', str(seed)] if vary else []) + (['--seek', str(seek)] if seek else [])
             + (['--moment', job['moment']] if job.get('moment') else []) + (['--until', str(round(job['until'] + COUNT_S, 2))] if job.get('until') else [])
             + (['--guide', str(job['guide'][0]), '--guide-until', str(job['guide'][1])] if job.get('guide') else [])
             + (['--late-auto', str(job['late'])] if job.get('late') else [])
             + (['--moments', str(job['save'])] if job.get('save') else []) + (vary_robot() if explore else [])
             + (weaker_robot(seed) if job.get('weaker') else []))
    with room_for_live_play():
        proc = subprocess.run(match_cmd(seed, extra), cwd=ROOT, capture_output=True, text=True,
                              env={**os.environ, 'SIM_HZ': str(job['hz'])} if job.get('hz') else None)
    if proc.returncode or not out.exists():
        return None
    data = json.loads(out.read_text())
    out.unlink(missing_ok=True)
    data.update(seed=seed, vary=vary, clip=bool(job.get('until')))
    sims = [s.get('sim') or {} for s in data['steps']]
    data['empty_s'] = round(sum(empty_drive(sims, k) for k in range(len(sims))) / 6, 1)
    data['intaked'] = sims[-1].get('intaked', 0) if sims else 0
    return data


def collect(policy_path, jobs, explore, workers, seek=0.):
    with tempfile.TemporaryDirectory(prefix='frsim-driver-') as tmp, ThreadPoolExecutor(workers) as pool:
        return [r for r in pool.map(lambda j: play(j, policy_path, explore, tmp, seek), jobs) if r]


def summary(results):
    if not results:
        return {'n': 0}
    phases = results[0].get('by_phase', {}).keys()
    return {'n': len(results), 'mean': round(statistics.fmean(r['final'] for r in results), 1),
            'sd': round(statistics.pstdev(r['final'] for r in results), 1),
            'empty_s': round(statistics.fmean(r.get('empty_s', 0) for r in results), 1),
            'intaked': round(statistics.fmean(r.get('intaked', 0) for r in results)),
            'by_phase': {p: round(statistics.fmean(r['by_phase'][p] for r in results)) for p in phases}}


def evaluate(args):
    seeds = HELD_OUT_SEEDS if args.seeds == 'held-out' else CHECK_SEEDS
    path = Path(args.policy) if args.policy else SAVED
    results = collect(path, [(s, args.practice) for s in seeds], False, workers_now(args.workers))
    s = summary(results)
    out = RUN / f'eval-{args.seeds}{"-practice" if args.practice else ""}-{path.stem}.json'
    RUN.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([{'seed': r['seed'], 'final': r['final'], 'by_phase': r['by_phase']} for r in results]),
                   encoding='utf-8')
    print(f'{path.name} on the {len(seeds)} {args.seeds} seeds: {s}')
    return 0


# ---------------------------------------------------------------------------------------------------- moments

def moments(args):
    """Moments from FRSim replays of blue 4414: the robot, its hopper and every FUEL, at each keyframe."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('replay_fuel', NN / 'frsim_replay_fuel.py')
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    MOMENTS.mkdir(parents=True, exist_ok=True)
    paths = [p for given in args.replays for p in (sorted(Path(given).glob('*.frcreplay')) if Path(given).is_dir() else [Path(given)])]
    added = 0
    for path in paths:
        if not path.exists():
            print(f'{path}: no such file. Give the path of a replay you saved, or a folder of them, such as your Downloads.')
            continue
        try:
            frames = list(replay.read_keyframes(path))
        except (ValueError, KeyError, IndexError, TypeError, struct.error) as error:
            print(f'{path.name}: skipped, {error}')
            continue
        score = next((f[2] for f in reversed(frames) if f[2]), 0)
        if '4414' not in path.name or score < args.least:
            print(f'{path.name}: skipped, ' + (f'blue scored {score}, under {args.least}' if '4414' in path.name else 'not a 4414 match'))
            continue
        out, starts = [], {}
        for t, phase, *_ in frames:
            starts.setdefault(phase, t)
        # Some replays begin with the 3 s countdown. A period's first keyframe comes up to 1.3 s into it, so the
        # promptest one gives the replay's clock.
        lead = min(starts[phase] - at for phase, at in PERIOD_STARTS.items() if phase in starts)
        for t, phase, score, words, fuel in frames:
            at = t - lead
            if phase not in ('transition', 'shift1', 'shift2', 'shift3', 'shift4', 'endgame') or at < 24:
                continue
            qx, qy, qz, qw = words[3:7]
            size = math.hypot(qx, qy, qz, qw) or 1.
            qx, qy, qz, qw = (v / size for v in (qx, qy, qz, qw))
            # The replays count 4414's shooter end as its front; this game, its intake end (frsim-lessons.mjs).
            yaw = math.atan2(2 * (qw * qy + qx * qz), 1 - 2 * (qy * qy + qx * qx)) + math.pi
            yaw = math.atan2(math.sin(yaw), math.cos(yaw))
            out.append({'t': round(at, 2), 'phase': phase, 'x': round(words[0] / 2000, 2), 'z': round(words[2] / 2000, 2),
                        'yaw': round(yaw, 2), 'hopper': int(words[13]),
                        'fuel': [[round(x, 2), round(z, 2)] for x, y, z in fuel if y < .12 and abs(x) < 8.3 and abs(z) < 4.1]})
        (MOMENTS / f'replay-{Path(path).stem}.json').write_text(json.dumps({'replay': Path(path).name, 'moments': out}))
        home = lambda m: sum(x < ZONE_LINE for x, _ in m['fuel'])
        if score >= LESSON_LEAST:
            LESSONS.mkdir(parents=True, exist_ok=True)
            done = subprocess.run(['node', '--import', (ROOT / 'tools/node-env.mjs').as_uri(), str(NN / 'frsim-lessons.mjs'),
                                   str(path), str(LESSONS / f'{path.stem}.json')], cwd=ROOT, capture_output=True, text=True)
            if done.returncode:
                print(f'{path.name}: no lessons, {done.stderr.strip().splitlines()[-1] if done.stderr else "unknown error"}')
        added += 1
        print(f'{path.name}: {score} points, {len(out)} moments; ' + ', '.join(
            f'{home(m)} FUEL at home and {m["hopper"]} aboard as {name} lights'
            for name, at in (('shift 2', 58), ('shift 4', 108)) for m in [min(out, key=lambda m: abs(m['t'] - at))]))
    print(f'{added} replay{"" if added == 1 else "s"} added.'
          + (' Training starts some of its practice from them from its next round on.' if added else ''))
    return 0 if added else 1


def load_lessons():
    """Every lesson: one list of steps per match, and one for its mirrored opening."""
    out = []
    for path in sorted(LESSONS.glob('*.json')) if LESSONS.exists() else []:
        try:
            out += [m for m in json.loads(path.read_text()) if m['steps'] and len(m['steps'][0]['obs']) == OBS_DIM]
        except ValueError:
            continue  # being written
    return out


def judge_lessons(torch, net, lessons, args, device, shape, spread):
    """How much better than the driver's own critic expects each moment of the players' matches turned out, in the
    spread of the driver's own surprises this round: (observations, actions, weights 0-LESSON_CAP, match times)."""
    obs = torch.tensor([s['obs'] for m in lessons for s in m['steps']], dtype=torch.float32, device=device)
    acts = torch.tensor([s['action'] for m in lessons for s in m['steps']], dtype=torch.long, device=device)
    with torch.no_grad():
        values = net(obs)[1]
    better, at = [], 0
    for m in lessons:
        n = len(m['steps'])
        adv, _ = gae(step_rewards(m['steps'], m['final'], shape, args.gamma, m['cut']), values[at:at + n].tolist(),
                     args.gamma, args.lam, values[at + n - 1].item() if m['cut'] else 0.)
        better += adv
        at += n
    better = torch.tensor(better, dtype=torch.float32, device=device) / (spread + 1e-8)
    # Good players beat the driver's expectations nearly everywhere at first (83-97% of moments), and learning from all
    # of it would be copying them. Only their standout moments count, and only above what the driver would manage.
    bar = max(0., torch.quantile(better, 1 - LESSON_SHARE).item())
    weights = (better - bar).clamp(0, LESSON_CAP)
    return obs, acts, weights, [s['match_t'] for m in lessons for s in m['steps']]


def clips(rnd, count):
    """Practice from saved moments: a dark shift and the light after it, a light, or End Game. A third from replays."""
    banks = {kind: [] for kind in ('own', 'replay')}
    for path in sorted(MOMENTS.glob('*.json')) if MOMENTS.exists() else []:
        try:
            times = [m['t'] for m in json.loads(path.read_text())['moments']]
        except ValueError:
            continue  # being written
        if times:
            banks['replay' if path.name.startswith('replay-') else 'own'].append((path, times))
    if not banks['own'] and not banks['replay']:
        return []
    jobs = []
    for _ in range(count):
        kind = rnd.random()
        lit = rnd.choice((58, 108))
        start, until = ((lit - 25 + 3 * rnd.random(), lit + 27) if kind < .45 else (lit - 4 * rnd.random(), lit + 27)
                        if kind < .6 else (126 + 8 * rnd.random(), 163))
        bank = banks['replay'] if banks['replay'] and (rnd.random() < .35 or not banks['own']) else banks['own']
        path, times = rnd.choice(bank)
        index = min(range(len(times)), key=lambda k: abs(times[k] - start))
        # From a player's own moment, every other time, the player drives on for a while first (GuidedStart).
        player = LESSONS / path.name.removeprefix('replay-')
        guided = bank is banks['replay'] and player.exists() and rnd.random() < .5
        jobs.append({'seed': rnd.choice(TRAIN_SEEDS), 'moment': f'{path}#{index}', 'until': until, 'hz': PRACTICE_HZ,
                     **({'guide': (player, round(times[index] + rnd.uniform(3, 15), 1))} if guided else {})})
    return jobs


@functools.lru_cache(maxsize=None)
def opening_points(path):
    """What a player had when the last shot of the transition had been counted."""
    with contextlib.suppress(ValueError, KeyError, IndexError):
        steps = json.loads(Path(path).read_text())[0]['steps']
        return max(s['sim']['fuel'] for s in steps if s['match_t'] is not None and s['match_t'] <= 37.4)
    return 0


def openings(rnd, count):
    """AUTO and the transition by themselves. In a quarter of them a player's path drives the first seconds (GuidedStart):
    one of the two best openings every other time, any player's the rest. In another quarter the driver plays AUTO at home
    as it plays late in shift 2 (frsim-practice.mjs LateShift)."""
    players = sorted(LESSONS.glob('*.json')) if LESSONS.exists() else []
    best = sorted(players, key=opening_points, reverse=True)[:2]

    def begun(k):
        if k % 4 == 1 and players:
            return {'guide': (rnd.choice(best if k % 8 == 1 else players), round(rnd.uniform(3, 20), 1))}
        return {'late': round(rnd.uniform(9, 20), 1)} if k % 4 == 3 else {}
    return [{'seed': s, 'until': round(rnd.uniform(*OPENING_ENDS), 1), 'hz': PRACTICE_HZ, **begun(k)}
            for k, s in enumerate(rnd.sample(TRAIN_SEEDS, count))]


# ---------------------------------------------------------------------------------------------------- ppo

def ppo_update(torch, net, opt, rollouts, args, device, shape=1., lessons=None, pull=0.):
    rollouts = [r for r in rollouts if r['steps']]
    f = torch.nn.functional
    obs = torch.tensor([s['obs'] for r in rollouts for s in r['steps']], dtype=torch.float32, device=device)
    acts = torch.tensor([s['action'] for r in rollouts for s in r['steps']], dtype=torch.long, device=device)
    tried = torch.tensor([s.get('by') == 'seek' for r in rollouts for s in r['steps']], device=device)

    def judge(x, a):
        """Log-probability of the choices, their spread, and the points to come."""
        logits, value = net(x)
        logs = [f.log_softmax(l, -1) for l in split(torch, logits)]
        logp = sum(l.gather(-1, a[:, i:i + 1]).squeeze(-1) for i, l in enumerate(logs))
        return logp, sum(-(l.exp() * l).sum(-1) for l in logs), value

    with torch.no_grad():
        old_logp, _, values = judge(obs, acts)
    advs, rets, at = [], [], 0
    for r in rollouts:
        n = len(r['steps'])
        adv, ret = gae(step_rewards(r['steps'], r['final'], shape, args.gamma, r['cut']), values[at:at + n].tolist(),
                       args.gamma, args.lam, values[at + n - 1].item() if r['cut'] else 0.)
        advs += adv
        rets += ret
        at += n
    # The last steps of a match that was cut short fired FUEL nobody counted: they teach neither the driver nor the critic.
    counted = torch.tensor([not r['cut'] or s['t'] <= r['steps'][-1]['t'] - COUNT_S for r in rollouts for s in r['steps']], device=device)
    obs, acts, tried, old_logp, values = (x[counted] for x in (obs, acts, tried, old_logp, values))
    advs = torch.tensor(advs, dtype=torch.float32, device=device)[counted]
    rets = torch.tensor(rets, dtype=torch.float32, device=device)[counted]
    explained = 1 - ((rets - values).var() / (rets.var() + 1e-8)).item()
    taught = {}
    if lessons and not args.value_only:
        lesson_obs, lesson_acts, better, times = judge_lessons(torch, net, lessons, args, device, shape, advs.std())
        taught = {name: round((better[[a <= t < b for t in times]] > 0).float().mean().item(), 2)
                  for name, (a, b) in {'auto': (0, 20), 'transition': (23, 33), 'shift1': (33, 58), 'shift2': (58, 83),
                                       'shift3': (83, 108), 'shift4': (108, 133), 'endgame': (133, 163)}.items()}
        taught['weight'] = round(better.mean().item(), 3)
    advs = (advs - advs.mean()) / (advs.std() + 1e-8)
    n, stats, stopped = len(acts), [], args.value_only
    for _ in range(args.epochs):
        for idx in torch.randperm(n, device=device).split(args.minibatch):
            logp, ent, value = judge(obs[idx], acts[idx])
            own, pile = ~tried[idx], tried[idx]
            loss = args.vf_coef * ((value - rets[idx]) ** 2).mean()
            ratio = torch.exp(logp - old_logp[idx])
            kl = ((ratio - 1) - (logp - old_logp[idx]))[own].mean().item()
            # Once this round has moved the driver far enough, only the critic keeps learning.
            stopped = stopped or kl > args.target_kl
            if not stopped:
                a = advs[idx]
                gain = torch.min(ratio * a, torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * a)
                loss = loss - gain[own].mean() - args.ent_coef * ent[own].mean()
                if pile.any():
                    # A turn at a pile wasn't the driver's choice, so it only teaches what turned out better than expected.
                    loss = loss - args.seek_coef * (a.clamp(0, 3) * logp)[pile].sum() / len(idx)
                if taught and pull:
                    # Where a player did better than the driver expects to: a nudge toward how they drove. Whether to
                    # fire stays the driver's (the replays don't show a held trigger).
                    pick = torch.randint(len(better), (args.minibatch // 4,), device=device)
                    drive = sum(f.log_softmax(l, -1).gather(-1, lesson_acts[pick, i:i + 1]).squeeze(-1)
                                for i, l in enumerate(split(torch, net(lesson_obs[pick])[0])[:3]))
                    loss = loss - pull * (better[pick] * drive).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), .5)
            opt.step()
            stats.append((ent.mean().item(), kl, ((ratio - 1).abs() > args.clip)[own].float().mean().item()))
    ent, _, clipped = (statistics.fmean(s[i] for s in stats) for i in range(3))
    return {'decisions': n, 'entropy': round(ent, 3), 'kl': round(stats[-1][1], 4), 'clipped': round(clipped, 3),
            'explained': round(explained, 3), 'tried': round(tried.float().mean().item(), 3),
            'paid': round((advs[tried] > 0).float().mean().item(), 3) if tried.any() else None, 'taught': taught}


def ppo(args):
    import torch
    device = device_for(torch, args.cpu)
    net = build(torch).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    ckpt = RUN / 'ppo.pt'
    state = {'round': 0}
    if ckpt.exists() and not args.restart:
        saved = torch.load(ckpt, map_location=device)
        net.load_state_dict(saved['net'])
        opt.load_state_dict(saved['opt'])
        for group in opt.param_groups:
            group['lr'] = args.lr  # this run's, not the saved one
        state = saved['state']
    else:
        state['round'] = args.first_round
        start = Path(args.start) if args.start else RUN / 'best.pt'
        net.load(torch.load(start, map_location=device)['net'])
        print(f'Starting from {start.name}.', flush=True)
    current = RUN / 'ppo-current-policy.json'
    export(net, current, {'stage': 'ppo'})
    save(torch, {'net': net.state_dict()}, RUN / 'ppo-current.pt')     # the weights a check of it saves
    print(f'PPO on {device}, round {state["round"]}.', flush=True)
    best = RUN / 'best.json'
    if best.exists() and SAVED.exists() and json.loads(best.read_text()).get('rules') != rules_now():
        # Scores from other rules don't compare: on 2026-12-17 a 1,057 from before would have kept out a 1,028.
        print('The simulator or the settings changed since the saved driver was checked. Checking it again.', flush=True)
        check_driver(SAVED, args.workers, json.loads(SAVED.read_text(encoding='utf-8')).get('note', 'the saved driver'), again=True)
    if state['round'] == 0:
        check_driver(current, args.workers, 'before')
    rnd = random.Random(args.seed + state['round'])
    for _ in range(args.rounds):
        started = time.time()
        state['round'] += 1
        workers = workers_now(args.workers)
        # Whole matches, some on practice fields; ours also save the moments later clips start from (a ring of 60).
        MOMENTS.mkdir(parents=True, exist_ok=True)
        practice = round(args.matches * args.practice)
        jobs = [{'seed': s, 'vary': k < practice, 'hz': PRACTICE_HZ,
                 **({} if k < practice else {'save': MOMENTS / f'own-{(state["round"] * args.matches + k) % 60}.json'})}
                for k, s in enumerate(rnd.sample(TRAIN_SEEDS, args.matches))]
        jobs += clips(rnd, args.clips) + openings(rnd, args.openings)
        rollouts = collect(current, jobs, True, workers, args.seek)
        if not rollouts:
            print('No rollouts: check that the simulator runs.', flush=True)
            return 1
        args.value_only = state['round'] <= args.value_rounds
        shape = args.shape_fade ** state['round']
        stats = ppo_update(torch, net, opt, rollouts, args, device, shape, load_lessons() if args.lesson_coef else None,
                           args.lesson_coef * args.lesson_fade ** max(0, state['round'] - args.lesson_from))
        export(net, current, {'stage': 'ppo', 'round': state['round']})
        save(torch, {'net': net.state_dict()}, RUN / 'ppo-current.pt')
        save(torch, {'net': net.state_dict(), 'opt': opt.state_dict(), 'state': state}, ckpt)
        normal, varied = (summary([r for r in rollouts if r['vary'] == v and not r['clip']]) for v in (False, True))
        line = {'round': state['round'], 'score': normal.get('mean'), 'practice': varied.get('mean'),
                'empty_s': normal.get('empty_s'), 'matches': len(rollouts), 'clips': sum(r['clip'] for r in rollouts), 'workers': workers,
                'value_only': args.value_only, 'shape': round(shape, 3), **stats}
        print(f'Round {line["round"]}: exploring {line["score"]} on our field, {line["practice"]} on practice fields'
              f'{" (value only)" if args.value_only else ""}; moved {stats["kl"]}, critic explains {stats["explained"]:.0%}, '
              f'players and piles drove {stats["tried"]:.1%} of the time, {stats["paid"] or 0:.0%} of it paid; '
              + (f'learns from {stats["taught"]} of the players\' moments; ' if stats['taught'] else '')
              + f'{(time.time() - started) / 60:.1f} min', flush=True)
        if state['round'] % args.eval_every == 0:
            line['check'], line['check_practice'] = check_driver(current, workers, f'PPO round {state["round"]}')
        line['minutes'] = round((time.time() - started) / 60, 1)
        with (RUN / 'ppo.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(line) + '\n')
        put_best_in_place()
    return 0


def report(args):
    best = RUN / 'best.json'
    if best.exists():
        b = json.loads(best.read_text())
        print(f'Best driver ({b["note"]}): {b.get("ours", b["check"])} on our field, {b.get("practice", "-")} on practice fields, '
              f'{b.get("weaker", "-")} with a weaker robot; '
              f'saved as tools/nn/{SAVED.name}')
        print(f'  by period {b["by_phase"]}')
        if b.get('rules') != rules_now():
            print('  (scored before the simulator or the settings last changed: `ppo` checks it again first)')
    for name, label in (('dagger.jsonl', 'correction rounds'), ('ppo.jsonl', 'PPO rounds')):
        path = RUN / name
        if not path.exists():
            continue
        lines = [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]
        print(f'{len(lines)} {label}:')
        for l in lines[-12:]:
            print(f'  {l["round"]:4}: ' + (f'shared {l["shared"]:.0f}' if 'shared' in l else f'exploring {l["score"]:.0f}' + (f', practice {l["practice"]:.0f}' if l.get('practice') else ''))
                  + (f', check {l["check"]:.0f}' if l.get('check') else '')
                  + (f' (practice {l["check_practice"]:.0f})' if l.get('check_practice') else ''))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)

    def command(name, text):
        c = sub.add_parser(name, help=text)
        c.add_argument('--workers', type=int, default=16)
        c.add_argument('--cpu', action='store_true')
        return c

    def copying(c):
        c.add_argument('--top', type=float, default=.6, help="share of the route's own matches to copy, best first")
        c.add_argument('--epochs', type=int, default=20)
        c.add_argument('--batch', type=int, default=4096)
        c.add_argument('--lr', type=float, default=2e-3)
        c.add_argument('--gamma', type=float, default=.993, help='per decision (1/6 s): looks about 24 s ahead')

    d = command('demos', 'record matches with the route answering every frame')
    d.add_argument('--matches', type=int, default=300)
    d.add_argument('--perturb', type=float, default=0., help='knocks off the route per second')
    d.add_argument('--mix', type=float, default=0., help='share of each match the learned driver drives')
    d.add_argument('--policy', default='', help='the driver for --mix (default: the saved one)')
    copying(command('bc', 'copy the demonstrations'))
    g = command('dagger', 'correction rounds: the driver drives, the route answers, retrain')
    copying(g)
    g.add_argument('--rounds', type=int, default=6)
    g.add_argument('--matches', type=int, default=150)
    g.add_argument('--mix', type=float, default=.6, help='share of each match the driver drives')
    e = command('eval', 'greedy play on unseen tracks')
    e.add_argument('--seeds', choices=['held-out', 'check'], default='held-out')
    e.add_argument('--practice', action='store_true', help='the same tracks on practice fields')
    e.add_argument('--policy', default='')
    m = command('moments', 'take practice moments from FRSim replays of blue 4414')
    m.add_argument('replays', nargs='+', help='replay files, or folders of them')
    m.add_argument('--least', type=int, default=800, help='skip matches in which blue scored less')
    r = command('ppo', 'learn by playing')
    r.add_argument('--rounds', type=int, default=200)
    r.add_argument('--matches', type=int, default=48, help='whole matches a round')
    r.add_argument('--clips', type=int, default=72, help='and clips from saved moments')
    r.add_argument('--openings', type=int, default=48, help='and openings by themselves, half of them begun by a player or as late in shift 2')
    r.add_argument('--eval-every', type=int, default=12, help='rounds between checks (a check takes as long as two rounds)')
    r.add_argument('--value-rounds', type=int, default=3, help='first rounds train the value head only')
    r.add_argument('--start', default='', help='weights to start from (default: runs/driver/best.pt)')
    r.add_argument('--first-round', type=int, default=0, help='with --start: the round those weights had reached')
    r.add_argument('--practice', type=float, default=.5, help='share of the matches on practice fields')
    r.add_argument('--seek', type=float, default=0, help='seconds between turns at a pile of its choosing (0: none; 28 until round 138, when it found piles by itself and they cost more than they taught)')
    r.add_argument('--seek-coef', type=float, default=.08, help='how strongly a turn that paid is learned')
    r.add_argument('--lesson-coef', type=float, default=0., help="how strongly players' better moments draw it (0: not at all; .03 cost 38 points)")
    r.add_argument('--lesson-fade', type=float, default=.99, help='what is left of that after each round')
    r.add_argument('--lesson-from', type=int, default=0, help='the round the fading starts from')
    r.add_argument('--shape-fade', type=float, default=.985, help='what is left of every reward but the points, per round')
    r.add_argument('--lr', type=float, default=3.5e-4)
    r.add_argument('--gamma', type=float, default=.997, help='per decision (1/6 s): looks about 55 s ahead, a dark shift and the lit one after')
    r.add_argument('--lam', type=float, default=.97)
    r.add_argument('--clip', type=float, default=.15)
    r.add_argument('--epochs', type=int, default=5)
    r.add_argument('--target-kl', type=float, default=.02, help='how far one round may move the driver')
    r.add_argument('--minibatch', type=int, default=4096)
    r.add_argument('--vf-coef', type=float, default=.5)
    r.add_argument('--ent-coef', type=float, default=.001)
    r.add_argument('--seed', type=int, default=1)
    r.add_argument('--restart', action='store_true')
    command('report', 'what has been trained so far')
    args = p.parse_args(argv)
    RUN.mkdir(parents=True, exist_ok=True)
    return {'demos': demos, 'bc': bc, 'dagger': dagger, 'eval': evaluate, 'moments': moments, 'ppo': ppo, 'report': report}[args.command](args)


if __name__ == '__main__':
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    # PyTorch's CUDA teardown segfaults on this Python after everything is saved (exit 139); skip it.
    os._exit(code or 0)

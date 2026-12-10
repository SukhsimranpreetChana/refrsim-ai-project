"""Teach the seeing AI from its best matches: the cross-entropy method on its decision weights, in live mode.

The seeing AI (frsim-transfer.mjs --adaptive-cycles) drives from what the robot sees, with no route. What it
trades off (how much a trip must gain, how fast it sweeps, when it heads home, when it shoots or passes) is a
set of weights (BRAIN_WEIGHTS in frsim-adaptive-cycles.mjs, with their ranges).

Each generation plays a population of weight sets drawn around the current ones, all on the same seeds so the
field's luck is shared, in live mode (FRSim's measured flaws). It keeps the best fifth by score, drops the
rest, and moves the weights and their spread toward what the best used. A single match swings by about 55-70,
so one match decides nothing; the population does. Every few generations the current weights are checked on
24 fixed seeds, and saved to frsim-brain.json only when they beat the best check so far: what's saved never
gets worse on those seeds.

  py tools/nn/frsim-learn.py --generations 8            # continue (or start) learning
  py tools/nn/frsim-learn.py --report                    # what it has learned so far

State: runs/brain/learn-state.json, one line a generation in runs/brain/learn-history.jsonl. While a live
batch (frsim-train.py) runs, it plays at most 4 matches at a time.
"""
import argparse
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NN = ROOT / 'tools' / 'nn'
STATE = ROOT / 'runs' / 'brain' / 'learn-state.json'
HISTORY = ROOT / 'runs' / 'brain' / 'learn-history.jsonl'
SAVED = NN / 'frsim-brain.json'
SEED_POOL = list(range(80001, 82001))       # training seeds, a new set each generation
CHECK_SEEDS = list(range(72601, 72625))    # the fixed check (the same 24 the route scores 699 on)
LIVE_BATCH_WORKERS = 4


def brain_schema():
    """BRAIN_WEIGHTS from the JS module: {name: [default, min, max]}."""
    script = ("import('./tools/nn/frsim-adaptive-cycles.mjs').then(m => "
              "process.stdout.write(JSON.stringify(m.BRAIN_WEIGHTS)))")
    out = subprocess.run(['node', '--import', './tools/node-env.mjs', '-e', script], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def match_command(seed, weights):
    return ['node', '--import', (ROOT / 'tools/node-env.mjs').as_uri(), str(NN / 'frsim-transfer.mjs'),
            '--benchmark', '--solo-feed', '--drive', 'analog', '--adaptive-cycles', '--pose=-3.7415,-3.414,-.2803',
            '--policy', str(ROOT / 'js/nn/shared/all-robot-model.json'),
            '--adapter', str(NN / 'frsim-4414-transfer-heads.json'), '--seed', str(seed),
            '--delay-frame', '--hopper-occlusion', '--live',
            '--brain-weights', json.dumps(weights, separators=(',', ':'))]


def play(seed, weights):
    """One live-mode match: (FUEL scored, by period) or None if it failed."""
    proc = subprocess.run(match_command(seed, weights), cwd=ROOT, capture_output=True, text=True)
    line = next((l for l in reversed(proc.stdout.splitlines()) if l.startswith('{')), None)
    if proc.returncode or not line:
        return None
    reward = json.loads(line)['reward']
    return reward['robot_fuel'], reward['fuel_by_phase']


def live_batch_running():
    """Whether a live batch (frsim-train.py) is running on this PC."""
    if os.name != 'nt':
        out = subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout
    else:
        query = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe' or Name='py.exe' or Name='pythonw.exe'\" "
                 "| ForEach-Object { $_.CommandLine }")
        out = subprocess.run(['powershell', '-NoProfile', '-Command', query], capture_output=True, text=True).stdout
    return 'frsim-train.py' in out


def sample(mean, spread, schema, rnd):
    weights = {}
    for name, (_, low, high) in schema.items():
        weights[name] = round(min(high, max(low, rnd.gauss(mean[name], spread[name]))), 4)
    return weights


def update(mean, spread, elite, schema, rate=.7, floor=.03):
    """Move the mean and spread toward the elite's (the best matches' weights), keeping some spread."""
    new_mean, new_spread = {}, {}
    for name, (_, low, high) in schema.items():
        values = [w[name] for w in elite]
        target = statistics.fmean(values)
        deviation = statistics.pstdev(values) if len(values) > 1 else spread[name]
        new_mean[name] = round(min(high, max(low, (1 - rate) * mean[name] + rate * target)), 4)
        new_spread[name] = round(max(floor * (high - low), (1 - rate) * spread[name] + rate * deviation), 4)
    return new_mean, new_spread


def fresh_state(schema, start=None):
    mean = {name: value for name, (value, _, _) in schema.items()}
    mean.update(start or {})
    # A switch (0..1, read as on above 0.5) needs a wide spread, or no weight set ever tries the other side.
    spread = {name: .5 if (low, high) == (0, 1) and value in (0, 1) else round(.15 * (high - low), 4)
              for name, (value, low, high) in schema.items()}
    return {'generation': 0, 'mean': mean, 'spread': spread, 'best_check': None, 'checks': []}


def evaluate(population, seeds, workers):
    """Every weight set on every seed: list of (weights, mean score, scores, periods)."""
    jobs = [(i, seed) for i in range(len(population)) for seed in seeds]
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda job: play(job[1], population[job[0]]), jobs))
    out = []
    for i, weights in enumerate(population):
        mine = [r for (j, _), r in zip(jobs, results) if j == i and r is not None]
        scores = [s for s, _ in mine]
        periods = {p: statistics.fmean(r[1][p] for r in mine) for p in mine[0][1]} if mine else {}
        out.append((weights, statistics.fmean(scores) if scores else -math.inf, scores, periods))
    return out


def check(state, weights, workers):
    """The current weights on the 24 fixed seeds; saved to frsim-brain.json if it's the best check yet."""
    (_, score, scores, periods), = evaluate([weights], CHECK_SEEDS, workers)
    entry = {'generation': state['generation'], 'score': round(score, 1),
             'periods': {p: round(v) for p, v in periods.items()}, 'weights': weights}
    state['checks'].append({k: v for k, v in entry.items() if k != 'weights'})
    best = state['best_check']
    if best is None or score > best['score']:
        state['best_check'] = entry
        SAVED.write_text(json.dumps({
            'about': 'The seeing AI\'s decision weights, as frsim-learn.py last improved them: the best mean '
                     'score on its 24 check seeds in live mode. --brain-weights tools/nn/frsim-brain.json plays them.',
            'generation': entry['generation'], 'check_score': entry['score'], 'check_periods': entry['periods'],
            'weights': weights}, indent=2) + '\n', encoding='utf-8')
    return entry


def learn(args):
    schema = brain_schema()
    state = json.loads(STATE.read_text()) if STATE.exists() and not args.restart else fresh_state(
        schema, json.loads(args.start) if args.start else None)
    STATE.parent.mkdir(parents=True, exist_ok=True)
    if args.restart and HISTORY.exists():
        HISTORY.rename(HISTORY.with_name(f'learn-history-{time.strftime("%Y%m%d-%H%M%S")}.jsonl'))
    rnd = random.Random(args.seed + state['generation'])
    if state['best_check'] is None:
        workers = LIVE_BATCH_WORKERS if live_batch_running() else args.workers
        entry = check(state, state['mean'], workers)
        print(f'Starting point on the {len(CHECK_SEEDS)} check seeds: {entry["score"]:.0f}', flush=True)
        STATE.write_text(json.dumps(state, indent=1))
    for _ in range(args.generations):
        started = time.time()
        gen = state['generation'] + 1
        workers = LIVE_BATCH_WORKERS if live_batch_running() else args.workers
        start = (gen * args.seeds) % len(SEED_POOL)
        seeds = SEED_POOL[start:start + args.seeds]
        population = [dict(state['mean'])] + [sample(state['mean'], state['spread'], schema, rnd)
                                              for _ in range(args.population - 1)]
        results = sorted(evaluate(population, seeds, workers), key=lambda r: -r[1])
        elite = results[:max(2, round(args.elite * len(results)))]
        mean_score = next(score for w, score, _, _ in results if w is population[0])
        state['mean'], state['spread'] = update(state['mean'], state['spread'], [w for w, *_ in elite], schema)
        state['generation'] = gen
        line = {'generation': gen, 'seeds': seeds, 'workers': workers, 'minutes': round((time.time() - started) / 60, 1),
                'mean_weights_score': round(mean_score, 1), 'best': round(results[0][1], 1),
                'elite': round(statistics.fmean(s for _, s, _, _ in elite), 1),
                'population': round(statistics.fmean(s for _, s, _, _ in results if s > -math.inf), 1),
                'mean': state['mean']}
        print(f'Generation {gen}: the current weights {mean_score:.0f}, best {results[0][1]:.0f}, '
              f'the kept fifth {line["elite"]:.0f}, all {line["population"]:.0f} '
              f'({len(population)} weight sets x {len(seeds)} seeds, {line["minutes"]} min, {workers} at a time)', flush=True)
        if gen % args.check_every == 0:
            entry = check(state, state['mean'], workers)
            best = state['best_check']
            print(f'  check, {len(CHECK_SEEDS)} seeds: {entry["score"]:.0f} (best so far {best["score"]:.0f}, '
                  f'generation {best["generation"]})', flush=True)
            line['check'] = entry['score']
        with HISTORY.open('a', encoding='utf-8') as f:
            f.write(json.dumps(line) + '\n')
        STATE.write_text(json.dumps(state, indent=1))
    return 0


def report():
    if not STATE.exists():
        print('Nothing learned yet: py tools/nn/frsim-learn.py --generations 8')
        return 0
    state = json.loads(STATE.read_text())
    schema = brain_schema()
    print(f'{state["generation"]} generations.')
    for c in state['checks']:
        print(f'  check after generation {c["generation"]:3}: {c["score"]:6.1f}  ' +
              ' '.join(f'{p} {v}' for p, v in c['periods'].items()))
    best = state['best_check']
    if best:
        print(f'Saved in frsim-brain.json: generation {best["generation"]}, {best["score"]:.0f} on the check seeds.')
        moved = sorted(schema, key=lambda n: -abs(best['weights'][n] - schema[n][0]) / (schema[n][2] - schema[n][1]))
        print('  Furthest from the hand-set weights:')
        for name in moved[:8]:
            print(f'    {name:20} {schema[name][0]:7.3f} -> {best["weights"][name]:7.3f}')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--generations', type=int, default=8)
    parser.add_argument('--population', type=int, default=24, help='weight sets a generation (the first is the current one)')
    parser.add_argument('--seeds', type=int, default=4, help='seeds each weight set plays, shared within a generation')
    parser.add_argument('--elite', type=float, default=.2, help='share of the population kept')
    parser.add_argument('--check-every', type=int, default=2)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--start', help='JSON weights to start from instead of the hand-set ones')
    parser.add_argument('--restart', action='store_true', help='forget what was learned and start again')
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args(argv)
    return report() if args.report else learn(args)


if __name__ == '__main__':
    sys.exit(main())

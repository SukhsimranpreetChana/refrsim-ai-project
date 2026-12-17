"""Champion/challenger trainer for the live FRSim 4414 driver.

Why this exists: every past improvement was judged on one match and then became the default.
One match varies by about +/-60 personal FUEL, and project-simulator gains often do not carry over
to FRSim. So a 549-point controller was replaced by one that scored 145. This trainer:

* pins the best controller as the champion (a git commit plus parameter overrides),
* tries challengers (curated ideas first, then random parameter mutations) in live FRSim matches,
  or in the project simulator as a cheap screen,
* promotes a challenger only after several matches beat the champion's recent average.

It also trains one model on its own: `focus` plays the current code with the settings in
frsim-focus.json in every match, with no champion and no challengers, and reports its record.

    python tools/nn/frsim-train.py status
    python tools/nn/frsim-train.py focus --screen 0,0,2560,1384 --matches 20 --target 700
    python tools/nn/frsim-train.py focus --report --target 700
    python tools/nn/frsim-train.py focus --sim
    python tools/nn/frsim-train.py play --screen 0,0,2560,1384
    python tools/nn/frsim-train.py live --screen 0,0,2560,1384 --matches 20
    python tools/nn/frsim-train.py sim --rounds 3 --workers 8
    python tools/nn/frsim-train.py analyze runs/frsim-4414-stockpile-live.jsonl
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CHAMPION_FILE = HERE / 'frsim-champion.json'
SEEDS_FILE = HERE / 'frsim-trainer-seeds.json'
FOCUS_FILE = HERE / 'frsim-focus.json'
TRAINER_DIR = ROOT / 'runs' / 'trainer'
HISTORY_FILE = TRAINER_DIR / 'history.jsonl'
STATE_FILE = TRAINER_DIR / 'state.json'
CHECKPOINT = Path('js/nn/shared/all-robot-model.json')
TARGET_FUEL = 1000
# `focus --target`: a batch stops once its matches put the model clearly above or below the target.
# Matches vary by about 55 FUEL (the two 20-match batches of 2026-12-09: 58 and 54), so the spread used
# is never below FOCUS_SPREAD_FLOOR, and a verdict needs FOCUS_LEAST matches. One-sided 95%.
FOCUS_SPREAD_FLOOR = 45.
FOCUS_LEAST = 4
FOCUS_Z = 1.645
# One robot's FUEL in a 160 s match; the 1,251-point expert replay is half of this.
PLAUSIBLE_MAX = 2400
# A real HUD alliance total changes dozens of times; a frozen misread does not change at all.
MIN_HUD_SCORE_CHANGES = 5
# A final HUD score more than this above the last one read in the match, with no results screen, is a misread
# from after the HUD went (frsim-match.py's POST_END_CREDIT_MAX).
POST_END_CREDIT_MAX = 70
# Logs from before its reads after the buzzer were kept (2026-12-14) are judged as they were then.
OLD_POST_END_CREDIT_MAX = 30
# The HUD goes about 1.5-2.5 s after the match; later reads are of the menu. From POST_END_HUD_S on, only a small step up
# is the score still.
POST_END_READS_S = 3.
POST_END_HUD_S = 1.35
POST_END_STEP = 16
CODE_PATHS = ['js', 'tools/nn', 'tools/node-env.mjs', 'tools/resolve-hook.mjs', 'tools/headless.mjs', 'package.json']
# Live left-trench start used by the 549-point match; the simulator benchmark starts there too.
SIM_POSE = '-3.757,-3.637,-1.583'
SIM_SEEDS = (72601, 72602, 72603, 72604, 72605, 72606, 72607, 72608)
# `focus --sim`: the focus model in the simulator's live mode (frsim-transfer.mjs --live), on these seeds.
FOCUS_SIM_SEEDS = tuple(range(72601, 72617))
# 40 seeds no learner checks on (frsim-learn.py checks on 72601-72624): for settings a learner picked
HELD_OUT_SEEDS = tuple(range(72625, 72665))

# Approximate personal FUEL by period in the 1,242-point official 4414 solo replay, and a 1,000 plan.
EXPERT_BY_PERIOD = {'auto': 155, 'transition': 53, 'shift1': 60, 'shift2': 309, 'shift3': 56, 'shift4': 306,
                    'endgame': 303}
PLAN_1000 = {'auto': 120, 'transition': 50, 'shift1': 25, 'shift2': 250, 'shift3': 25, 'shift4': 250,
             'endgame': 280}
PERIOD_SECONDS = {'auto': 20, 'transition': 10, 'shift1': 25, 'shift2': 25, 'shift3': 25, 'shift4': 25,
                  'endgame': 30}
# Our HUB is dark in shifts 1 and 3. FUEL already on its way still scores for 3 s after the light goes
# off (FRSim books those points in the dark shift), but the live HUD's score can't be read while our
# HUB is dark: it stands still through the whole shift. So the logs can't split a lit period's points
# from the grace after it, and per-period comparisons count each dark shift with the lit period before.
DARK_SHIFTS = {'shift1': 'transition', 'shift3': 'shift2'}


def fold_grace(points):
    """Points per period with shift 1 counted in the transition and shift 3 in shift 2."""
    out = {period: points.get(period, 0) or 0 for period in PERIOD_SECONDS}
    for dark, lit in DARK_SHIFTS.items():
        out[lit] += out[dark]
        out[dark] = 0
    return out


# ---------------------------------------------------------------- storage

def load_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except FileNotFoundError:
        return default


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def append_history(row):
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with HISTORY_FILE.open('a', encoding='utf-8') as file:
        file.write(json.dumps(row, separators=(',', ':')) + '\n')


def read_history():
    if not HISTORY_FILE.exists():
        return []
    rows = []
    for line in HISTORY_FILE.read_text(encoding='utf-8').splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


# Trainer bookkeeping, docs and tests do not change what the controller does.
CODE_SPEC = ['js', 'tools/nn', ':!tools/nn/frsim-champion.json', ':!tools/nn/frsim-trainer-seeds.json', ':!tools/nn/frsim-focus.json',
             ':!tools/nn/frsim-train.py', ':!tools/nn/*.md', ':!tools/nn/*.test.mjs', ':!tools/nn/test_*.py']
_fingerprint = None


def worktree_info():
    head = git('rev-parse', 'HEAD')
    dirty = subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', *CODE_SPEC], cwd=ROOT).returncode != 0
    untracked = git('ls-files', '--others', '--exclude-standard', '--', *CODE_SPEC)
    return {'commit': head, 'dirty': dirty or bool(untracked), 'fingerprint': worktree_fingerprint()}


def worktree_fingerprint():
    """A hash of the controller code as it is on disk. Changed code gets fresh challenger ids, and
    committing unchanged code keeps them, so simulator screens and live matches still count."""
    global _fingerprint
    if _fingerprint is None:
        names = sorted(set(git('ls-files', '--cached', '--others', '--exclude-standard', '--',
                               *CODE_SPEC).splitlines()))
        digest = hashlib.sha1()
        for name in names:
            path = ROOT / name
            if path.is_file():  # skip files deleted from disk but still in the index
                digest.update(name.encode() + b'\0')
                digest.update(path.read_bytes().replace(b'\r\n', b'\n') + b'\0')
        _fingerprint = 'code-' + digest.hexdigest()[:12]
    return _fingerprint


def code_root(commit):
    """Extract a pinned commit next to the repo so Node still finds node_modules."""
    if commit in (None, 'WORKTREE'):
        return ROOT
    sha = git('rev-parse', commit)
    dest = TRAINER_DIR / 'code' / sha[:12]
    if (dest / 'tools/nn/frsim-live-policy.mjs').exists():
        return dest
    tmp = dest.with_name(dest.name + '.tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    present = [p for p in CODE_PATHS if subprocess.run(['git', 'cat-file', '-e', f'{sha}:{p}'], cwd=ROOT,
                                                       stderr=subprocess.DEVNULL).returncode == 0]
    archive = subprocess.run(['git', 'archive', '--format=tar', sha, *present], cwd=ROOT, capture_output=True,
                             check=True).stdout
    subprocess.run(['tar', '-x', '-C', str(tmp)], input=archive, check=True)
    tmp.rename(dest)
    return dest


# ---------------------------------------------------------------- parameters and candidates

def param_schema(root=ROOT):
    out = subprocess.run(['node', '--import', (root / 'tools/node-env.mjs').as_uri(),
                          str(root / 'tools/nn/frsim-params.mjs'), '--schema'],
                         cwd=root, capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def candidate_id(candidate):
    commit = candidate.get('commit')
    code = worktree_fingerprint() if commit == 'WORKTREE' else commit
    key = json.dumps({'commit': code, 'params': candidate.get('params', {})}, sort_keys=True)
    return hashlib.sha1(key.encode()).hexdigest()[:10]


def normalize(candidate):
    candidate = {'name': candidate.get('name', 'unnamed'), 'commit': candidate.get('commit', 'WORKTREE'),
                 'params': dict(sorted((candidate.get('params') or {}).items()))}
    candidate['id'] = candidate_id(candidate)
    return candidate


def champion_candidate(champion):
    return normalize({'name': champion['name'], 'commit': champion['commit'], 'params': champion.get('params', {})})


def without_inert(params, schema=None):
    """Drop settings that do nothing because their switch is off, so one behaviour has one id.

    A schema entry names its switch with `requires` (zone_* needs zone_sweep, for example);
    recirc_* settings need recirc.
    """
    def needs(name):
        return (schema or {}).get(name, {}).get('requires') or ('recirc' if name.startswith('recirc_') else None)
    return {k: v for k, v in params.items() if not needs(k) or params.get(needs(k))}


LIT_PERIODS = ('shift2', 'shift4', 'endgame')


def param_periods(name):
    """The match periods a setting mostly changes, so mutations can aim where points are lost."""
    if name.startswith('play_auto'):
        return ('auto', 'transition')
    if name in ('field_play', 'zone_sweep', 'full_return') or name.startswith(('play_', 'zone_', 'full_')):
        return LIT_PERIODS
    if name.startswith('recirc') or name == 'settle_min_fill':
        return ('endgame',)
    if name.startswith('pile_'):
        # Dark-shift collection pays off in the lit window that follows.
        return ('shift1', 'shift2', 'shift3', 'shift4')
    return tuple(PLAN_1000)


def period_gaps(rows, cid, kind):
    """Points per period the candidate falls short of the 1,000-point plan, averaged over its matches."""
    ids = as_ids(cid)
    seen = [r['fuel_by_period'] for r in rows if r['candidate']['id'] in ids and r['kind'] == kind
            and r.get('valid') and r.get('fuel_by_period')]
    if not seen:
        return {}
    seen = [fold_grace(s) for s in seen]
    return {period: max(0., plan - statistics.fmean(s.get(period, 0) or 0 for s in seen))
            for period, plan in fold_grace(PLAN_1000).items()}


def mutation_weights(schema, gaps):
    """How often each setting is picked: settings acting on the champion's weakest periods come up most.

    This is how the search learns from the matches it has played. A setting that only touches the
    End Game is picked about three times as often as one that touches nothing that is losing points.
    """
    worst = max(gaps.values(), default=0)
    if worst <= 0:
        return None
    return {name: 1 + 2 * statistics.fmean(gaps.get(p, 0) for p in param_periods(name)) / worst for name in schema}


def mutate(params, schema, sigma, rng, changes=None, weights=None):
    """Perturb a few knobs of the champion in normalized units, retrying until the behaviour changes."""
    for _ in range(20):
        out = without_inert(_mutate_once(params, schema, sigma, rng, changes, weights), schema)
        if out != without_inert(params, schema):
            return out
    return out


def _weighted_sample(names, weights, k, rng):
    names, picked = list(names), []
    for _ in range(min(k, len(names))):
        choice = rng.choices(names, weights=[weights.get(n, 1) for n in names])[0]
        picked.append(choice)
        names.remove(choice)
    return picked


def _mutate_once(params, schema, sigma, rng, changes, weights=None):
    tunable = [name for name, spec in schema.items() if spec['kind'] != 'bool' or name != 'adaptive_handoff']
    k = min(len(tunable), changes or rng.choice((1, 2, 2, 3)))
    picked = _weighted_sample(tunable, weights, k, rng) if weights else rng.sample(tunable, k=k)
    out = dict(params)
    for name in picked:
        spec = schema[name]
        if spec['kind'] == 'bool':
            out[name] = not out.get(name, spec['default'])
            continue
        low, high = spec['min'], spec['max']
        current = out.get(name, spec['default'])
        if current is None:
            current = (low + high) / 2
        unit = (current - low) / (high - low) + rng.gauss(0, sigma)
        value = low + min(1, max(0, unit)) * (high - low)
        out[name] = int(round(value)) if spec['kind'] == 'int' else round(value, 3)
    # Drop values equal to the defaults so ids stay stable.
    return {k: v for k, v in out.items() if v != schema[k]['default']}


# ---------------------------------------------------------------- statistics and promotion

def as_ids(cid):
    return set(cid) if isinstance(cid, (set, frozenset, list, tuple)) else {cid}


def scores_for(rows, cid, kind, limit=None):
    """Counted scores of one candidate id, or of a set of ids that ran the same code."""
    ids = as_ids(cid)
    values = [r['score'] for r in rows if r['candidate']['id'] in ids and r['kind'] == kind and r.get('valid')]
    return values[-limit:] if limit else values


def champion_ids(champion):
    """The champion's id, and the id of the challenger it was promoted from when that ran the same code.

    A promoted challenger's matches measured the champion's code, so they count for it: otherwise every
    promotion restarted the champion's record at zero."""
    ids = {champion_candidate(champion)['id']}
    alias = (champion.get('promoted') or {}).get('candidate_id')
    if alias:
        ids.add(alias)
    return ids


def measured_commit(rows, candidate):
    """The commit a working-tree challenger's counted matches all ran on, when they agree and were clean.

    The trainer used to pin a promoted challenger to HEAD, and refused when the code had changed since. So a
    challenger that won had to be promoted before anything new was committed."""
    codes = [r.get('code') or {} for r in rows if r['candidate']['id'] == candidate['id'] and r.get('valid')]
    commits = {code.get('commit') for code in codes}
    if not codes or len(commits) != 1 or any(code.get('dirty') for code in codes):
        return None
    commit = commits.pop()
    return commit if commit and commit != 'WORKTREE' else None


def summary(values):
    if not values:
        return {'n': 0, 'mean': None, 'sd': None}
    sd = statistics.stdev(values) if len(values) > 1 else None
    return {'n': len(values), 'mean': round(statistics.fmean(values), 1), 'sd': round(sd, 1) if sd else None}


def target_check(scores, target, *, floor=FOCUS_SPREAD_FLOOR, least=FOCUS_LEAST, z=FOCUS_Z):
    """Whether one version's matches put it above or below a target.

    Returns (verdict, low, high), low-high being the range its true average lies in (95%, one-sided
    at each end). 'above' once even the low end clears the target, 'below' once even the high end
    misses it, otherwise 'evaluate'. The median must agree, so one outlier can't settle it."""
    if not scores:
        return 'evaluate', None, None
    mean = statistics.fmean(scores)
    spread = max(statistics.stdev(scores) if len(scores) > 2 else floor, floor)
    half = z * spread / math.sqrt(len(scores))
    low, high = mean - half, mean + half
    if not target or len(scores) < least:
        return 'evaluate', low, high
    median = statistics.median(scores)
    if low >= target and median >= target:
        return 'above', low, high
    if high < target and median < target:
        return 'below', low, high
    return 'evaluate', low, high


def versus(scores, previous, *, floor=FOCUS_SPREAD_FLOOR, z=1.96):
    """How far one version's average is from another's: (difference, low, high), low-high at 95%."""
    if not scores or not previous:
        return None
    def variance(values):
        return max(statistics.variance(values) if len(values) > 2 else floor ** 2, floor ** 2)
    gap = statistics.fmean(scores) - statistics.fmean(previous)
    half = z * math.sqrt(variance(scores) / len(scores) + variance(previous) / len(previous))
    return gap, gap - half, gap + half


def verdict(challenger, champion, *, confirm=3, margin=25., noise=60.):
    """Racing rule: drop clear losers after one match, promote only a confirmed improvement."""
    if not challenger:
        return 'evaluate'
    if not champion:
        return 'need_champion'
    mean_c, mean_k = statistics.fmean(challenger), statistics.fmean(champion)
    spread = statistics.stdev(champion) if len(champion) > 2 else noise
    spread = max(spread, 25.)
    if mean_c < mean_k - max(noise, 1.0 * spread) / math.sqrt(len(challenger)):
        return 'reject'
    if len(challenger) < confirm:
        return 'evaluate'
    # Welch-style standard error with a floor so two lucky matches cannot promote.
    var_c = statistics.variance(challenger) if len(challenger) > 1 else spread ** 2
    var_k = statistics.variance(champion) if len(champion) > 1 else spread ** 2
    se = math.sqrt(max(var_c, 25. ** 2) / len(challenger) + max(var_k, 25. ** 2) / len(champion))
    # The median must agree, so one outlier (a misread score, a lucky match) cannot carry a promotion.
    typical = statistics.median(challenger) - mean_k >= margin / 2
    if mean_c - mean_k >= margin and (mean_c - mean_k) / se >= 1.0 and typical:
        return 'promote'
    return 'reject' if len(challenger) >= confirm + 2 else 'evaluate'


# ---------------------------------------------------------------- scheduler

class Scheduler:
    def __init__(self, kind, champion, schema, rng, *, confirm, margin, champion_every, sim_filter=None):
        self.kind = kind
        self.champion = champion
        self.schema = schema
        self.rng = rng
        self.confirm = confirm
        self.margin = margin
        self.champion_every = champion_every
        self.state = load_json(STATE_FILE, {'sigma': .18, 'rejected': [], 'promoted': []})
        self.sim_filter = sim_filter
        self.since_champion = 0

    def champ(self):
        return champion_candidate(self.champion)

    def champion_scores(self, rows):
        return scores_for(rows, champion_ids(self.champion), self.kind, limit=12)

    def pending_promotion(self, rows):
        """A challenger whose race a later champion match decided.

        Races were only judged right after the challenger's own match. When the champion's next match
        dropped its average, a challenger that now qualified was skipped as decided, and never promoted
        (full-return-batch3: 574 over 4 matches against 522, Dec 8)."""
        if self.kind != 'live':
            return None
        skip = champion_ids(self.champion) | set(self.state['rejected'])
        latest = {}
        for row in rows:
            if row['kind'] == self.kind and row['candidate']['id'] not in skip:
                latest[row['candidate']['id']] = row['candidate']
        champion = self.champion_scores(rows)
        best = None
        for cid, cand in latest.items():
            scores = scores_for(rows, cid, self.kind)
            if cand['commit'] == 'WORKTREE' and measured_commit(rows, cand) is None:
                continue
            if verdict(scores, champion, confirm=self.confirm, margin=self.margin) == 'promote':
                if best is None or statistics.fmean(scores) > best[0]:
                    best = (statistics.fmean(scores), cand)
        return best[1] if best else None

    def queue(self, rows, skip=None, race=True):
        """Curated seeds first, then mutations of the champion."""
        rejected = set(self.state['rejected'])
        champ = self.champ()

        champ_ids = champion_ids(self.champion)

        def usable(cand):
            return (cand['id'] not in rejected and cand['id'] not in champ_ids and not (skip and skip(cand))
                    and (not self.sim_filter or self.sim_filter(cand)))

        def open_race(cand):
            return not race or verdict(scores_for(rows, cand['id'], self.kind), self.champion_scores(rows),
                                       confirm=self.confirm, margin=self.margin) == 'evaluate'

        seeds = [normalize({**seed, 'commit': seed.get('commit', 'WORKTREE')})
                 for seed in load_json(SEEDS_FILE, {'seeds': []})['seeds']]
        for seed in seeds:
            if usable(seed) and open_race(seed):
                return seed
        # Keep racing the latest open mutation before drawing a new one.
        for row in reversed(rows):
            cand = row['candidate']
            if row['kind'] == self.kind and cand['id'] != champ['id']:
                if usable(cand) and open_race(cand):
                    return cand
                break
        base = self.champion.get('params', {}) if self.champion.get('params_supported', True) else {}
        weights = mutation_weights(self.schema, period_gaps(rows, champ['id'], self.kind))
        for _ in range(50):
            params = mutate(base, self.schema, self.state['sigma'], self.rng, weights=weights)
            cand = normalize({'name': 'mutation', 'commit': 'WORKTREE', 'params': params})
            if usable(cand):
                return cand
        return normalize({'name': 'mutation', 'commit': 'WORKTREE', 'params': base})

    def next(self, rows):
        champion_scores = self.champion_scores(rows)
        if len(champion_scores) < 2 or self.since_champion >= self.champion_every:
            self.since_champion = 0
            return self.champ()
        self.since_champion += 1
        return self.queue(rows)

    def judge(self, rows, candidate):
        if candidate['id'] in champion_ids(self.champion):
            return 'champion'
        result = verdict(scores_for(rows, candidate['id'], self.kind), self.champion_scores(rows),
                         confirm=self.confirm, margin=self.margin)
        if result == 'reject':
            self.state['rejected'].append(candidate['id'])
            self.state['sigma'] = max(.06, self.state['sigma'] * .9)
        elif result == 'promote':
            self.state['sigma'] = min(.40, self.state['sigma'] * 1.3)
        save_json(STATE_FILE, self.state)
        return result


def promote(champion, candidate, rows, kind):
    info = worktree_info()
    measured = measured_commit(rows, candidate) if candidate['commit'] == 'WORKTREE' else None
    if candidate['commit'] == 'WORKTREE' and measured is None and info['dirty']:
        print('This challenger ran on uncommitted code. Commit js/ and tools/nn, then run '
              f'`python tools/nn/frsim-train.py promote {candidate["id"]}` to pin it.', file=sys.stderr)
        return champion, False
    if candidate['commit'] == 'WORKTREE' and measured is None and candidate_id(candidate) != candidate['id']:
        print(f'The controller code changed since {candidate["name"]} ({candidate["id"]}) was measured, so HEAD is '
              'not the code that won. Restore that code or test the new code as a fresh challenger.',
              file=sys.stderr)
        return champion, False
    commit = measured or (info['commit'] if candidate['commit'] == 'WORKTREE' else candidate['commit'])
    stats = summary(scores_for(rows, candidate['id'], kind))
    updated = {**champion, 'name': candidate['name'], 'commit': commit, 'params': candidate['params'],
               'params_supported': True,
               'promoted': {'at': datetime.now().isoformat(timespec='seconds'), 'by': kind, 'stats': stats,
                            'candidate_id': candidate['id'],
                            'from': {'name': champion['name'], 'commit': champion['commit'],
                                     'params': champion.get('params', {})}},
               'history': [*champion.get('history', []), {'name': champion['name'], 'commit': champion['commit'],
                                                          'params': champion.get('params', {})}]}
    save_json(CHAMPION_FILE, updated)
    print(f'Promoted {candidate["name"]} ({candidate["id"]}) to champion: {stats}', file=sys.stderr)
    return updated, True


# ---------------------------------------------------------------- project simulator evaluation

def sim_command(root, candidate, champion, seed, args):
    cmd = ['node', '--import', (root / 'tools/node-env.mjs').as_uri(), str(root / 'tools/nn/frsim-transfer.mjs'),
           '--benchmark', '--solo-feed', '--drive', 'analog', '--expert-cycles',
           '--expert-route', str(root / champion['route']), f'--pose={args.pose}',
           '--policy', str(root / CHECKPOINT), '--adapter', str(root / champion['adapter']), '--seed', str(seed)]
    if args.delay_frame:
        cmd.append('--delay-frame')
    if args.hopper_occlusion:
        cmd.append('--hopper-occlusion')
    if getattr(args, 'live_flaws', False):
        cmd.append('--live')
    if candidate['params']:
        cmd.extend(['--params', json.dumps(candidate['params'], separators=(',', ':'))])
    return cmd


def run_sim(root, candidate, champion, seed, args):
    started = time.monotonic()
    proc = subprocess.run(sim_command(root, candidate, champion, seed, args), cwd=root, capture_output=True,
                          text=True)
    line = next((l for l in reversed(proc.stdout.splitlines()) if l.startswith('{')), None)
    if proc.returncode or not line:
        return {'valid': False, 'reason': 'sim_error', 'detail': proc.stderr[-400:], 'seed': seed}
    result = json.loads(line)
    reward = result['reward']
    return {'valid': True, 'reason': 'match_end', 'seed': seed, 'score': reward['robot_fuel'],
            'score_source': 'sim_robot_fuel', 'fuel_by_period': reward['fuel_by_phase'],
            'recirc_trips': result.get('recirc_trips', 0), 'seconds': round(time.monotonic() - started, 1)}


def cmd_sim(args):
    champion = load_json(CHAMPION_FILE, None)
    schema = param_schema()
    rng = random.Random(args.random_seed)
    seeds = SIM_SEEDS[:args.seeds]
    rows = read_history()
    sched = Scheduler('sim', champion, schema, rng, confirm=1, margin=args.margin, champion_every=10 ** 9)
    info = worktree_info()

    def evaluate(candidate):
        root = code_root(candidate['commit'])
        print(f'  sim {candidate["name"]} {candidate["params"] or "{}"} x {len(seeds)} seeds', file=sys.stderr,
              flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(lambda seed: run_sim(root, candidate, champion, seed, args), seeds))
        for result in results:
            row = {'time': datetime.now().isoformat(timespec='seconds'), 'kind': 'sim', 'candidate': candidate,
                   'code': info if candidate['commit'] == 'WORKTREE' else {'commit': candidate['commit']},
                   **result}
            append_history(row)
        valid = [r['score'] for r in results if r['valid']]
        if len(valid) < len(results):
            print('   sim errors:', [r.get('detail') for r in results if not r['valid']][:1], file=sys.stderr)
        return valid

    def by_seed(cid):
        rows = read_history()
        return {r['seed']: r['score'] for r in rows if r['kind'] == 'sim' and r['candidate']['id'] == cid
                and r.get('valid') and r.get('seed') in seeds}

    # The screen holds the code fixed: the champion's settings on today's code, on the same seeds.
    # Code changes are judged in live matches, where the simulator's FUEL model cannot mislead.
    base_params = champion.get('params', {}) if champion.get('params_supported', True) else {}
    reference = normalize({'name': 'champion-settings', 'commit': 'WORKTREE', 'params': base_params})
    if len(by_seed(reference['id'])) < len(seeds):
        evaluate(reference)
    base = by_seed(reference['id'])
    if not base:
        sys.exit('The simulator reference run failed; see the error above.')
    screened = sched.state.setdefault('sim', {})
    for round_number in range(args.rounds):
        rows = read_history()
        candidate = sched.queue(rows, race=False,
                                skip=lambda cand: cand['id'] in screened or cand['id'] == reference['id'])
        evaluate(candidate)
        mine = by_seed(candidate['id'])
        paired = [mine[s] - base[s] for s in mine if s in base]
        if not paired:
            print(f'round {round_number + 1}: {candidate["name"]} failed to run in the simulator', flush=True)
            screened[candidate['id']] = {'status': 'sim_error', 'candidate': candidate}
            sched.state['rejected'].append(candidate['id'])
            save_json(STATE_FILE, sched.state)
            continue
        mean_k = statistics.fmean(base[s] for s in mine if s in base)
        delta = statistics.fmean(paired)
        sim_ok = delta >= -args.sim_tolerance * mean_k
        status = 'sim_pass' if sim_ok else 'sim_fail'
        if not sim_ok:
            sched.state['rejected'].append(candidate['id'])
        screened[candidate['id']] = {'mean': round(statistics.fmean(mine.values()), 1),
                                     'reference_mean': round(mean_k, 1), 'paired_delta': round(delta, 1),
                                     'status': status, 'candidate': candidate}
        save_json(STATE_FILE, sched.state)
        print(f'round {round_number + 1}: {candidate["name"]} {candidate["params"] or "{}"} '
              f'sim {statistics.fmean(mine.values()):.0f} vs champion settings {mean_k:.0f} '
              f'(paired {delta:+.0f} over {len(paired)} seeds) -> {status}', flush=True)
    return 0


def sim_filter_from_state(tolerance):
    state = load_json(STATE_FILE, {})
    sim = state.get('sim', {})

    def allowed(candidate):
        record = sim.get(candidate['id'])
        return record is None or record['status'] == 'sim_pass'
    return allowed


# ---------------------------------------------------------------- live FRSim evaluation

def load_match_module():
    sys.path.insert(0, str(HERE))
    spec = spec_from_file_location('frsim_match', HERE / 'frsim-match.py')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def live_namespace(fm, args):
    screen = fm.crop_arg(args.screen) if isinstance(args.screen, str) else args.screen
    return argparse.Namespace(screen=screen, fps=args.fps, seconds=args.seconds, window_title=args.window_title,
                              drive_frame='camera', solo_feed=True, breakdown_key='none', restart_key='r',
                              game_build=args.game_build)


def live_score(outcome):
    if outcome.get('fuel_points') is not None:
        return outcome['fuel_points'], 'personal_fuel'
    blue = (outcome.get('final_score') or {}).get('blue')
    if blue is not None:
        return blue, 'alliance_total'
    return None, None


def run_live_match(fm, args, keyboard, gamepad, champion, candidate, window, label):
    root = code_root(candidate['commit'])
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    log_path = TRAINER_DIR / 'matches' / f'{stamp}-{label}-{candidate["id"]}.jsonl'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ns = live_namespace(fm, args)
    with log_path.open('w', encoding='utf-8', newline='\n') as file:
        log = fm.MatchLog(file)
        keyboard.on_event = log.input
        with fm.LivePolicy(root / CHECKPOINT, root / champion['adapter'], solo_feed=True, code_root=root,
                           gamepad=gamepad, expert_route=root / champion['route'],
                           params=candidate['params'] or None) as policy:
            fm.log_policy(ns, policy, log, group=label, candidate=candidate, trainer=True)
            if window:
                print(f'Restarting FRSim for {label} {candidate["name"]}.', file=sys.stderr, flush=True)
                error = fm.wait_for_batch_focus(ns, keyboard, window, log) or fm.restart_game(ns, keyboard, window)
                if error:
                    return {'reason': error}, window, log_path
            outcome, window = fm.run_match(ns, keyboard, policy, log, window=window, fresh=True)
    return outcome, window, log_path


def hud_score_changes(log_path):
    """How often the HUD's blue score changed during the match, from the frames in a match log."""
    path = ROOT / log_path
    if not path.exists():
        return None
    last, changes = None, 0
    with path.open(encoding='utf-8') as file:
        for line in file:
            if '"frame"' not in line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get('type') != 'frame':
                continue
            blue = ((row.get('observation') or {}).get('scores') or {}).get('blue')
            if blue is not None and blue != last:
                changes += last is not None
                last = blue
    return changes


def last_match_hud(log_path):
    """The blue HUD score last read during play, whether the results screen went unread, and whether the log kept the reads
    after the buzzer."""
    path = Path(log_path)
    path = path if path.is_absolute() else ROOT / path
    if not path.exists():
        return None, False, False
    last, unseen, kept = None, False, False
    with path.open(encoding='utf-8') as file:
        for line in file:
            if '"results_panel_unseen"' in line:
                unseen = True
            kept |= '"post_end_scores"' in line
            if '"frame"' not in line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            blue = ((row.get('observation') or {}).get('scores') or {}).get('blue') if row.get('type') == 'frame' else None
            if blue is not None:
                last = blue
    return last, unseen, kept


def settled_score(score, log_path):
    """The score once the last shots were counted, from the HUD reads after the buzzer, or the score given.

    FRSim counts a FUEL 2.5 s after it leaves the robot, and the HUD is read 2.2 s late, so a robot firing into the buzzer
    still has up to 65 points to come. 7 of 20 matches on 2026-12-17 were recorded 30-46 points short (772, not 811)."""
    path = Path(log_path)
    path = path if path.is_absolute() else ROOT / path
    if score is None or not path.exists():
        return score
    late = None
    with path.open(encoding='utf-8') as file:
        for line in file:
            if '"post_end_scores"' in line:
                late = json.loads(line)
    end = ((late or {}).get('end_score') or {}).get('blue')
    if end is None:
        return score
    best = end
    for at, seen in late.get('reads') or []:
        points = seen.get('blue')
        if points is None:
            continue
        # A drop, or a jump once the HUD may have gone: that's the menu. It said 724 after a 697 (2026-12-16).
        if at > POST_END_READS_S or not best <= points <= (end + POST_END_CREDIT_MAX if at <= POST_END_HUD_S else best + POST_END_STEP):
            break
        best = points
    return max(score, best)


def post_end_correction(score, source, log_path):
    """The score with a post-buzzer HUD misread taken out: (score, source).

    On Dec 10 the results screen went unread and the final score came from HUD reads after the buzzer, once
    the HUD had gone: a steady 713-720 whatever the match scored. It replaced the real score whenever it was
    higher, in 60 of 120 matches (579 -> 713 in one). Real late FUEL added at most 17.
    """
    if source != 'alliance_total' or score is None:
        return score, source
    last, unseen, kept = last_match_hud(log_path)
    if unseen and last is not None and score - last > (POST_END_CREDIT_MAX if kept else OLD_POST_END_CREDIT_MAX):
        return last, 'hud_last'
    return score, source


def score_problem(score, source, start_pose, log_path):
    """Why a recorded live score cannot be trusted, or None.

    The results screen's personal breakdown is read directly. The fallback, the HUD alliance
    total, once recorded 2921 and 2920 after an OCR misread stuck at the start of a match.
    """
    if score is None:
        return None
    if score > PLAUSIBLE_MAX:
        return 'implausible_score'
    if source not in ('alliance_total', 'hud_periods', 'hud_last'):
        return None
    start = ((start_pose or {}).get('scores') or {}).get('blue')
    if start not in (None, 0):
        return 'hud_score_misread_at_start'
    changes = hud_score_changes(log_path)
    if changes is not None and changes < MIN_HUD_SCORE_CHANGES and score > 60:
        return 'hud_score_frozen'
    return None


def logged_periods(outcome, log_path):
    """Points per period: the results screen's breakdown, or the HUD score's rises in the match log.

    The results panel was missed in 14 of the first 17 unattended matches, which left the trainer
    aiming its mutations from 3 matches. The HUD score is in every frame, so it fills the gap.
    """
    personal = (outcome or {}).get('personal_score') or {}
    if personal.get('fuel_by_period'):
        return dict(personal['fuel_by_period']), 'personal breakdown'
    path = Path(log_path)
    path = path if path.is_absolute() else ROOT / path
    if not path.exists():
        return None, None
    frames, result = frames_and_result(path)
    points, source = period_points(frames, result)
    if not points:
        return None, None
    return {period: points.get(period, 0) for period in PERIOD_SECONDS}, source


def hud_fallback(score, source, periods, period_source):
    """The match's score from the HUD's rises when the results screen was missed.

    16 of the 40 matches of batches 4 and 5 ended with no results-screen score, so they didn't count,
    though their logs held the HUD score all match. Over 47 counted matches the HUD's rises came to
    35 below to 13 above the counted score, median 5 below."""
    if score is None and periods and period_source == 'HUD score changes':
        return sum(periods.values()), 'hud_periods'
    return score, source


def record_live(candidate, outcome, log_path, reference, focus=False):
    fm_valid = outcome.get('reason') == 'match_end'
    score, source = live_score(outcome)
    personal = outcome.get('personal_score') or {}
    periods, period_source = logged_periods(outcome, log_path) if fm_valid else (None, None)
    score, source = hud_fallback(score, source, periods, period_source)
    reported = score
    score, source = post_end_correction(score, source, log_path)
    if score != reported:
        print(f'  The final score read {reported} after the buzzer; counting {score}, the last read in the match.',
              file=sys.stderr)
    if fm_valid and source in ('hud_periods', 'hud_last', 'alliance_total') and not outcome.get('score_components'):
        settled = settled_score(score, log_path)
        if periods and settled != score:
            periods['endgame'] = periods.get('endgame', 0) + settled - score
        score = settled
    problem = score_problem(score, source, outcome.get('start_pose'), log_path.relative_to(ROOT)) if fm_valid else None
    if problem:
        print(f'  Not counting {score} ({source}): {problem}.', file=sys.stderr)
    row = {'time': datetime.now().isoformat(timespec='seconds'), 'kind': 'live', 'candidate': candidate,
           'code': worktree_info() if candidate['commit'] == 'WORKTREE' else {'commit': candidate['commit']},
           'valid': bool(fm_valid and score is not None and not problem), 'reason': problem or outcome.get('reason'),
           'score': score,
           'score_source': source, 'alliance_total': (outcome.get('final_score') or {}).get('blue'),
           'fuel_by_period': periods, 'period_source': period_source, 'log': str(log_path.relative_to(ROOT)),
           'start_pose': outcome.get('start_pose'), 'observed_match_s': outcome.get('observed_match_s')}
    if focus:
        row['focus'] = True
    append_history(row)
    return row


def cmd_live(args):
    if sys.platform != 'win32':
        sys.exit('Live FRSim training needs Windows and the FRSim window.')
    fm = load_match_module()
    if fm.tesseract_executable() is None:
        sys.exit('Tesseract is required for live scoreboard observations.')
    info = worktree_info()
    if info['dirty'] and not args.allow_dirty:
        sys.exit('Controller code in js/ or tools/nn has uncommitted changes. Commit them so a winning challenger can be pinned, '
                 'or pass --allow-dirty.')
    champion = load_json(CHAMPION_FILE, None)
    schema = param_schema()
    rng = random.Random(args.random_seed)
    sim_filter = sim_filter_from_state(args.sim_tolerance) if not args.ignore_sim else None
    sched = Scheduler('live', champion, schema, rng, confirm=args.confirm, margin=args.margin,
                      champion_every=args.champion_every, sim_filter=sim_filter)
    try:
        gamepad = None if args.keyboard_controls else fm.VirtualXbox()
    except RuntimeError as error:
        sys.exit(f'{error} Install ViGEmBus and vgamepad, or pass --keyboard-controls.')
    keyboard = fm.WindowsKeyboard()
    print('Open FRSim: Singleplayer, Blue, 4414, Normal match, start in either trench facing downfield.\n'
          'Focus FRSim and hold F8 once to arm, then start the match. Later matches restart with R.\n'
          'Leave the PC alone while it plays; press F8 to stop.', file=sys.stderr, flush=True)
    window, reference, focus_retry = None, None, False
    pending = sched.pending_promotion(read_history())
    if pending:
        champion, done = promote(champion, pending, read_history(), 'live')
        if done:
            sched.champion = champion
    played = 0
    while played < args.matches:
        rows = read_history()
        candidate = sched.next(rows)
        label = 'champion' if candidate['id'] == sched.champ()['id'] else 'challenger'
        print(f'\nMatch {played + 1}/{args.matches}: {label} {candidate["name"]} {candidate["params"] or "{}"}',
              file=sys.stderr, flush=True)
        try:
            outcome, window, log_path = run_live_match(fm, args, keyboard, gamepad, champion, candidate, window, label)
        except KeyboardInterrupt:
            print('Interrupted. Progress is saved.', file=sys.stderr)
            break
        if outcome.get('reason') in ('disarmed', 'interrupted', 'focus_lost_between_matches',
                                     'focus_lost_before_start', 'never_armed'):
            print(f'Stopped: {outcome["reason"]}. Progress is saved.', file=sys.stderr)
            break
        if outcome.get('reason') == 'focus_lost' and not outcome.get('match_end_observed'):
            if focus_retry:
                print('FRSim lost focus twice. Stopping; progress is saved.', file=sys.stderr)
                break
            focus_retry = True
            continue
        focus_retry = False
        same = fm.same_start(reference, outcome) if outcome.get('start_pose') else False
        if same and reference is None:
            reference = outcome['start_pose']
        row = record_live(candidate, outcome, log_path, reference)
        if not same and row['valid']:
            print('Warning: the start pose or match length differed from the first match.', file=sys.stderr)
        played += 1
        rows = read_history()
        result = sched.judge(rows, candidate)
        champ_stats = summary(sched.champion_scores(rows))
        print(f'  -> {row["score"]} ({row["score_source"]}, {row["reason"]}); champion {champ_stats}; '
              f'verdict: {result}', file=sys.stderr, flush=True)
        promotable = candidate if result == 'promote' else sched.pending_promotion(rows)
        if promotable:
            champion, done = promote(champion, promotable, rows, 'live')
            if done:
                sched.champion = champion
    print_status()
    return 0


def cmd_play(args):
    """Run the champion once: the new default way to drive FRSim."""
    if sys.platform != 'win32':
        sys.exit('Live FRSim needs Windows and the FRSim window.')
    fm = load_match_module()
    champion = load_json(CHAMPION_FILE, None)
    try:
        gamepad = None if args.keyboard_controls else fm.VirtualXbox()
    except RuntimeError as error:
        sys.exit(f'{error} Install ViGEmBus and vgamepad, or pass --keyboard-controls.')
    keyboard = fm.WindowsKeyboard()
    candidate = champion_candidate(champion)
    print(f'Champion: {champion["name"]} at {champion["commit"][:10]} {candidate["params"] or ""}', file=sys.stderr)
    print('Focus FRSim and hold F8 once to arm, then start the match.', file=sys.stderr, flush=True)
    outcome, _, log_path = run_live_match(fm, args, keyboard, gamepad, champion, candidate, None, 'champion')
    if args.record:
        record_live(candidate, outcome, log_path, None)
    score, source = live_score(outcome)
    print(f'{outcome.get("reason")}: {score} ({source}). Log: {log_path}', file=sys.stderr)
    analyze(log_path)
    return 0


def focus_model():
    """The one model `focus` trains: the current code with the settings in frsim-focus.json."""
    spec = load_json(FOCUS_FILE, None)
    if not spec:
        sys.exit(f'{FOCUS_FILE} is missing: it names the settings of the one model to train.')
    return normalize({'name': spec.get('name', 'focus'), 'commit': 'WORKTREE', 'params': spec.get('params', {})})


def cmd_focus(args):
    """Play the one model in every match and keep its record.

    The champion/challenger batches split 20 matches over 4-5 models, so each got 3-6 matches, the
    champion ran code from an older commit, and a new idea took a whole batch to judge. Here every
    match plays today's code with one set of settings. Each code version keeps its own record, so a
    change shows up as a new row in the report."""
    if args.report:
        print_focus(target=args.target)
        return 0
    if args.sim:
        return focus_sim(args)
    if sys.platform != 'win32':
        sys.exit('Live FRSim training needs Windows and the FRSim window.')
    fm = load_match_module()
    if fm.tesseract_executable() is None:
        sys.exit('Tesseract is required for live scoreboard observations.')
    champion = load_json(CHAMPION_FILE, None)  # for the route and the adapter only
    model = focus_model()
    try:
        gamepad = None if args.keyboard_controls else fm.VirtualXbox()
    except RuntimeError as error:
        sys.exit(f'{error} Install ViGEmBus and vgamepad, or pass --keyboard-controls.')
    keyboard = fm.WindowsKeyboard()
    print(f'Focus model {model["name"]} ({model["id"]}): current code, settings {model["params"] or "{}"}\n'
          'Open FRSim: Singleplayer, Blue, 4414, Normal match, start in either trench facing downfield.\n'
          'Focus FRSim and hold F8 once to arm, then start the match. Later matches restart with R.\n'
          'Leave the PC alone while it plays; press F8 to stop.', file=sys.stderr, flush=True)
    window, reference, focus_retry, played = None, None, False, 0
    while played < args.matches:
        print(f'\nMatch {played + 1}/{args.matches}: {model["name"]}', file=sys.stderr, flush=True)
        try:
            outcome, window, log_path = run_live_match(fm, args, keyboard, gamepad, champion, model, window, 'focus')
        except KeyboardInterrupt:
            print('Interrupted. Progress is saved.', file=sys.stderr)
            break
        if outcome.get('reason') in ('disarmed', 'interrupted', 'focus_lost_between_matches',
                                     'focus_lost_before_start', 'never_armed'):
            print(f'Stopped: {outcome["reason"]}. Progress is saved.', file=sys.stderr)
            break
        if outcome.get('reason') == 'focus_lost' and not outcome.get('match_end_observed'):
            if focus_retry:
                print('FRSim lost focus twice. Stopping; progress is saved.', file=sys.stderr)
                break
            focus_retry = True
            continue
        focus_retry = False
        same = fm.same_start(reference, outcome) if outcome.get('start_pose') else False
        if same and reference is None:
            reference = outcome['start_pose']
        row = record_live(model, outcome, log_path, reference, focus=True)
        played += 1
        scores = scores_for(read_history(), model['id'], 'live')
        print(f'  -> {row["score"]} ({row["score_source"]}, {row["reason"]}); this version so far {summary(scores)}',
              file=sys.stderr, flush=True)
        result, low, high = target_check(scores, args.target)
        if result != 'evaluate':
            print(f'  Stopping early: this version is {result} {args.target:.0f}. Over {len(scores)} matches its '
                  f'average is {low:.0f}-{high:.0f} (95%).', file=sys.stderr, flush=True)
            break
    print_focus(target=args.target)
    return 0


def focus_sim(args):
    """The focus model in the simulator's live mode: a forecast of its next batch, in a few minutes.

    The live mode plays with the flaws measured in the live logs (frsim-live-flaws.mjs), live vision and
    FRSim's HUB spread. It scored the 2026-12-09 models at 595 against 604 live (full_return) and 613
    against 608 (the late focus), with the same spread between matches. It scores always_shoot about 40
    lower where live had it level, in the lit shifts: the simulator's shooter can't show the spin-up a
    held trigger saves, so a change to the trigger still needs live matches. Nothing is written to the
    history."""
    champion = load_json(CHAMPION_FILE, None)
    model = focus_model()
    params = json.loads(args.params) if args.params else model['params']
    candidate = {**model, 'params': params}
    seeds = HELD_OUT_SEEDS if getattr(args, 'held_out', False) else FOCUS_SIM_SEEDS[:args.seeds]
    options = argparse.Namespace(pose=SIM_POSE, delay_frame=True, hopper_occlusion=True, live_flaws=True)
    print(f'Simulating {model["name"]} {params or "{}"} in live mode on {len(seeds)} seed{"s" if len(seeds) != 1 else ""}, {args.workers} at a time.',
          file=sys.stderr, flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda seed: run_sim(ROOT, candidate, champion, seed, options), seeds))
    scores = [r['score'] for r in results if r['valid']]
    if not scores:
        sys.exit(f'The simulator failed: {results[0].get("detail")}')
    print(f'Simulator, live mode: mean {statistics.fmean(scores):.0f} over {len(scores)} seed{"s" if len(scores) != 1 else ""} '
          f'({min(scores)}-{max(scores)})')
    periods = [r['fuel_by_period'] for r in results if r['valid']]
    print('  by period ' + '  '.join(f'{p} {statistics.fmean(x.get(p, 0) for x in periods):.0f}'
                                     for p in ('auto', 'transition', 'shift1', 'shift2', 'shift3', 'shift4', 'endgame')))
    result, low, high = target_check(scores, args.target)
    against = f'{result} {args.target:.0f}' if args.target and result != 'evaluate' else (
        f'not settled against {args.target:.0f}' if args.target else 'no target set')
    print(f'  true average {low:.0f}-{high:.0f} (95%): {against}. When calibrated, live ran within 10 of it '
          '(604 against 595, 608 against 613).')
    return 0


def print_focus(rows=None, target=None):
    """The focus model's record: one line per code version, then its periods against the expert."""
    rows = read_history() if rows is None else rows
    mine = [r for r in rows if r.get('focus') and r['kind'] == 'live']
    if not mine:
        print('No focus matches yet: py tools/nn/frsim-train.py focus --screen 0,0,2560,1384 --matches 20')
        return
    versions = {}
    for row in mine:
        versions.setdefault(row['candidate']['id'], []).append(row)
    current = focus_model()['id'] if FOCUS_FILE.exists() else None
    print('Focus model, one line per code version (oldest first):')
    for cid, group in versions.items():
        scores = [r['score'] for r in group if r.get('valid')]
        stats = (f'mean {statistics.fmean(scores):5.0f}  best {max(scores):4d}  last 5 {statistics.fmean(scores[-5:]):5.0f}'
                 if scores else 'no counted score')
        marker = '  <- current' if cid == current else ''
        print(f'  {group[0]["time"][:16]}  {cid}  {len(scores):2d}/{len(group):2d} counted  {stats}  '
              f'{group[0]["candidate"]["params"] or "{}"}{marker}')
    latest = versions.get(current) or list(versions.values())[-1]
    seen = [r['fuel_by_period'] for r in latest if r.get('valid') and r.get('fuel_by_period')]
    if seen:
        print('  by period (this version, mean; each dark shift\'s grace in the lit period before)   ours  expert')
        seen = [fold_grace(s) for s in seen]
        for period, expert in fold_grace(EXPERT_BY_PERIOD).items():
            if period in DARK_SHIFTS:
                continue
            ours = statistics.fmean(s.get(period, 0) or 0 for s in seen)
            print(f'    {period:10s}                    {ours:5.0f}   {expert:5d}')
    scores = [r['score'] for r in latest if r.get('valid')]
    if scores:
        mean = statistics.fmean(scores)
        filled = int(30 * min(1, mean / TARGET_FUEL))
        print(f'  progress to {TARGET_FUEL}: [{"#" * filled}{"." * (30 - filled)}] mean {mean:.0f}, best {max(scores)}')
        result, low, high = target_check(scores, target)
        if not target:
            verdict_text = 'no target set'
        elif result == 'evaluate':
            verdict_text = f'not settled against {target:.0f} yet'
        else:
            verdict_text = f'{result} {target:.0f}'
        print(f'  true average {low:.0f}-{high:.0f} (95%, {len(scores)} matches): {verdict_text}')
        order = list(versions)
        at = order.index(current) if current in versions else len(order) - 1
        if at > 0:
            before = [r['score'] for r in versions[order[at - 1]] if r.get('valid')]
            compared = versus(scores, before)
            if compared:
                gap, lo, hi = compared
                settled = 'better' if lo > 0 else 'worse' if hi < 0 else 'not settled yet'
                print(f'  against the version before ({order[at - 1]}): {gap:+.0f} ({lo:+.0f} to {hi:+.0f}, 95%): {settled}')


# ---------------------------------------------------------------- analysis

def frames_and_result(path):
    frames, result = [], None
    with open(path, encoding='utf-8') as file:
        for line in file:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get('type') == 'frame':
                frames.append(row)
            elif row.get('type') == 'match_result':
                result = row
    return frames, result


def period_points(frames, result):
    personal = (result or {}).get('personal_score') or {}
    if personal.get('fuel_by_period'):
        return dict(personal['fuel_by_period']), 'personal breakdown'
    # The HUD's score stands still while our HUB is dark (DARK_SHIFTS), and the first reading after it
    # carries the lit period's last seconds and the grace after it: those go to the lit period before.
    # Against 36 FRSim replays this put shift 2 within 9 points (was 51 too many) and shift 4 within 8 (14).
    points, last, lit, before_dark, dark = Counter(), None, None, None, False
    for row in frames:
        obs = row['observation']
        score = (obs.get('scores') or {}).get('blue')
        phase = obs.get('phase')
        if phase == 'auto_scoring':
            phase = 'auto'
        if phase in DARK_SHIFTS:
            if not dark:
                before_dark = lit
            dark = True
        elif phase in PERIOD_SECONDS:
            lit = phase
        if score is None:
            continue
        if last is not None and score > last and phase in PERIOD_SECONDS:
            late = dark and phase not in DARK_SHIFTS and before_dark is not None
            points[before_dark if late else phase] += score - last
            dark = phase in DARK_SHIFTS
        last = score
    return dict(points), 'HUD score changes'


def leaks(frames):
    """Seconds lost to the failure modes seen in the live logs."""
    out = Counter()
    last_score, last_change, previous = None, None, None
    for row in frames:
        obs, t = row['observation'], row['capture_s']
        dt = min(1.5, t - previous) if previous is not None else 0.
        previous = t
        score = (obs.get('scores') or {}).get('blue')
        if score is not None and score != last_score:
            last_score, last_change = score, t
        phase = obs.get('phase')
        lit = obs.get('blue_hub_lit') is True and phase in PERIOD_SECONDS
        velocity = obs.get('velocity_mps') or [0, 0]
        speed = math.hypot(*velocity)
        fill = obs.get('hopper_fill')
        stalled = last_change is not None and t - last_change > 1.5
        if lit and obs.get('inside_blue_zone') and speed < .25 and fill is not None and fill < .15 and stalled:
            out['parked_empty_while_lit_s'] += dt
        if lit and stalled:
            out['lit_without_points_s'] += dt
        if obs.get('position_x_m') is None and phase in PERIOD_SECONDS:
            out['pose_missing_s'] += dt
        if obs.get('yaw_rad') is None and phase in PERIOD_SECONDS:
            out['heading_missing_s'] += dt
        reasons = (row.get('execution') or {}).get('guards') or []
        if 'expert_rejoin' in reasons:
            out['off_route_rejoin_s'] += dt
        if any(r.startswith('recirc_') for r in reasons):
            out['recirculating_s'] += dt
    return {k: round(v, 1) for k, v in out.items()}


def analyze(path):
    frames, result = frames_and_result(path)
    if not frames:
        print(f'{path}: no frames.')
        return 1
    points, source = period_points(frames, result)
    total = (result or {}).get('fuel_points')
    alliance = ((result or {}).get('final_score') or {}).get('blue')
    print(f'\n{path}')
    print(f'  personal FUEL: {total}   alliance points: {alliance}   reason: {(result or {}).get("reason")}')
    print(f'  points by period ({source}; each dark shift\'s grace in the lit period before) vs the 1,000 plan '
          f'and the 1,242-point expert replay:')
    points, plan, expert = fold_grace(points), fold_grace(PLAN_1000), fold_grace(EXPERT_BY_PERIOD)
    lit_periods = [p for p in PERIOD_SECONDS if p not in DARK_SHIFTS]
    gap_total = 0
    for period in lit_periods:
        got = points.get(period, 0)
        gap = plan[period] - got
        gap_total += max(0, gap)
        bar = '#' * int(got / 10)
        print(f'    {period:10s} {got:4d}  plan {plan[period]:4d}  expert {expert[period]:4d}  '
              f'{"short " + str(gap) if gap > 0 else "ok":>9s}  {bar}')
    print(f'  biggest gaps to 1,000: ' + ', '.join(
        f'{p} ({plan[p] - points.get(p, 0)})' for p in sorted(lit_periods, key=lambda p: points.get(p, 0) - plan[p])[:3]))
    leak = leaks(frames)
    print('  time leaks (s): ' + ', '.join(f'{k}={v}' for k, v in sorted(leak.items(), key=lambda kv: -kv[1])))
    rate = 8.0  # FUEL per second the champion scores while it has cargo in a lit window
    parked = leak.get('parked_empty_while_lit_s', 0)
    if parked > 2:
        print(f'  -> about {parked:.0f} s parked empty under a lit HUB: try challenger "recirc" '
              f'(worth up to ~{parked * rate:.0f} FUEL if that time becomes scoring).')
    return 0


def print_status():
    champion = load_json(CHAMPION_FILE, None)
    rows = read_history()
    champ = champion_candidate(champion)
    champ_ids = champion_ids(champion)
    print(f'Champion: {champion["name"]}  commit {champion["commit"][:10]}  params {champ["params"] or "{}"}')
    for kind in ('live', 'sim'):
        stats = summary(scores_for(rows, champ_ids, kind))
        evidence = champion.get('evidence', {}).get(kind) if kind == 'live' else None
        line = f'  {kind:4s} trainer matches: {stats}'
        if evidence:
            line += f'   earlier logs: {[e["personal_fuel"] for e in evidence]}'
        print(line)
    best = defaultdict(list)
    for row in rows:
        if row.get('valid'):
            best[(row['kind'], row['candidate']['id'])].append(row['score'])
    names = {row['candidate']['id']: row['candidate'] for row in rows}
    for kind in ('live', 'sim'):
        ranked = sorted(((statistics.fmean(v), len(v), cid) for (k, cid), v in best.items() if k == kind),
                        reverse=True)[:6]
        if ranked:
            print(f'  top {kind} candidates (mean, matches):')
            for mean, n, cid in ranked:
                cand = names[cid]
                marker = ' <- champion' if cid in champ_ids else ''
                if not marker and cand.get('commit') == 'WORKTREE' and candidate_id(cand) != cid:
                    marker = ' (older code)'
                print(f'    {mean:6.0f}  n={n}  {cid}  {cand["name"]} {cand["params"] or "{}"}{marker}')
    gaps = period_gaps(rows, champ_ids, 'live')
    if gaps:
        worst = sorted(gaps.items(), key=lambda item: -item[1])[:3]
        print('  mutations aim at the champion\'s weakest periods: '
              + ', '.join(f'{period} (-{gap:.0f} vs the 1,000 plan)' for period, gap in worst))
    live_best = max((r['score'] for r in rows if r['kind'] == 'live' and r.get('valid')), default=None)
    reference = live_best or max((e['personal_fuel'] for e in champion.get('evidence', {}).get('live', [])), default=0)
    filled = int(30 * min(1, reference / TARGET_FUEL))
    print(f'  progress to {TARGET_FUEL}: [{"#" * filled}{"." * (30 - filled)}] best live {reference}')
    if any(r.get('focus') for r in rows):
        print()
        print_focus(rows)


def cmd_parity(args):
    """Feed one recorded live match to the champion and to the current code with the given settings."""
    fm = load_match_module()
    champion = load_json(CHAMPION_FILE, None)
    params = json.loads(args.params) if args.params else {}
    pair = [champion_candidate(champion), normalize({'name': 'current code', 'commit': 'WORKTREE', 'params': params})]
    frames = [row['observation'] for row in frames_and_result(args.log)[0] if row.get('proposal') and not row['proposal'].get('hold_start')]
    if args.limit:
        frames = frames[:args.limit]
    sentinel = object()  # LivePolicy selects --expert-cycles when a gamepad is present.
    policies = []
    for cand in pair:
        root = code_root(cand['commit'])
        policies.append(fm.LivePolicy(root / CHECKPOINT, root / champion['adapter'], solo_feed=True, code_root=root,
                                      gamepad=sentinel, expert_route=root / champion['route'],
                                      params=cand['params'] or None))
    def ask(policy, obs):
        # Same request as LivePolicy.decide, with a timeout suited to an offline replay.
        policy.process.stdin.write(json.dumps(obs) + '\n')
        policy.process.stdin.flush()
        return policy.response(5.)

    same, differ, kinds = 0, [], Counter()
    with policies[0] as a, policies[1] as b:
        for obs in frames:
            da, db = ask(a, obs), ask(b, obs)
            pa, pb = da['controls'].get('gamepad') or {}, db['controls'].get('gamepad') or {}
            close = pa.keys() == pb.keys() and all(
                abs(pa[k] - pb[k]) < 1e-6 if isinstance(pa[k], float) else pa[k] == pb[k] for k in pa)
            if close:
                same += 1
            else:
                plan = (db['controls'].get('solo_plan') or {}).get('kind')
                kinds[plan] += 1
                differ.append((obs.get('phase'), obs.get('clock_s'), plan))
    total = same + len(differ)
    print(f'{args.log}: {total} recorded decisions. Champion and current code agree on {same} '
          f'({100 * same / max(1, total):.1f}%).')
    if differ:
        print(f'  differing plans in the current code: {dict(kinds)}')
        print(f'  first differences (phase, clock, plan): {differ[:6]}')
    return 0


def cmd_revalidate(args):
    """Re-check every recorded live score with the current rules and rewrite the history."""
    rows = read_history()
    changed = filled = corrected = 0
    for row in rows:
        if row.get('kind') != 'live' or not row.get('valid'):
            continue
        score, source = post_end_correction(row.get('score'), row.get('score_source'), row.get('log', ''))
        if score != row.get('score'):
            print(f'  {row["time"]}  {row["candidate"]["name"]}: {row["score"]} read after the buzzer -> {score}')
            row['reported_score'], row['score'], row['score_source'] = row['score'], score, source
            corrected += 1
        problem = score_problem(row.get('score'), row.get('score_source'), row.get('start_pose'), row.get('log', ''))
        if problem:
            print(f'  {row["time"]}  {row["candidate"]["name"]}: {row["score"]} ({row["score_source"]}) -> {problem}')
            row['valid'], row['reason'] = False, problem
            changed += 1
        elif not row.get('fuel_by_period') and row.get('log'):
            periods, source = logged_periods(None, row['log'])
            if periods:
                row['fuel_by_period'], row['period_source'] = periods, source
                filled += 1
    if changed or filled or corrected:
        shutil.copyfile(HISTORY_FILE, HISTORY_FILE.with_suffix('.jsonl.bak'))
        HISTORY_FILE.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        print(f'Corrected {corrected} final scores read after the buzzer, marked {changed} scores invalid and added '
              f'points per period to {filled} matches from their logs. '
              f'The old history is in {HISTORY_FILE.with_suffix(".jsonl.bak").name}.')
    else:
        print('Every recorded live score passes the current checks.')
    champion = load_json(CHAMPION_FILE, None)
    promoted = champion.get('promoted') if champion else None
    if promoted and (changed or corrected):
        cid = champion_candidate(champion)['id']
        stats = summary(scores_for(rows, cid, promoted.get('by', 'live')))
        previous = summary(scores_for(rows, normalize({**promoted['from'], 'name': promoted['from']['name']})['id'],
                                      promoted.get('by', 'live')))
        champion['promoted'] = {**promoted, 'stats': stats, 'revalidated': datetime.now().isoformat(timespec='seconds')}
        save_json(CHAMPION_FILE, champion)
        print(f'Champion {champion["name"]} after revalidation: {stats}; the champion it replaced: {previous}.')
    print_status()
    return 0


def cmd_promote(args):
    rows = read_history()
    matches = [r['candidate'] for r in rows if r['candidate']['id'] == args.id]
    if not matches:
        sys.exit(f'No candidate {args.id} in {HISTORY_FILE}.')
    champion = load_json(CHAMPION_FILE, None)
    kind = 'live' if any(r['kind'] == 'live' for r in rows if r['candidate']['id'] == args.id) else 'sim'
    promote(champion, matches[-1], rows, kind)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('status', help='show the champion, the best challengers and progress to 1,000')

    def live_options(p):
        p.add_argument('--screen', required=True, help='FRSim capture rectangle LEFT,TOP,WIDTH,HEIGHT')
        p.add_argument('--fps', type=float, default=6.)
        p.add_argument('--seconds', type=float, default=240.)
        p.add_argument('--window-title', default='Rebuilt Sim')
        p.add_argument('--game-build', default=None)
        p.add_argument('--keyboard-controls', action='store_true', help='drive with keys instead of a virtual Xbox pad')

    focus = sub.add_parser('focus', help='train one model: play the current code with the settings in frsim-focus.json every match')
    focus.add_argument('--screen', help='FRSim capture rectangle LEFT,TOP,WIDTH,HEIGHT')
    focus.add_argument('--fps', type=float, default=6.)
    focus.add_argument('--seconds', type=float, default=240.)
    focus.add_argument('--window-title', default='Rebuilt Sim')
    focus.add_argument('--game-build', default=None)
    focus.add_argument('--keyboard-controls', action='store_true', help='drive with keys instead of a virtual Xbox pad')
    focus.add_argument('--matches', type=int, default=20)
    focus.add_argument('--report', action='store_true', help='print the focus model\'s record and stop')
    focus.add_argument('--sim', action='store_true',
                       help='forecast the focus model in the simulator\'s live mode instead of playing FRSim')
    focus.add_argument('--params', help='with --sim: JSON settings to try instead of frsim-focus.json\'s')
    focus.add_argument('--seeds', type=int, default=len(FOCUS_SIM_SEEDS), choices=range(1, len(FOCUS_SIM_SEEDS) + 1))
    focus.add_argument('--held-out', action='store_true',
                       help=f'with --sim: the {len(HELD_OUT_SEEDS)} held-out seeds instead (settings a learner picked)')
    focus.add_argument('--workers', type=int, default=4)
    focus.add_argument('--target', type=float, default=700.,
                       help='stop once the matches show this version clearly above or below this average (0: never)')

    play = sub.add_parser('play', help='run the champion for one live match')
    live_options(play)
    play.add_argument('--record', action='store_true', help='count this match toward the champion statistics')

    live = sub.add_parser('live', help='unattended champion/challenger matches in FRSim')
    live_options(live)
    live.add_argument('--matches', type=int, default=12)
    live.add_argument('--confirm', type=int, default=3, help='matches a challenger needs before promotion')
    live.add_argument('--margin', type=float, default=25., help='FUEL a challenger must gain on average')
    live.add_argument('--champion-every', type=int, default=3, help='re-run the champion after this many challenger matches')
    live.add_argument('--sim-tolerance', type=float, default=.08)
    live.add_argument('--ignore-sim', action='store_true', help='try challengers even if they failed the simulator screen')
    live.add_argument('--allow-dirty', action='store_true')
    live.add_argument('--random-seed', type=int, default=None)

    sim = sub.add_parser('sim', help='screen challengers in the project simulator')
    sim.add_argument('--rounds', type=int, default=4, help='challengers to screen')
    sim.add_argument('--seeds', type=int, default=4, choices=range(1, len(SIM_SEEDS) + 1))
    sim.add_argument('--workers', type=int, default=8)
    sim.add_argument('--margin', type=float, default=25.)
    sim.add_argument('--sim-tolerance', type=float, default=.08,
                     help='reject challengers more than this fraction below the champion in the simulator')
    sim.add_argument('--pose', default=SIM_POSE)
    sim.add_argument('--delay-frame', action=argparse.BooleanOptionalAction, default=True)
    sim.add_argument('--hopper-occlusion', action=argparse.BooleanOptionalAction, default=True)
    sim.add_argument('--random-seed', type=int, default=None)

    an = sub.add_parser('analyze', help='break a live log down by period and time leaks')
    an.add_argument('logs', nargs='+', type=Path)

    sub.add_parser('revalidate', help='re-check recorded live scores (for example OCR misreads) and fix the history')
    pr = sub.add_parser('promote', help='pin a challenger from history as the champion')
    pr.add_argument('id')

    pa = sub.add_parser('parity', help='replay a recorded live match through the champion and the current code')
    pa.add_argument('log', type=Path)
    pa.add_argument('--params', help='JSON settings for the current code, for example {"recirc": true}')
    pa.add_argument('--limit', type=int, default=0)

    args = parser.parse_args()
    if args.command == 'focus' and not args.report and not args.sim and not args.screen:
        parser.error('focus needs --screen (or --report)')
    if args.command == 'status':
        print_status()
        return 0
    if args.command == 'analyze':
        return max(analyze(path) for path in args.logs)
    return {'play': cmd_play, 'live': cmd_live, 'sim': cmd_sim, 'promote': cmd_promote, 'revalidate': cmd_revalidate,
            'parity': cmd_parity, 'focus': cmd_focus}[args.command](args)


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""Train the end-to-end neural-network driver for the REBUILT simulator.

The network sees the field (tools: js/nn/obs.js) and drives the robot directly: movement,
rotation, intake, shoot, pass and outtake, 10 times a second, for the whole match.

How it uses the computer:
  * CPU: one Node.js worker per hardware thread (minus one) plays matches nonstop with the game's
    own physics. Each worker runs the network itself, so no worker ever waits for another.
  * GPU: PyTorch (CUDA) trains the network with PPO on the experience the workers send, while
    they keep playing. New weights go out to the workers between their chunks of experience.

Quick start (see tools/nn/README.md):
  python tools/nn/train.py                      # train (Ctrl+C saves and stops; --resume continues)
  python tools/nn/train.py --bc recordings      # first learn from your recorded driving
  python tools/nn/train.py --bc recordings --bc-only   # just clone your driving and export it
The current network is published to js/nn/driver.json; refresh the game to drive with it.
"""
import argparse
import base64
import collections
import json
import math
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
REW_N = 6  # per step from the workers: dOwnPts, dOppPts, dIntaked, dInactiveFuel, dFoulPtsGiven, margin after
OBS_VERSION = 4
ACT_CONT, ACT_BIN = 3, 4

# Opponent curriculum: a level unlocks once the network wins >= 55% against everything in the
# level before it. Scripted AIs are the game's OpponentAI (strategy, skill).
LEVELS = [
    [('off', None, None)],
    [('ai', 'scorer', 'rookie')],
    [('ai', 'defense', 'rookie'), ('ai', 'hybrid', 'rookie')],
    [('ai', 'scorer', 'regional'), ('ai', 'defense', 'regional'), ('ai', 'hybrid', 'regional')],
    [('ai', 'scorer', 'champs'), ('ai', 'defense', 'champs'), ('ai', 'hybrid', 'champs')],
    [('ai', 'scorer', 'trained'), ('ai', 'defense', 'trained'), ('ai', 'hybrid', 'trained')],
]
SOLO_TARGET = 100  # level 0 counts as "won" when it scores this many points alone
SELFPLAY_LEVEL = 3  # snapshots of itself join the opponent pool from this level on


def okey(o):
    return o[0] if o[0] == 'off' else f'{o[1]}:{o[2]}'


# ---------------------------------------------------------------------------------- networks
def mlp(sizes, act=nn.Tanh, out_gain=1.0):
    layers = []
    for i in range(len(sizes) - 1):
        lin = nn.Linear(sizes[i], sizes[i + 1])
        last = i == len(sizes) - 2
        nn.init.orthogonal_(lin.weight, out_gain if last else math.sqrt(2))
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        if not last:
            layers.append(act())
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, obs_dim, hidden):
        super().__init__()
        self.hidden = list(hidden)
        self.body = nn.Sequential(*mlp([obs_dim, *hidden]), nn.Tanh())  # hidden layers, each tanh
        self.mu = nn.Linear(hidden[-1], ACT_CONT)
        self.lg = nn.Linear(hidden[-1], ACT_BIN)
        nn.init.orthogonal_(self.mu.weight, 0.01)
        nn.init.zeros_(self.mu.bias)
        nn.init.orthogonal_(self.lg.weight, 0.01)
        # start out holding the intake, not shooting, passing or spitting FUEL out
        with torch.no_grad():
            self.lg.bias.copy_(torch.tensor([1.0, -1.0, -2.5, -3.5]))
        self.log_std = nn.Parameter(torch.full((ACT_CONT,), -0.5))

    def forward(self, x):
        h = self.body(x)
        return self.mu(h), self.lg(h)

    def dist_terms(self, x, act):
        mu, lg = self(x)
        ls = self.log_std.clamp(-3.0, 0.5)
        a, b = act[:, :ACT_CONT], act[:, ACT_CONT:]
        lp_c = (-0.5 * ((a - mu) / ls.exp()) ** 2 - ls - 0.5 * math.log(2 * math.pi)).sum(-1)
        lp_b = -nn.functional.binary_cross_entropy_with_logits(lg, b, reduction='none').sum(-1)
        ent_c = (ls + 0.5 * math.log(2 * math.pi * math.e)).sum().expand(x.shape[0])
        p = torch.sigmoid(lg)
        ent_b = nn.functional.binary_cross_entropy_with_logits(lg, p, reduction='none').sum(-1)
        return lp_c + lp_b, ent_c + ent_b, mu, lg


ARCHS = {'mlp': 'a plain network (MLP)', 'attn-gru': 'attention over the objects on the field + memory'}


def make_actor(arch, D, hidden, spec=None):
    """The driving network: 'mlp' (hidden layers) or 'attn-gru' (tools/nn/models.py; spec:
    {layout, field, cfg})."""
    if arch == 'mlp':
        return Actor(D, hidden)
    if arch == 'attn-gru':
        from models import AttnGruActor
        return AttnGruActor(D, spec['layout'], spec['field'], spec.get('cfg'))
    sys.exit(f'Unknown network kind {arch!r} (known: {", ".join(ARCHS)})')


def dist_from(actor, mu, lg, act):
    """Log-probability and entropy of actions act under means mu / logits lg (like Actor.dist_terms)."""
    ls = actor.log_std.clamp(-3.0, 0.5)
    a, b = act[:, :ACT_CONT], act[:, ACT_CONT:]
    lp_c = (-0.5 * ((a - mu) / ls.exp()) ** 2 - ls - 0.5 * math.log(2 * math.pi)).sum(-1)
    lp_b = -nn.functional.binary_cross_entropy_with_logits(lg, b, reduction='none').sum(-1)
    ent_c = (ls + 0.5 * math.log(2 * math.pi * math.e)).sum().expand(mu.shape[0])
    ent_b = nn.functional.binary_cross_entropy_with_logits(lg, torch.sigmoid(lg), reduction='none').sum(-1)
    return lp_c + lp_b, ent_c + ent_b


def new_arch_spec(size='base'):
    """What a new attention + memory network is built from: the observation layout and field size
    (tools/nn/gpusim-params.json, exported from the game) and its size."""
    from models import SIZES
    P = json.loads((Path(__file__).with_name('gpusim-params.json')).read_text())
    return {'layout': P['obs']['layout'], 'field': {'halfL': P['field']['halfL'], 'halfW': P['field']['halfW']}, 'cfg': dict(SIZES[size])}


class RunningNorm:
    """Running mean / variance of the observations (exported with the weights)."""

    def __init__(self, n):
        self.mean = np.zeros(n, np.float64)
        self.var = np.ones(n, np.float64)
        self.count = 1e-4

    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + d * bc / tot
        self.var = (self.var * self.count + bv * bc + d * d * self.count * bc / tot) / tot
        self.count = tot

    @property
    def std(self):
        return np.sqrt(self.var + 1e-8)

    def apply(self, x):
        return np.clip((x - self.mean) / self.std, -10, 10).astype(np.float32)

    def state(self):
        return {'mean': self.mean.tolist(), 'var': self.var.tolist(), 'count': self.count}

    def load(self, s):
        self.mean, self.var, self.count = np.array(s['mean']), np.array(s['var']), s['count']


def upgrade_inputs(ck, new_dim):
    """Grow a checkpoint trained on an older (shorter) observation to new_dim inputs. Blocks are
    only ever appended to the observation, so the new inputs get zero weights: the network acts
    exactly as before until it learns to use them. Returns True if it changed anything."""
    old = ck['obs_dim']
    if old >= new_dim:
        return False
    pad = lambda w: torch.cat([w, torch.zeros(w.shape[0], new_dim - old, dtype=w.dtype, device=w.device)], 1)
    ck['actor']['body.0.weight'] = pad(ck['actor']['body.0.weight'])
    w = ck['critic']['0.weight']
    P = ck.get('priv_dim', 0)  # the GPU trainer's privileged inputs come after the views: keep them as they are
    w, pw = w[:, :w.shape[1] - P], w[:, w.shape[1] - P:]
    k = w.shape[1] // old  # a team critic sees 3 views: grow each
    ck['critic']['0.weight'] = torch.cat([*([pad(b) for b in w.split(old, 1)] if k > 1 else [pad(w)]), pw], 1)
    n = ck['norm']
    n['mean'] = list(n['mean']) + [0.0] * (new_dim - old)
    n['var'] = list(n['var']) + [1.0] * (new_dim - old)
    ck['obs_dim'] = new_dim
    ck['opt'] = None  # the optimizer state no longer matches the first layers: start it fresh
    return True


def team_critic(ck):
    """Give a checkpoint's critic the team view (its own observation, then its two teammates'):
    the new inputs get zero weights, so it judges exactly as before until it learns to use them.
    Returns True if it changed anything."""
    if ck.get('critic_in') == 'team':
        return False
    D = ck['obs_dim']
    w = ck['critic']['0.weight']
    ck['critic']['0.weight'] = torch.cat([w, torch.zeros(w.shape[0], 2 * D, dtype=w.dtype, device=w.device)], 1)
    opt = ck.get('opt')
    if opt:  # the critic's first layer comes right after the actor's parameters
        st = opt['state'].get(len(ck['actor']))
        for key in ('exp_avg', 'exp_avg_sq'):
            if st and key in st and st[key].shape == w.shape:
                st[key] = torch.cat([st[key], torch.zeros(w.shape[0], 2 * D, dtype=st[key].dtype, device=st[key].device)], 1)
    ck['critic_in'] = 'team'
    return True


def critic_priv(ck, P):
    """Fit a checkpoint's critic to P privileged inputs (the GPU trainer's whole-match state,
    after the views; train.py has none, P = 0). New inputs get zero weights, so it judges as before
    until it learns to use them; dropped ones take their part of the judgment with them (the critic
    relearns it). Returns True if it changed anything."""
    old = ck.get('priv_dim', 0)
    if old == P:
        return False
    w = ck['critic']['0.weight']
    fit = lambda t: torch.cat([t[:, :t.shape[1] - old + min(old, P)], torch.zeros(t.shape[0], max(0, P - old), dtype=t.dtype, device=t.device)], 1)
    ck['critic']['0.weight'] = fit(w)
    opt = ck.get('opt')
    if opt:  # the critic's first layer comes right after the actor's parameters
        st = opt['state'].get(len(ck['actor']))
        for key in ('exp_avg', 'exp_avg_sq'):
            if st and key in st and st[key].shape == w.shape:
                st[key] = fit(st[key])
    ck['priv_dim'] = P
    return True


def fold_vnorm(ck):
    """The GPU trainer's critic predicts normalized returns (PopArt, ck['vnorm']): fold the scale
    into its last layer, so it predicts plain returns (for train.py). Returns True if it changed
    anything."""
    v = ck.pop('vnorm', None)
    if not v:
        return False
    last = max(int(k.split('.')[0]) for k in ck['critic'])
    ck['critic'][f'{last}.weight'] = ck['critic'][f'{last}.weight'] * v['sig']
    ck['critic'][f'{last}.bias'] = ck['critic'][f'{last}.bias'] * v['sig'] + v['mu']
    return True


def publish_file(src, dst):
    """Copy the network into place all at once, so the game never reads a half-written file. On
    Windows the swap fails while the game's server is reading the old file: try again shortly, or
    skip this time (the next update publishes again)."""
    dst = Path(dst)
    tmp = dst.with_name(dst.name + '.tmp')
    shutil.copyfile(src, tmp)
    for _ in range(20):
        try:
            os.replace(tmp, dst)
            return True
        except PermissionError:
            time.sleep(0.1)
    try:
        os.remove(tmp)
    except OSError:
        pass
    return False


def export_policy(actor, norm, path, version, info):
    """Write the actor in the JSON format js/nn/policy.js reads."""
    lins = [m for m in actor.body if isinstance(m, nn.Linear)]
    parts = []
    for m in [*lins, actor.mu, actor.lg]:
        parts += [m.weight.detach().float().cpu().numpy().ravel(), m.bias.detach().float().cpu().numpy().ravel()]
    blob = np.concatenate(parts).astype('<f4').tobytes()
    data = {
        'format': 'rebuilt-nn-policy', 'obsVersion': OBS_VERSION, 'obsDim': lins[0].in_features,
        'version': version, 'hidden': actor.hidden, 'activation': 'tanh',
        'obsMean': [float(v) for v in norm.mean], 'obsStd': [float(v) for v in norm.std],
        'logStd': [float(v) for v in actor.log_std.detach().clamp(-3.0, 0.5).cpu()],
        'weights': base64.b64encode(blob).decode('ascii'), 'info': info,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------- workers
class Workers:
    def __init__(self, n, chunk_dir, low_priority=True):
        node = shutil.which('node')
        if not node:
            sys.exit('Node.js was not found on PATH. Install it from https://nodejs.org (LTS) and run "npm install" in the repo.')
        if not (ROOT / 'node_modules' / '@dimforge').exists():
            sys.exit('Missing node_modules: run "npm install" in the repo folder first.')
        self.q = queue.Queue()
        self.procs = []
        env_hook = (ROOT / 'tools' / 'node-env.mjs').as_uri()
        # own process group: Ctrl+C in the console reaches only the trainer, which saves and then
        # stops the workers itself
        flags = 0
        if os.name == 'nt':
            flags = subprocess.CREATE_NEW_PROCESS_GROUP
            if low_priority:
                flags |= subprocess.BELOW_NORMAL_PRIORITY_CLASS  # keep the desktop responsive
        for i in range(n):
            p = subprocess.Popen(
                [node, '--import', env_hook, str(ROOT / 'tools' / 'nn' / 'worker.mjs'), '--id', str(i), '--dir', str(chunk_dir)],
                cwd=str(ROOT), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, bufsize=1, creationflags=flags, start_new_session=os.name != 'nt',
                preexec_fn=(lambda: os.nice(5)) if (os.name != 'nt' and low_priority) else None,
            )
            self.procs.append(p)
            threading.Thread(target=self._read, args=(i, p.stdout), daemon=True).start()
            threading.Thread(target=self._err, args=(i, p.stderr), daemon=True).start()

    def _read(self, i, f):
        for line in f:
            try:
                self.q.put(json.loads(line))
            except json.JSONDecodeError:
                pass
        self.q.put({'type': 'exit', 'id': i})

    def _err(self, i, f):
        for line in f:
            line = line.rstrip()
            if line and 'ExperimentalWarning' not in line:
                print(f'[worker {i}] {line}', file=sys.stderr)

    def broadcast(self, msg):
        line = json.dumps(msg) + '\n'
        for p in self.procs:
            if p.poll() is None:
                try:
                    p.stdin.write(line)
                    p.stdin.flush()
                except (BrokenPipeError, OSError):
                    pass

    def close(self):
        self.broadcast({'cmd': 'stop'})
        t0 = time.time()
        for p in self.procs:
            try:
                p.wait(timeout=max(0.1, 10 - (time.time() - t0)))
            except subprocess.TimeoutExpired:
                p.kill()


def read_chunk(msg):
    n, D, A, R = msg['n'], msg['D'], msg['A'], msg['R']
    raw = np.fromfile(msg['file'], dtype='<f4')
    try:
        os.remove(msg['file'])
    except OSError:
        pass
    o = 0

    def take(k):
        nonlocal o
        a = raw[o:o + k]
        o += k
        return a

    c = {
        'obs': take(n * D).reshape(n, D), 'act': take(n * A).reshape(n, A), 'logp': take(n).copy(),
        'rew': take(n * R).reshape(n, R), 'done': take(n).copy(), 'next': take(D).copy(),
        'h0': take(msg.get('G', 0)).copy(), 'version': msg['version'],
    }
    if msg.get('T'):  # what the scripted teacher would have done at each decision (0 = nothing to say)
        c['tact'], c['ton'] = take(n * A).reshape(n, A), take(n).copy()
    return c


def teacher_loss(mu, lg, ta):
    """How far the network's choice is from the teacher's: drive / turn (squared) and buttons."""
    return ((mu - ta[:, :ACT_CONT]) ** 2).sum(-1) + nn.functional.binary_cross_entropy_with_logits(lg, ta[:, ACT_CONT:], reduction='none').sum(-1)


def load_demos(folder, obs_dim, max_n=None, half=False):
    """Driving to learn from: recordings exported from the game (Record for neural net, *.json)
    and the pre-programmed AIs recorded by tools/nn/record-ai.mjs (*.aidemo). At most max_n
    decisions (a random sample). Returns (obs, actions) or None."""
    obs, act = [], []
    dt = np.float16 if half else np.float32
    for f in sorted(Path(folder).glob('*.json')):
        d = json.loads(f.read_text())
        if d.get('format') != 'rebuilt-nn-demo':
            continue
        if d['obsVersion'] < 2 or d['obsDim'] > obs_dim:
            print(f'skipping {f.name}: recorded with observation v{d["obsVersion"]}')
            continue
        o = np.frombuffer(base64.b64decode(d['obs']), '<f4').reshape(-1, d['obsDim'])
        if d['obsDim'] < obs_dim:  # older recording (1v1): the appended blocks are empty
            o = np.concatenate([o, np.zeros((len(o), obs_dim - d['obsDim']), '<f4')], 1)
        a = np.frombuffer(base64.b64decode(d['act']), '<f4').reshape(-1, ACT_CONT + ACT_BIN)
        obs.append(o.astype(dt))
        act.append(a)
        print(f'  {f.name}: {len(o)} samples ({len(o) / 600:.1f} min of driving)')
    ai = sorted(Path(folder).glob('*.aidemo'))
    n_ai = 0
    for f in ai:
        b = f.read_bytes()
        L = int.from_bytes(b[:4], 'little')
        h = json.loads(b[4:4 + L])
        if h.get('format') != 'rebuilt-nn-aidemo' or h['obsDim'] > obs_dim:
            continue
        n, D, A = h['n'], h['obsDim'], h['actDim']
        o = np.frombuffer(b, '<f2', n * D, 4 + L).reshape(n, D)
        if D < obs_dim:
            o = np.concatenate([o, np.zeros((n, obs_dim - D), '<f2')], 1)
        obs.append(o.astype(dt))
        act.append(np.frombuffer(b, '<f4', n * A, 4 + L + n * D * 2).reshape(n, A))
        n_ai += n
    if ai:
        print(f'  {len(ai)} recorded AI matches: {n_ai:,} decisions')
    if not obs:
        return None
    obs, act = np.concatenate(obs), np.concatenate(act)
    if max_n and len(obs) > max_n:
        keep = np.random.default_rng(0).choice(len(obs), max_n, replace=False)
        obs, act = obs[keep], act[keep]
        print(f'  using a random {max_n:,} of them')
    return obs, act


# ---------------------------------------------------------------------------------- trainer
class Trainer:
    def __init__(self, a):
        self.a = a
        self.dev = torch.device(a.device if a.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu'))
        if self.dev.type == 'cuda':
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.run = ROOT / 'runs' / a.run
        self.run.mkdir(parents=True, exist_ok=True)
        self.obs_dim = None
        self.version = 0
        self.steps = 0
        self.updates = 0
        self.level = 0
        self.t_start = time.time()
        self.episodes = 0
        self.hist = collections.defaultdict(lambda: collections.deque(maxlen=100))  # opp key -> margins
        self.own_hist = collections.defaultdict(lambda: collections.deque(maxlen=100))
        self.pool = []  # self-play snapshot paths
        self.demos = None
        self.parent_policy = None
        self.teacher_start = None  # steps when it started learning from its teacher (--teacher)
        self.teacher_upd0 = None   # (updates then: it only copies it for --teacher-warmup updates)

    # ---- setup
    def build(self, obs_dim, team=False, arch='mlp', spec=None):
        a = self.a
        self.obs_dim = obs_dim
        self.team = team  # a team critic (from the GPU trainer) also sees two teammates' views: zeros here
        self.arch = arch
        self.actor = make_actor(arch, obs_dim, a.hidden, spec).to(self.dev)
        self.rec = getattr(self.actor, 'recurrent', False)
        self.critic = mlp([obs_dim * (3 if team else 1), *a.critic, 1]).to(self.dev)
        self.opt = torch.optim.Adam([*self.actor.parameters(), *self.critic.parameters()], lr=a.lr, eps=1e-5)
        self.norm = RunningNorm(obs_dim)

    def initialize_policy(self, path, obs_dim):
        """Warm-start the actor from an inference export with a fresh optimizer and critic."""
        d = json.loads(Path(path).read_text(encoding='utf-8-sig'))
        if (d.get('format') != 'rebuilt-nn-policy' or d.get('arch', 'mlp') != 'mlp'
                or d.get('activation', 'tanh') != 'tanh' or not 2 <= d.get('obsVersion', 0) <= OBS_VERSION):
            raise ValueError('Expected a compatible tanh MLP policy export')
        old_dim = d['obsDim']
        hidden = d['hidden']
        if not 1 <= old_dim <= obs_dim or not hidden or any(not isinstance(h, int) or h < 1 for h in hidden):
            raise ValueError('Policy has incompatible observation or layer sizes')
        mean, std, log_std = (np.asarray(d[key], dtype=np.float64) for key in ('obsMean', 'obsStd', 'logStd'))
        if (mean.shape != (old_dim,) or std.shape != (old_dim,) or log_std.shape != (ACT_CONT,)
                or any(not np.isfinite(a).all() for a in (mean, std, log_std)) or np.any(std <= 0)):
            raise ValueError('Policy has invalid normalization or exploration values')
        raw = np.frombuffer(base64.b64decode(d['weights'], validate=True), dtype='<f4')
        layers = [old_dim, *hidden]
        expected = sum((m + 1) * n for m, n in zip(layers, layers[1:])) + (hidden[-1] + 1) * (ACT_CONT + ACT_BIN)
        if len(raw) != expected or not np.isfinite(raw).all():
            raise ValueError('Policy contains invalid weights')
        self.a.hidden = hidden
        self.build(obs_dim)
        linear = [m for m in self.actor.body if isinstance(m, nn.Linear)] + [self.actor.mu, self.actor.lg]
        i = 0
        with torch.no_grad():
            for j, layer in enumerate(linear):
                inputs = old_dim if j == 0 else layer.in_features
                shape = (layer.out_features, inputs)
                end = i + math.prod(shape)
                layer.weight.zero_()
                layer.weight[:, :inputs].copy_(torch.from_numpy(raw[i:end].reshape(shape).copy()))
                i = end + layer.out_features
                layer.bias.copy_(torch.from_numpy(raw[end:i].copy()))
            self.actor.log_std.copy_(torch.from_numpy(log_std))
        info = d.get('info') or {}
        self.norm.mean[:old_dim] = mean
        self.norm.var[:old_dim] = np.maximum(0, std ** 2 - 1e-8)
        self.norm.count = max(1, info.get('steps') or 0)
        self.version = d.get('version') or 0
        self.parent_policy = {'run': info.get('run'), 'version': self.version, 'steps': info.get('steps')}
        print(f'Initialized the actor from {path}')

    def save(self):
        ck = {
            'actor': self.actor.state_dict(), 'critic': self.critic.state_dict(), 'opt': self.opt.state_dict(),
            'norm': self.norm.state(), 'version': self.version, 'steps': self.steps, 'updates': self.updates,
            'level': self.level, 'pool': self.pool, 'obs_dim': self.obs_dim, 'hidden': self.a.hidden,
            'critic_sizes': self.a.critic, 'critic_in': 'team' if self.team else 'own', 'episodes': self.episodes,
            'arch': self.arch, 'arch_spec': self.actor.spec() if self.rec else None,
            'hist': {k: list(v) for k, v in self.hist.items()}, 'own_hist': {k: list(v) for k, v in self.own_hist.items()},
            'elapsed': self.elapsed(), 'teacher': self.teacher_key(), 'teacher_start': self.teacher_start,
            'teacher_upd0': self.teacher_upd0,
            'parent_policy': self.parent_policy,
        }
        tmp = self.run / 'ckpt.tmp'
        torch.save(ck, tmp)
        os.replace(tmp, self.run / 'ckpt.pt')

    def load(self):
        if not (self.run / 'ckpt.pt').exists():
            sys.exit(f'Nothing to resume: {self.run / "ckpt.pt"} does not exist.\n'
                     f'Training progress is kept in the runs folder of the copy of the project you trained in. If you '
                     f'downloaded a new copy, copy the old runs folder (and js/nn/driver.json) into it, or leave out --resume to start fresh.')
        ck = torch.load(self.run / 'ckpt.pt', map_location=self.dev, weights_only=False)
        arch = ck.get('arch', 'mlp')
        if arch != 'mlp' and self.obs_dim and ck['obs_dim'] != self.obs_dim:
            sys.exit(f'{self.run.name} has a {ck["obs_dim"]}-number observation and this build {self.obs_dim}: an attention + memory network can\'t grow with it.')
        fold_vnorm(ck)  # (from the GPU trainer: plain returns, no privileged inputs here)
        critic_priv(ck, 0)
        if self.obs_dim and upgrade_inputs(ck, self.obs_dim):
            print(f'Upgraded the network to the new observation ({self.obs_dim} inputs: teammates and all opponents for 3v3)')
        self.a.hidden, self.a.critic = ck['hidden'], ck['critic_sizes']
        self.build(ck['obs_dim'], team=ck.get('critic_in') == 'team', arch=arch, spec=ck.get('arch_spec'))
        if arch != 'mlp':
            print(f'{self.run.name} is {ARCHS[arch]}: it keeps its memory from decision to decision in the full game too.')
        self.actor.load_state_dict(ck['actor'])
        self.critic.load_state_dict(ck['critic'])
        if ck.get('opt'):
            try:
                self.opt.load_state_dict(ck['opt'])
            except ValueError:
                pass  # (another trainer's optimizer layout: start it fresh)
        for g in self.opt.param_groups:
            g['lr'] = self.a.lr
        self.norm.load(ck['norm'])
        self.parent_policy = ck.get('parent_policy')
        self.version, self.steps, self.updates = ck['version'], ck['steps'], ck['updates']
        self.level, self.pool, self.episodes = ck['level'], [p for p in ck['pool'] if Path(p).exists()], ck['episodes']
        for k, v in ck['hist'].items():
            self.hist[k].extend(v)
        for k, v in ck['own_hist'].items():
            self.own_hist[k].extend(v)
        self.t_start = time.time() - ck.get('elapsed', 0)
        if ck.get('teacher') and ck.get('teacher') == self.teacher_key():  # the same teacher: carry on fading it out
            self.teacher_start, self.teacher_upd0 = ck.get('teacher_start'), ck.get('teacher_upd0')
        print(f'Resumed {self.run.name}: {self.steps:,} steps, {self.updates} updates, level {self.level}')

    def elapsed(self):
        return time.time() - self.t_start

    def info(self):
        return {
            'run': self.a.run, 'steps': self.steps, 'updates': self.updates, 'level': self.level,
            'hours': round(self.elapsed() / 3600, 2), 'episodes': self.episodes,
            'date': time.strftime('%Y-%m-%d %H:%M'), 'device': str(self.dev), 'arch': self.arch,
            'vs': {k: round(float(np.mean(v)), 1) for k, v in self.hist.items() if v},
            **({'parentPolicy': self.parent_policy} if self.parent_policy else {}),
        }

    def export(self, path):
        if self.rec:
            self.actor.export(self.norm, path, self.version, self.info(), OBS_VERSION)
        else:
            export_policy(self.actor, self.norm, path, self.version, self.info())

    def publish(self):
        cur = self.run / 'policy' / 'current.json'
        self.export(cur)
        if self.a.publish:
            publish_file(cur, ROOT / 'js' / 'nn' / 'driver.json')
        return cur

    # ---- opponents
    def opponents(self):
        lv = min(self.level, len(LEVELS) - 1)
        out = []
        for li in range(lv + 1):
            for o in LEVELS[li]:
                k = okey(o)
                h = self.hist[k]
                wr = (sum(m > 0 for m in h) / len(h)) if len(h) >= 10 else 0.5
                if o[0] == 'off':
                    w = 1.0 if lv == 0 else 0.1
                else:
                    # prioritize the opponents it doesn't beat yet; older levels still get some play
                    w = (1.0 - wr + 0.15) ** 2 * (1.0 if li == lv else 0.5)
                out.append({'key': k, 'kind': o[0], 'strategy': o[1], 'skill': o[2], 'weight': w})
        if self.level >= SELFPLAY_LEVEL and self.pool:
            tot = sum(o['weight'] for o in out)
            share = tot * 0.4 / len(self.pool)  # self-play is ~30% of matches
            for p in self.pool:
                out.append({'key': 'self', 'kind': 'nn', 'path': str(p), 'weight': share})
        return out

    def check_level(self):
        if self.level >= len(LEVELS) - 1:
            return
        ok = True
        for o in LEVELS[self.level]:
            k = okey(o)
            if o[0] == 'off':
                h = self.own_hist[k]
                ok &= len(h) >= 40 and float(np.mean(h)) >= SOLO_TARGET
            else:
                h = self.hist[k]
                ok &= len(h) >= 40 and sum(m > 0 for m in h) / len(h) >= 0.55
        if ok:
            self.level += 1
            names = ', '.join(okey(o) for o in LEVELS[self.level])
            print(f'\n*** Level {self.level} unlocked: now also playing {names}\n')

    def snapshot(self):
        d = self.run / 'pool'
        d.mkdir(exist_ok=True)
        p = d / f'v{self.version}.json'
        self.export(p)
        self.pool.append(str(p))
        while len(self.pool) > self.a.pool_size:
            old = self.pool.pop(0)
            try:
                os.remove(old)
            except OSError:
                pass

    # ---- behavior cloning (learning from recorded human driving)
    def set_demos(self, obs, act):
        weights = None
        if self.a.replay_profile:
            from replay_profile import demo_weights
            weights = torch.from_numpy(demo_weights(self.a.replay_profile, obs)).to(self.dev)
            print(f'Demonstration weights fitted from {self.a.replay_profile}')
        self.demos = (torch.tensor(self.norm.apply(obs), device=self.dev), torch.tensor(act, device=self.dev), weights)

    def demo_loss(self, indices):
        X, Y, weights = self.demos
        mu, lg = self.actor(X[indices])
        loss = teacher_loss(mu, lg, Y[indices])
        if weights is None:
            return loss.mean()
        weight = weights[indices]
        return (loss * weight).sum() / weight.sum()

    def bc(self, obs, act, epochs):
        a = self.a
        if not a.init_policy:
            self.norm.update(obs)
        self.set_demos(obs, act)
        opt = torch.optim.Adam(self.actor.parameters(), lr=a.lr if a.init_policy else 1e-3)
        n = len(obs)
        print(f'Learning from {n:,} recorded decisions ({n / 600:.1f} min) on {self.dev} ...')
        for ep in range(epochs):
            perm = torch.randperm(n, device=self.dev)
            tot = 0.0
            for i in range(0, n, 1024):
                idx = perm[i:i + 1024]
                loss = self.demo_loss(idx)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(idx)
            if ep % max(1, epochs // 10) == 0 or ep == epochs - 1:
                print(f'  epoch {ep + 1}/{epochs}  loss {tot / n:.4f}')
        # a cloned policy acts with little noise at first so self-play starts out driving like you
        with torch.no_grad():
            self.actor.log_std.fill_(-1.2)
        if a.init_policy:
            self.version += 1

    def bc_loss(self, mb):
        X, _, _ = self.demos
        idx = torch.randint(0, len(X), (mb,), device=self.dev)
        return self.demo_loss(idx)

    # ---- learning from a scripted AI (--teacher): it rides along with every robot the network
    # drives and says what it would do there (the network learns to play like it in the situations
    # it gets itself into, not just the ones the AI would), fading out as trial and error takes over
    def teacher_key(self):
        a = self.a
        if not a.teacher or a.teacher == 'none':
            return None
        return f'{a.teacher}:{a.teacher_skill}' + (':evolved' if a.teacher_brain else '')

    def teacher_brain(self):
        """The strategy evolved by tools/train.mjs --out (--teacher-brain), if any."""
        f = self.a.teacher_brain
        if not f:
            return None
        d = json.loads(Path(f).read_text())
        return d.get('brain', d)

    def teacher_weight(self):
        """(pull of the teacher, copying it only?): for its first --teacher-warmup updates it only
        copies the teacher (no trial and error yet); then the pull fades out over --teacher-steps."""
        a = self.a
        if not self.teacher_key() or self.teacher_start is None or self.teacher_start < 0:
            return 0.0, False
        if self.updates < self.teacher_upd0 + a.teacher_warmup:
            return a.teacher_weight, True
        return a.teacher_weight * max(0.0, 1.0 - (self.steps - self.teacher_start) / max(1.0, a.teacher_steps)), False

    def teacher_cfg(self):
        w, _ = self.teacher_weight()
        if w <= 0:
            return None
        if not hasattr(self, '_tbrain'):
            self._tbrain = self.teacher_brain()
        return {'strategy': self.a.teacher, 'skill': self.a.teacher_skill, 'brain': self._tbrain}

    # ---- PPO
    def win_weight(self):
        """How much the reward is about winning rather than points: grows with the opponent level."""
        if self.a.win_weight is not None:
            return self.a.win_weight
        return {3: 0.3, 4: 0.6, 5: 1.0}.get(self.level, 0.0)

    def reward(self, rew, done, act=None):
        a = self.a
        # points margin (fouls included); as the win weight grows, a squashed margin (closing a
        # gap in a close match counts most) and a bonus for winning at the buzzer take over
        d = rew[:, 0] - rew[:, 1]
        w = self.win_weight()
        r = (1 - 0.7 * w) * d / 10.0
        if rew.shape[1] > 5:
            m = rew[:, 5]
            r = r + w * 15.0 * (np.tanh(m / 40.0) - np.tanh((m - d) / 40.0)) + w * 10.0 * np.sign(m) * done
        # early shaping that fades out: pick up FUEL, don't shoot into an inactive HUB
        k = max(0.0, 1.0 - self.steps / a.shaping_steps) if a.shaping_steps > 0 else 0.0
        r = r + k * (0.03 * rew[:, 2] - 0.02 * rew[:, 3])
        if act is not None:
            # jerky driving costs a little (like the GPU trainer): change of the drive / turn command
            # since the last decision (not across the start of a match), and turning hard
            c = np.clip(act[:, :3], -1, 1)
            prev = np.concatenate([c[:1], c[:-1]])
            fresh = np.concatenate([[1.0], done[:-1]]) > 0.5
            jerk = np.where(fresh, 0.0, ((c - prev) ** 2).sum(1))
            r = r - a.smooth * jerk - a.spin * np.abs(c[:, 2])
        return r.astype(np.float32)

    def value(self, x):
        if self.team:
            x = torch.cat([x, torch.zeros(x.shape[0], 2 * self.obs_dim, device=x.device)], 1)
        return self.critic(x).squeeze(-1)

    def advantages(self, chunks):
        """GAE per chunk (each chunk is one robot's decisions in order)."""
        a = self.a
        with torch.no_grad():
            V = lambda x: self.value(torch.tensor(self.norm.apply(x), device=self.dev)).cpu().numpy()
            adv_l, ret_l = [], []
            for c in chunks:
                v = V(c['obs'])
                vn = V(c['next'][None])[0]
                r, d = self.reward(c['rew'], c['done'], c['act']), c['done']
                n = len(r)
                adv = np.zeros(n, np.float32)
                last = 0.0
                for t in range(n - 1, -1, -1):
                    nv = vn if t == n - 1 else v[t + 1]
                    nonterm = 1.0 - d[t]
                    delta = r[t] + a.gamma * nv * nonterm - v[t]
                    last = delta + a.gamma * a.lam * nonterm * last
                    adv[t] = last
                adv_l.append(adv)
                ret_l.append(adv + v)
        return adv_l, ret_l

    def update_rec(self, chunks):
        """PPO for a network with memory. Each chunk is one robot's decisions in one match, with the
        memory it started with: replayed (without learning) to find its memory every --seq-len
        decisions, then learned from in pieces of that length, many at once."""
        a, dev, L = self.a, self.dev, self.a.seq_len
        obs = np.concatenate([c['obs'] for c in chunks])
        self.norm.update(obs)
        adv_l, ret_l = self.advantages(chunks)
        C, Tm = len(chunks), max(len(c['obs']) for c in chunks)
        Tp = -(-Tm // L) * L
        D, G = self.obs_dim, self.actor.hdim
        def pad(arrs, tail=()):
            out = np.zeros((Tp, C, *tail), np.float32)
            for j, x in enumerate(arrs):
                out[:len(x), j] = x
            return torch.tensor(out, device=dev)
        RAW = pad([c['obs'] for c in chunks], (D,))
        X = torch.tensor(self.norm.apply(RAW.cpu().numpy().reshape(-1, D)), device=dev).view(Tp, C, D)
        ACT = pad([c['act'] for c in chunks], (ACT_CONT + ACT_BIN,))
        LP, ADV, RET = pad([c['logp'] for c in chunks]), pad(adv_l), pad(ret_l)
        DONE = pad([c['done'] for c in chunks])
        M = pad([np.ones(len(c['obs'])) for c in chunks])
        t_w, warm = self.teacher_weight()
        A_ = ACT_CONT + ACT_BIN
        TA = pad([c.get('tact', np.zeros((len(c['obs']), A_), np.float32)) for c in chunks], (A_,))
        TON = pad([c.get('ton', np.zeros(len(c['obs']), np.float32)) for c in chunks])
        H0 = torch.tensor(np.stack([c['h0'] if len(c['h0']) == G else np.zeros(G, np.float32) for c in chunks]), device=dev)
        nb = Tp // L
        with torch.no_grad():                                     # the memory at the start of each piece
            hs, h = [], H0
            for t in range(Tp):
                if t % L == 0:
                    hs.append(h)
                _, _, h = self.actor.step(X[t], RAW[t], h)
                h = h * (1.0 - DONE[t])[:, None]
            S0 = torch.stack(hs).reshape(nb * C, G)
        seg = lambda T: T.view(nb, L, C, *T.shape[2:]).transpose(1, 2).reshape(nb * C, L, *T.shape[2:]).transpose(0, 1)  # [L, nb*C, ...]
        Xs, RAWs, ACTs, LPs, ADVs, RETs, DONEs, Ms, TAs, TONs = map(seg, (X, RAW, ACT, LP, ADV, RET, DONE, M, TA, TON))
        rows = Ms.sum(0).nonzero().squeeze(-1)
        mbr = max(1, a.minibatch // L)
        stats = collections.defaultdict(list)
        for _ in range(a.epochs):
            perm = rows[torch.randperm(len(rows), device=dev)]
            for i in range(0, len(perm), mbr):
                r = perm[i:i + mbr]
                mu, lg = self.actor.seq(Xs[:, r], RAWs[:, r], S0[r], DONEs[:, r])
                m = Ms[:, r].reshape(-1)
                act = ACTs[:, r].reshape(-1, ACT_CONT + ACT_BIN)
                lp, ent = dist_from(self.actor, mu.reshape(-1, ACT_CONT), lg.reshape(-1, ACT_BIN), act)
                lp0 = LPs[:, r].reshape(-1)
                ratio = (lp - lp0).exp()
                ad = ADVs[:, r].reshape(-1)
                ms = m.sum().clamp(min=1)
                am = (ad * m).sum() / ms
                ad = (ad - am) / (((ad - am) ** 2 * m).sum() / ms).sqrt().clamp(min=1e-8)
                pl = -(torch.min(ratio * ad, ratio.clamp(1 - a.clip, 1 + a.clip) * ad) * m).sum() / ms
                vl = 0.5 * (((self.value(Xs[:, r].reshape(-1, D)) - RETs[:, r].reshape(-1)) ** 2) * m).sum() / ms
                e = (ent * m).sum() / ms
                # (while it only copies its teacher, no trial and error yet: the critic still learns)
                loss = a.vf * vl if warm else pl + a.vf * vl - a.ent * e
                if t_w > 0:
                    ton = TONs[:, r].reshape(-1) * m
                    tl = (teacher_loss(mu.reshape(-1, ACT_CONT), lg.reshape(-1, ACT_BIN), TAs[:, r].reshape(-1, A_)) * ton).sum() / ton.sum().clamp(min=1)
                    loss = loss + t_w * tl
                    stats['teacher'].append(tl.item())
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([*self.actor.parameters(), *self.critic.parameters()], 0.5)
                self.opt.step()
                with torch.no_grad():
                    stats['pi'].append(pl.item())
                    stats['v'].append(vl.item())
                    stats['ent'].append(e.item())
                    stats['kl'].append((((lp0 - lp) * m).sum() / ms).item())
                    stats['clip'].append(((((ratio - 1).abs() > a.clip).float() * m).sum() / ms).item())
        self.version += 1
        self.updates += 1
        return {k: float(np.mean(v)) for k, v in stats.items()}

    def update(self, chunks):
        a = self.a
        obs = np.concatenate([c['obs'] for c in chunks])
        self.norm.update(obs)
        adv_l, ret_l = self.advantages(chunks)
        X = torch.tensor(self.norm.apply(obs), device=self.dev)
        ACT = torch.tensor(np.concatenate([c['act'] for c in chunks]), device=self.dev)
        LP = torch.tensor(np.concatenate([c['logp'] for c in chunks]), device=self.dev)
        ADV = torch.tensor(np.concatenate(adv_l), device=self.dev)
        RET = torch.tensor(np.concatenate(ret_l), device=self.dev)
        n = len(X)
        stats = collections.defaultdict(list)
        t_w, warm = self.teacher_weight()
        if t_w > 0:
            A_ = ACT_CONT + ACT_BIN
            TA = torch.tensor(np.concatenate([c.get('tact', np.zeros((len(c['obs']), A_), np.float32)) for c in chunks]), device=self.dev)
            TON = torch.tensor(np.concatenate([c.get('ton', np.zeros(len(c['obs']), np.float32)) for c in chunks]), device=self.dev)
        bc_w = a.bc_weight * max(0.0, 1.0 - self.steps / a.bc_steps) if self.demos is not None and a.bc_steps > 0 else 0.0
        for _ in range(a.epochs):
            perm = torch.randperm(n, device=self.dev)
            for i in range(0, n, a.minibatch):
                idx = perm[i:i + a.minibatch]
                lp, ent, mu, lg = self.actor.dist_terms(X[idx], ACT[idx])
                ratio = (lp - LP[idx]).exp()
                ad = ADV[idx]
                ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                pl = -torch.min(ratio * ad, ratio.clamp(1 - a.clip, 1 + a.clip) * ad).mean()
                vl = 0.5 * ((self.value(X[idx]) - RET[idx]) ** 2).mean()
                loss = a.vf * vl if warm else pl + a.vf * vl - a.ent * ent.mean()
                if t_w > 0:
                    ton = TON[idx]
                    tl = (teacher_loss(mu, lg, TA[idx]) * ton).sum() / ton.sum().clamp(min=1)
                    loss = loss + t_w * tl
                    stats['teacher'].append(tl.item())
                if bc_w > 0:
                    bl = self.bc_loss(len(idx))
                    loss = loss + bc_w * bl
                    stats['bc'].append(bl.item())
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([*self.actor.parameters(), *self.critic.parameters()], 0.5)
                self.opt.step()
                with torch.no_grad():
                    stats['pi'].append(pl.item())
                    stats['v'].append(vl.item())
                    stats['ent'].append(ent.mean().item())
                    stats['kl'].append((LP[idx] - lp).mean().item())
                    stats['clip'].append(((ratio - 1).abs() > a.clip).float().mean().item())
        self.version += 1
        self.updates += 1
        return {k: float(np.mean(v)) for k, v in stats.items()}

    # ---- main loop
    def train(self):
        a = self.a
        chunk_dir = self.run / 'chunks'
        shutil.rmtree(chunk_dir, ignore_errors=True)
        chunk_dir.mkdir(parents=True)
        nw = a.workers or max(1, (os.cpu_count() or 2) - 1)
        print(f'Device: {self.dev}' + (f' ({torch.cuda.get_device_name(0)})' if self.dev.type == 'cuda' else ''))
        print(f'Starting {nw} simulation workers (CPU threads: {os.cpu_count()}) ...')
        W = Workers(nw, chunk_dir, low_priority=not a.full_priority)
        ready = 0
        while ready < nw:
            m = W.q.get(timeout=120)
            if m['type'] == 'ready':
                ready += 1
                if self.obs_dim is None:
                    arch = a.arch or 'mlp'
                    self.build(m['obsDim'], arch=arch, spec=new_arch_spec(a.size) if arch != 'mlp' else None)
            elif m['type'] == 'exit':
                sys.exit('a worker exited during startup (see the messages above)')
        if a.resume:
            self.load()
        if a.bc and self.rec:
            sys.exit('Learning from recordings (--bc) works with the plain network only (recordings are single moments; a network with memory learns from whole stretches of a match).')
        if not a.resume and a.bc:
            demos = load_demos(a.bc, self.obs_dim, max_n=a.bc_max)
            if demos is None:
                sys.exit(f'No recordings found in {a.bc}')
            self.bc(*demos, a.bc_epochs)
        if self.a.resume and a.bc:
            demos = load_demos(a.bc, self.obs_dim, max_n=a.bc_max)
            if demos is not None:
                self.set_demos(*demos)
        if a.level is not None:
            self.level = max(0, min(len(LEVELS) - 1, a.level))
        if self.teacher_key() and self.teacher_start is None:
            self.teacher_start, self.teacher_upd0 = self.steps, self.updates
            if not a.resume:  # a new network follows its own best guess closely while it copies
                with torch.no_grad():
                    self.actor.log_std.fill_(-1.0)
            print(f'Teacher: the {a.teacher_skill} {a.teacher} AI. ' + (f'It only copies it for {a.teacher_warmup} updates, then ' if a.teacher_warmup else 'It ') +
                  f'keeps learning from it (pull {a.teacher_weight}) while it learns by trial and error, fading out over {a.teacher_steps / 1e6:.0f}M decisions.')
        policy = self.publish()

        def config():
            W.broadcast({'cmd': 'config', 'policy': str(policy), 'version': self.version, 'opponents': self.opponents(), 'robots': a.robots, 'chunk': a.chunk, 'teams': a.teams,
                         'teacher': self.teacher_cfg()})

        config()
        stop = {'flag': False}

        def on_sigint(*_):
            if stop['flag']:
                raise KeyboardInterrupt
            stop['flag'] = True
            print('\nStopping after this update (Ctrl+C again to quit right away) ...')

        signal.signal(signal.SIGINT, on_sigint)
        log = open(self.run / 'progress.jsonl', 'a')
        pending, n_pending, n_errors = [], 0, 0
        recent_eps = collections.deque(maxlen=200)
        t_last, steps_last = time.time(), self.steps
        last_save = time.time()
        try:
            while not stop['flag'] and self.steps < a.total_steps:
                try:
                    m = W.q.get(timeout=1.0)
                except queue.Empty:
                    continue
                t = m['type']
                if t == 'chunk':
                    c = read_chunk(m)
                    if c['version'] >= self.version - a.max_lag:
                        pending.append(c)
                        n_pending += len(c['obs'])
                elif t == 'episode':
                    self.episodes += 1
                    self.hist[m['opp']].append(m['margin'])
                    self.own_hist[m['opp']].append(m['own'])
                    recent_eps.append(m)
                elif t == 'error':
                    print(f'[worker {m["id"]}] error: {m["msg"]}', file=sys.stderr)
                    n_errors += 1
                    if n_errors >= 3 * nw and self.episodes == 0:
                        print('Every match is failing (see the errors above); stopping.', file=sys.stderr)
                        break
                elif t == 'exit':
                    print(f'worker {m["id"]} exited', file=sys.stderr)
                if n_pending < a.batch:
                    continue
                t0 = time.time()
                st = self.update_rec(pending) if self.rec else self.update(pending)
                self.steps += n_pending
                upd_s = time.time() - t0
                pending, n_pending = [], 0
                self.check_level()
                if self.level >= SELFPLAY_LEVEL and (not self.pool or self.updates % a.snapshot_every == 0):
                    self.snapshot()
                policy = self.publish()
                config()
                now = time.time()
                sps = (self.steps - steps_last) / max(1e-6, now - t_last)
                t_last, steps_last = now, self.steps
                eps = list(recent_eps)
                by = collections.defaultdict(list)
                for e in eps:
                    by[e['opp']].append(e)
                vs = '  '.join(f'{k} {np.mean([e["margin"] for e in v]):+.0f} ({sum(e["margin"] > 0 for e in v)}/{len(v)})' for k, v in sorted(by.items()))
                own = np.mean([e['own'] for e in eps]) if eps else 0
                gpu = f'  gpu {torch.cuda.max_memory_allocated() / 2**20:.0f}MB' if self.dev.type == 'cuda' else ''
                t_w, warm = self.teacher_weight()
                imit = f'  teacher {st["teacher"]:.3f} (x{t_w:.2f}{", copying it first" if warm else ""})' if 'teacher' in st else ''
                print(f'[{self.elapsed() / 3600:5.2f}h] upd {self.updates:4d}  steps {self.steps / 1e6:7.2f}M  {sps:5.0f} steps/s ({sps * 0.1 / 160 * 3600:.0f} matches/h)  '
                      f'lvl {self.level}  pts {own:5.1f}  ent {st["ent"]:+.2f}  kl {st["kl"]:+.4f}  upd {upd_s:.1f}s{gpu}{imit}')
                if vs:
                    print(f'      vs: {vs}')
                rec = {'t': round(self.elapsed(), 1), 'steps': self.steps, 'updates': self.updates, 'level': self.level, 'sps': round(sps, 1), 'own': round(float(own), 2), **{k: round(v, 5) for k, v in st.items()},
                       'vs': {k: round(float(np.mean([e['margin'] for e in v])), 2) for k, v in by.items()},
                       'win': {k: round(sum(e['margin'] > 0 for e in v) / len(v), 3) for k, v in by.items()},
                       'n': {k: len(v) for k, v in by.items()}, 'trainer': 'real', 'wall': round(time.time()), 'arch': self.arch,
                       'std': [round(v, 4) for v in self.actor.log_std.detach().clamp(-3.0, 0.5).exp().tolist()],
                       'loss': {'policy': round(st['pi'], 5), 'value': round(st['v'], 5), **({'teacher': round(st['teacher'], 5)} if 'teacher' in st else {})},
                       'pull': {'teacher': round(t_w, 4)}, 'winWeight': self.win_weight(), 'gamma': a.gamma}
                log.write(json.dumps(rec) + '\n')
                log.flush()
                recent_eps.clear()
                if self.teacher_key() and self.teacher_start is not None and self.teacher_start >= 0 and t_w == 0:
                    print('\nIt has finished learning from its teacher: on its own from here\n')
                    self.teacher_start = -1  # (done: stays off when resumed)
                if time.time() - last_save > a.save_minutes * 60:
                    self.save()
                    last_save = time.time()
        finally:
            print('Saving ...')
            self.save()
            self.publish()
            W.close()
            log.close()
            shutil.rmtree(chunk_dir, ignore_errors=True)
            print(f'Saved {self.run / "ckpt.pt"}' + (' and js/nn/driver.json' if a.publish else ''))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', default='driver', help='run name (folder under runs/)')
    start = p.add_mutually_exclusive_group()
    start.add_argument('--resume', action='store_true', help='continue the run from runs/<run>/ckpt.pt')
    start.add_argument('--init-policy', type=Path, help='start from a tanh MLP policy JSON in a new run')
    p.add_argument('--workers', type=int, default=0, help='simulation workers (default: CPU threads - 1)')
    p.add_argument('--device', default='auto', help='cuda, cpu or auto')
    p.add_argument('--full-priority', action='store_true', help="don't lower the workers' CPU priority")
    p.add_argument('--total-steps', type=float, default=float('inf'))
    p.add_argument('--level', type=int, default=None, help='start (or continue) at this opponent level (0-5)')
    p.add_argument('--batch', type=int, default=16384, help='decisions per PPO update')
    p.add_argument('--chunk', type=int, default=256, help='decisions per worker chunk')
    p.add_argument('--minibatch', type=int, default=2048)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--gamma', type=float, default=0.995)
    p.add_argument('--lam', type=float, default=0.95)
    p.add_argument('--clip', type=float, default=0.2)
    p.add_argument('--ent', type=float, default=0.003)
    p.add_argument('--vf', type=float, default=0.5)
    p.add_argument('--max-lag', type=int, default=1, help='oldest policy version (behind the current one) whose experience is used')
    p.add_argument('--hidden', type=int, nargs='+', default=[512, 256], help='actor hidden layers of the plain network (runs in the browser)')
    p.add_argument('--arch', choices=list(ARCHS), default=None, help="the network of a new run: 'mlp' (default) or 'attn-gru' (attention + memory). "
                   "A resumed run keeps its own (a GPU-trained attention + memory run continues here as it is)")
    p.add_argument('--size', choices=['base', 'large'], default='base', help='size of a new attention + memory network: base (~0.8M weights) or large (~3.1M)')
    p.add_argument('--seq-len', type=int, default=32, help='a network with memory learns from pieces of this many decisions')
    p.add_argument('--critic', type=int, nargs='+', default=[1024, 512, 256], help='critic hidden layers (GPU only)')
    p.add_argument('--smooth', type=float, default=0.005, help='cost of changing the drive / turn command between decisions (stops twitchy driving)')
    p.add_argument('--spin', type=float, default=0.003, help='cost of turning (it should turn when it needs to, not all the time)')
    p.add_argument('--shaping-steps', type=float, default=20e6, help='steps over which the pickup bonus fades out')
    p.add_argument('--robots', nargs='+', default=['2910', '4414', '8793'], help="robots it learns to drive ('all': every robot)")
    p.add_argument('--teams', type=int, nargs='+', choices=[1, 2, 3], default=[1, 3], help='match sizes (repeat to weight): 1 = 1v1, 3 = 3v3 with its teammates driven by the network too')
    p.add_argument('--win-weight', type=float, default=None, help='fix how much the reward is about winning (default: 0.3 / 0.6 / 1.0 at levels 3 / 4 / 5)')
    p.add_argument('--snapshot-every', type=int, default=25, help='updates between self-play snapshots')
    p.add_argument('--pool-size', type=int, default=8, help='self-play snapshots kept')
    p.add_argument('--save-minutes', type=float, default=10)
    p.add_argument('--no-publish', dest='publish', action='store_false', help="don't write js/nn/driver.json")
    p.add_argument('--bc', help='folder of recordings (exported from the game) to learn from first')
    p.add_argument('--replay-profile', type=Path, help='weight --bc examples by scoring pace from FRSim replay_profile.py')
    p.add_argument('--bc-epochs', type=int, default=30)
    p.add_argument('--bc-max', type=int, default=400000, help='use at most this many recorded decisions (a random sample)')
    p.add_argument('--bc-only', action='store_true', help='only clone the recordings, export and exit')
    p.add_argument('--bc-weight', type=float, default=0.5, help='keep imitating the recordings this much during PPO ...')
    p.add_argument('--bc-steps', type=float, default=10e6, help='... fading out over this many steps')
    p.add_argument('--teacher', choices=['scorer', 'hybrid', 'defense', 'none'], default='none',
                   help='learn from a scripted AI: it rides along with every robot the network drives and says what it would do '
                        '(the network copies it first, then improves on it by trial and error while its pull fades out)')
    p.add_argument('--teacher-skill', default='champs', help="the teacher's skill level: champs, or trained (the shipped evolved strategy)")
    p.add_argument('--teacher-brain', default=None, help='a strategy evolved by tools/train.mjs --out <file> for the teacher (its brain overrides)')
    p.add_argument('--teacher-weight', type=float, default=1.0, help="how strongly it copies the teacher (fades out to 0)")
    p.add_argument('--teacher-steps', type=float, default=40e6, help='decisions over which the pull fades out')
    p.add_argument('--teacher-warmup', type=int, default=30, help='updates at the start in which it only copies the teacher (no trial and error yet)')
    a = p.parse_args()
    if a.replay_profile and not a.bc:
        p.error('--replay-profile requires --bc')
    if a.init_policy and (ROOT / 'runs' / a.run / 'ckpt.pt').exists():
        p.error('--init-policy needs a fresh run. Use --resume to continue an existing checkpoint.')
    if a.init_policy and a.arch not in (None, 'mlp'):
        p.error('--init-policy accepts only an MLP export')
    if a.robots == ['all']:
        a.robots = None
    if a.teacher_brain and not Path(a.teacher_brain).exists():
        print(f'(--teacher-brain {a.teacher_brain} not found: the teacher uses its usual strategy)')
        a.teacher_brain = None

    tr = Trainer(a)
    if a.init_policy:
        try:
            tr.initialize_policy(a.init_policy, OBS_DIM_FROM_JS())
        except (KeyError, OSError, ValueError) as error:
            p.error(f'--init-policy: {error}')
    if a.bc_only:
        if not a.bc:
            sys.exit('--bc-only needs --bc <folder>')
        if tr.obs_dim is None:
            tr.build(OBS_DIM_FROM_JS())
        demos = load_demos(a.bc, tr.obs_dim, max_n=a.bc_max)
        if demos is None:
            sys.exit(f'No recordings found in {a.bc}')
        tr.bc(*demos, a.bc_epochs)
        if a.init_policy:
            tr.save()
        tr.publish()
        print('Exported the cloned driver' + (' to js/nn/driver.json' if a.publish else ''))
        return
    tr.train()


def OBS_DIM_FROM_JS():
    """Ask Node for the observation size (it is defined in js/nn/obs.js)."""
    node = shutil.which('node')
    out = subprocess.run([node, '--import', (ROOT / 'tools' / 'node-env.mjs').as_uri(), '-e',
                          "import('" + (ROOT / 'js' / 'nn' / 'obs.js').as_uri() + "').then(m => console.log(m.OBS_DIM))"],
                         cwd=str(ROOT), capture_output=True, text=True, check=True)
    return int(out.stdout.strip().splitlines()[-1])


if __name__ == '__main__':
    main()

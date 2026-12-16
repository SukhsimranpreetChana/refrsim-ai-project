"""Train the seeing AI with PPO, the way RLGym bots (Necto, Nexto, rlgym-ppo) learn Rocket League.

The RLGym recipe, mapped onto FRSim:
  - a fast simulator in many copies: frsim-transfer.mjs in live mode (FRSim's measured flaws), 20 at a time;
  - an observation builder: frsim-option-policy.mjs optionObservation, only what the live robot has;
  - a lookup-table action parser held for several ticks: every 0.5 s the policy picks one of the seeing AI's
    behaviours (keep the AI's own choice, fire, sweep our zone, go out, come home, pass home, run the wall, follow the expert's path);
  - a reward: the points scored after each choice;
  - PPO: rollout workers play the newest policy, the learner (PyTorch, on the GPU if there is one) improves it
    from what scored, and exports it for the next round.

Choice 0 keeps the hand-written AI's decision and starts out the most likely, so training begins at that AI's
level and learns when overriding it scores more. Every --eval-every rounds the policy plays greedily on the
24 check seeds; tools/nn/frsim-option-policy.json is rewritten only when it beats the best check so far.

--base route trains the other way round: the route (frsim-focus.json's settings) plays, and every 0.5 s the
policy either keeps it or lets the seeing AI drive. Choice 0 follows the route, so training starts at the
route's level. State: runs/ppo-route/; saved policy: tools/nn/frsim-route-policy.json.

Run with the project's PyTorch environment (nn-setup.bat makes it):
  .venv\\Scripts\\python tools/nn/frsim-ppo.py --rounds 150        # continues where it stopped
  .venv\\Scripts\\python tools/nn/frsim-ppo.py --report
State: runs/ppo/. While a live batch (frsim-train.py) runs, it plays 4 matches at a time.
"""
import argparse
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NN = ROOT / 'tools' / 'nn'
RUN = ROOT / 'runs' / 'ppo'
SAVED = NN / 'frsim-option-policy.json'
BRAIN = NN / 'frsim-brain.json'
FOCUS = NN / 'frsim-focus.json'
OPTIONS = ['ai', 'fire', 'home_sweep', 'field_trip', 'go_home', 'pass_home', 'wall_run', 'expert_sweep']
OBS_DIM = 36
# The route as the base (--base route): frsim-option-policy.mjs ROUTE_OPTIONS and ROUTE_OBS_DIM.
ROUTE_OPTIONS = ['route', 'ai']
ROUTE_OBS_DIM = 26
BASE = 'ai'
# --route-params: route settings over frsim-focus.json's for --base route, such as {"route_retime": true}.
ROUTE_EXTRA = {}
CHECK_SEEDS = list(range(72601, 72625))
TRAIN_SEEDS = list(range(90001, 99001))
LIVE_BATCH_WORKERS = 4


def live_batch_running():
    if os.name != 'nt':
        return 'frsim-train.py' in subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout
    query = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe' or Name='py.exe' or Name='pythonw.exe'\" "
             "| ForEach-Object { $_.CommandLine }")
    out = subprocess.run(['powershell', '-NoProfile', '-Command', query], capture_output=True, text=True).stdout
    return 'frsim-train.py' in out


def brain_weights():
    if not BRAIN.exists():
        return {}
    data = json.loads(BRAIN.read_text(encoding='utf-8'))
    return data.get('weights', data)


def focus_params():
    """The route's settings. Live batches may play the learned driver instead (learned_driver); this trains on the route."""
    params = json.loads(FOCUS.read_text(encoding='utf-8'))['params']
    return {name: value for name, value in params.items() if name != 'learned_driver'}


def use_base(base, extra=None):
    """Point the learner at the seeing AI (default) or the route as the controller the policy steers.

    Extra route settings change the game the policy learns, so they get their own run and saved policy:
    {"route_retime": true} trains in runs/ppo-route-route-retime/ and saves frsim-route-policy-route-retime.json.
    """
    global BASE, OPTIONS, OBS_DIM, RUN, SAVED, ROUTE_EXTRA
    BASE = base
    ROUTE_EXTRA = dict(extra or {})
    if base == 'route':
        OPTIONS, OBS_DIM = ROUTE_OPTIONS, ROUTE_OBS_DIM
        tag = '-'.join(k.replace('_', '-') for k in sorted(ROUTE_EXTRA))
        RUN = ROOT / 'runs' / ('ppo-route' + (f'-{tag}' if tag else ''))
        SAVED = NN / ('frsim-route-policy' + (f'-{tag}' if tag else '') + '.json')


def play(seed, policy_path, explore, out_dir):
    """One live-mode match with the policy: (final FUEL scored, decision steps) or None."""
    out = Path(out_dir) / f'r{seed}_{random.randrange(1 << 30)}.json'
    controller = (['--expert-cycles', '--expert-route', str(NN / 'frsim-4414-live-route.json'),
                   '--params', json.dumps(focus_params() | ROUTE_EXTRA, separators=(',', ':'))] if BASE == 'route' else
                  ['--adaptive-cycles', '--brain-weights', json.dumps(brain_weights(), separators=(',', ':'))])
    cmd = ['node', '--import', (ROOT / 'tools/node-env.mjs').as_uri(), str(NN / 'frsim-transfer.mjs'),
           '--benchmark', '--solo-feed', '--drive', 'analog', *controller, '--pose=-3.7415,-3.414,-.2803',
           '--policy', str(ROOT / 'js/nn/shared/all-robot-model.json'),
           '--adapter', str(NN / 'frsim-4414-transfer-heads.json'), '--seed', str(seed),
           '--delay-frame', '--hopper-occlusion', '--live',
           '--option-policy', str(policy_path), '--rollout', str(out)] + (['--explore'] if explore else [])
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode or not out.exists():
        return None
    data = json.loads(out.read_text())
    out.unlink(missing_ok=True)
    return data


def rewards(rollout, scale=.1):
    """Points scored after each decision (the HUD score in the simulator, the true total at the end)."""
    steps = rollout['steps']
    scores, last = [], 0
    for s in steps:
        last = s['score'] if s['score'] is not None else last
        scores.append(last)
    out = [(scores[k + 1] - scores[k]) * scale for k in range(len(steps) - 1)]
    if steps:
        out.append((rollout['final'] - scores[-1]) * scale)
    return out


def discounts(steps, gamma, decide_s=.5):
    """Per-step discount gamma ** (step length / decide_s): a choice held 4 s is discounted as 8 half-second steps."""
    times = [s.get('t') for s in steps]
    if any(t is None for t in times):
        return [gamma] * len(steps)
    lengths = [max(decide_s, b - a) for a, b in zip(times, times[1:])] + [decide_s]
    return [gamma ** (d / decide_s) for d in lengths]


def gae(rew, values, gamma, lam):
    """Advantages and returns; gamma is one discount or one per step (discounts())."""
    gammas = gamma if isinstance(gamma, list) else [gamma] * len(rew)
    adv = [0.] * len(rew)
    nxt, running = 0., 0.
    for k in reversed(range(len(rew))):
        delta = rew[k] + gammas[k] * nxt - values[k]
        running = delta + gammas[k] * lam * running
        adv[k] = running
        nxt = values[k]
    return adv, [a + v for a, v in zip(adv, values)]


def build(torch, hidden=128):
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
            self.policy = nn.Linear(hidden, len(OPTIONS))
            self.value = nn.Linear(hidden, 1)
            for layer in [*self.body, self.policy, self.value]:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, math.sqrt(2))
                    nn.init.zeros_(layer.bias)
            nn.init.orthogonal_(self.policy.weight, .01)
            with torch.no_grad():
                # Start out keeping choice 0 (the AI's own choice, or the route) most of the time: the route 92%,
                # since every hand-over to the AI disrupts it (random 4 s hand-overs 5% of the time cost about 100).
                self.policy.bias[0] = 2.0 if BASE == 'ai' else 2.5
            nn.init.orthogonal_(self.value.weight, 1.)

        def forward(self, x):
            h = self.body(x)
            return self.policy(h), self.value(h).squeeze(-1)

    return Net()


def export(net, path):
    linear = [m for m in net.body if hasattr(m, 'weight')]
    dump = lambda m: {'w': m.weight.detach().cpu().tolist(), 'b': m.bias.detach().cpu().tolist()}
    extra = {'route_params': ROUTE_EXTRA} if BASE == 'route' and ROUTE_EXTRA else {}
    Path(path).write_text(json.dumps({'obs_dim': OBS_DIM, 'options': OPTIONS, **extra, 'hidden': [dump(m) for m in linear],
                                      'policy': dump(net.policy), 'value': dump(net.value)}), encoding='utf-8')


def collect(policy_path, seeds, explore, workers):
    with tempfile.TemporaryDirectory(prefix='frsim-ppo-') as tmp, ThreadPoolExecutor(workers) as pool:
        return [r for r in pool.map(lambda s: play(s, policy_path, explore, tmp), seeds) if r]


def update(torch, net, opt, rollouts, args, device):
    obs, acts, masks, old_logp, rets, advs = [], [], [], [], [], []
    for r in rollouts:
        steps = r['steps']
        if not steps:
            continue
        rew = rewards(r)
        adv, ret = gae(rew, [s['value'] for s in steps], discounts(steps, args.gamma), args.lam)
        for s, a, g in zip(steps, adv, ret):
            obs.append(s['obs']); acts.append(s['action']); masks.append(s['valid'])
            old_logp.append(s['logp']); advs.append(a); rets.append(g)
    t = lambda v, dt=torch.float32: torch.tensor(v, dtype=dt, device=device)
    obs, acts, masks, old_logp, rets, advs = t(obs), t(acts, torch.long), t(masks), t(old_logp), t(rets), t(advs)
    advs = (advs - advs.mean()) / (advs.std() + 1e-8)
    n = len(acts)
    stats = []
    for _ in range(args.epochs):
        order = torch.randperm(n, device=device)
        for start in range(0, n, args.minibatch):
            idx = order[start:start + args.minibatch]
            logits, value = net(obs[idx])
            logits = logits.masked_fill(masks[idx] < .5, -1e9)
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(acts[idx])
            ratio = torch.exp(logp - old_logp[idx])
            a = advs[idx]
            pg = -torch.min(ratio * a, torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * a).mean()
            vf = ((value - rets[idx]) ** 2).mean()
            ent = dist.entropy().mean()
            loss = pg + args.vf_coef * vf - args.ent_coef * ent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), .5)
            opt.step()
            stats.append((pg.item(), vf.item(), ent.item(), ((ratio - 1).abs() > args.clip).float().mean().item()))
    pg, vf, ent, clipped = (statistics.fmean(s[i] for s in stats) for i in range(4))
    return {'decisions': n, 'policy_loss': round(pg, 4), 'value_loss': round(vf, 3), 'entropy': round(ent, 3),
            'clipped': round(clipped, 3)}


def evaluate(policy_path, workers):
    results = collect(policy_path, CHECK_SEEDS, False, workers)
    return statistics.fmean(r['final'] for r in results) if results else -math.inf, len(results)


def train(args):
    import torch
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    RUN.mkdir(parents=True, exist_ok=True)
    net = build(torch).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    state = {'round': 0, 'best': None, 'evals': []}
    ckpt = RUN / 'checkpoint.pt'
    if ckpt.exists() and not args.restart:
        saved = torch.load(ckpt, map_location=device)
        net.load_state_dict(saved['net'])
        opt.load_state_dict(saved['opt'])
        state = saved['state']
    current = RUN / 'current-policy.json'
    export(net, current)
    print(f'PPO on {device}; round {state["round"]}; best check so far {state["best"]}', flush=True)
    if state['best'] is None:
        workers = LIVE_BATCH_WORKERS if live_batch_running() else args.workers
        score, n = evaluate(current, workers)
        state['best'] = round(score, 1)
        state['evals'].append({'round': 0, 'score': state['best']})
        export(net, SAVED)
        print(f'Starting point (greedy: {OPTIONS[0]} throughout) on the {n} check seeds: {score:.0f}', flush=True)
    rnd = random.Random(args.seed + state['round'])
    for _ in range(args.rounds):
        started = time.time()
        state['round'] += 1
        workers = LIVE_BATCH_WORKERS if live_batch_running() else args.workers
        seeds = rnd.sample(TRAIN_SEEDS, args.matches)
        rollouts = collect(current, seeds, True, workers)
        if not rollouts:
            print('No rollouts: check that the simulator runs.', flush=True)
            return 1
        usage = [0] * len(OPTIONS)
        for r in rollouts:
            for s in r['steps']:
                usage[s['action']] += 1
        total = max(1, sum(usage))
        stats = update(torch, net, opt, rollouts, args, device)
        export(net, current)
        line = {'round': state['round'], 'score': round(statistics.fmean(r['final'] for r in rollouts), 1),
                'matches': len(rollouts), 'minutes': round((time.time() - started) / 60, 1), 'workers': workers,
                'usage': {o: round(u / total, 3) for o, u in zip(OPTIONS, usage)}, **stats}
        print(f'Round {line["round"]}: exploring {line["score"]:.0f} over {line["matches"]} matches; choices '
              + ' '.join(f'{o} {100 * v:.0f}%' for o, v in line['usage'].items())
              + f'; entropy {stats["entropy"]}, {line["minutes"]} min', flush=True)
        if state['round'] % args.eval_every == 0:
            score, n = evaluate(current, workers)
            state['evals'].append({'round': state['round'], 'score': round(score, 1)})
            line['check'] = round(score, 1)
            if score > state['best']:
                state['best'] = round(score, 1)
                export(net, SAVED)
            print(f'  check, greedy on {n} seeds: {score:.0f} (best {state["best"]:.0f})', flush=True)
        with (RUN / 'history.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(line) + '\n')
        torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'state': state}, ckpt)
    return 0


def report():
    history = RUN / 'history.jsonl'
    if not history.exists():
        print('No PPO training yet.')
        return 0
    lines = [json.loads(l) for l in history.read_text(encoding='utf-8').splitlines() if l.strip()]
    print(f'{len(lines)} rounds.')
    for l in lines[-12:]:
        print(f'  round {l["round"]:4}: exploring {l["score"]:6.1f}' + (f'  check {l["check"]:6.1f}' if 'check' in l else '')
              + '  ' + ' '.join(f'{o} {100 * v:.0f}%' for o, v in l['usage'].items()))
    checks = [l['check'] for l in lines if 'check' in l]
    if checks:
        print(f'Best check: {max(checks):.0f} (saved in tools/nn/{SAVED.name})')
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rounds', type=int, default=150)
    p.add_argument('--matches', type=int, default=60, help='exploring matches a round')
    p.add_argument('--workers', type=int, default=20)
    p.add_argument('--eval-every', type=int, default=5)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--gamma', type=float, default=.99, help='per 0.5 s decision: looks about 50 s ahead')
    p.add_argument('--lam', type=float, default=.95)
    p.add_argument('--clip', type=float, default=.2)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--minibatch', type=int, default=1024)
    p.add_argument('--vf-coef', type=float, default=.5)
    p.add_argument('--ent-coef', type=float, default=.01)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--restart', action='store_true')
    p.add_argument('--report', action='store_true')
    p.add_argument('--base', choices=['ai', 'route'], default='ai',
                   help='the controller the policy steers: the seeing AI (default) or the route')
    p.add_argument('--route-params', default='',
                   help='JSON route settings over frsim-focus.json\'s for --base route, such as \'{"route_retime": true}\'')
    args = p.parse_args(argv)
    if args.route_params and args.base != 'route':
        p.error('--route-params needs --base route')
    use_base(args.base, json.loads(args.route_params) if args.route_params else None)
    return report() if args.report else train(args)


if __name__ == '__main__':
    sys.exit(main())

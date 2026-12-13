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
OPTIONS = ['ai', 'fire', 'home_sweep', 'field_trip', 'go_home', 'pass_home', 'wall_run', 'expert_sweep']
OBS_DIM = 36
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


def play(seed, policy_path, explore, out_dir):
    """One live-mode match with the policy: (final FUEL scored, decision steps) or None."""
    out = Path(out_dir) / f'r{seed}_{random.randrange(1 << 30)}.json'
    cmd = ['node', '--import', (ROOT / 'tools/node-env.mjs').as_uri(), str(NN / 'frsim-transfer.mjs'),
           '--benchmark', '--solo-feed', '--drive', 'analog', '--adaptive-cycles', '--pose=-3.7415,-3.414,-.2803',
           '--policy', str(ROOT / 'js/nn/shared/all-robot-model.json'),
           '--adapter', str(NN / 'frsim-4414-transfer-heads.json'), '--seed', str(seed),
           '--delay-frame', '--hopper-occlusion', '--live',
           '--brain-weights', json.dumps(brain_weights(), separators=(',', ':')),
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


def gae(rew, values, gamma, lam):
    adv = [0.] * len(rew)
    nxt, running = 0., 0.
    for k in reversed(range(len(rew))):
        delta = rew[k] + gamma * nxt - values[k]
        running = delta + gamma * lam * running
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
                self.policy.bias[0] = 2.0     # start out keeping the AI's own choice about two thirds of the time
            nn.init.orthogonal_(self.value.weight, 1.)

        def forward(self, x):
            h = self.body(x)
            return self.policy(h), self.value(h).squeeze(-1)

    return Net()


def export(net, path):
    linear = [m for m in net.body if hasattr(m, 'weight')]
    dump = lambda m: {'w': m.weight.detach().cpu().tolist(), 'b': m.bias.detach().cpu().tolist()}
    Path(path).write_text(json.dumps({'obs_dim': OBS_DIM, 'options': OPTIONS, 'hidden': [dump(m) for m in linear],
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
        adv, ret = gae(rew, [s['value'] for s in steps], args.gamma, args.lam)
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
        print(f'Starting point (greedy, the AI\'s own choices) on the {n} check seeds: {score:.0f}', flush=True)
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
        print(f'Best check: {max(checks):.0f} (saved in tools/nn/frsim-option-policy.json)')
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
    args = p.parse_args(argv)
    return report() if args.report else train(args)


if __name__ == '__main__':
    sys.exit(main())

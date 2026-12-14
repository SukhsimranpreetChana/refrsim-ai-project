// A learned policy over the seeing AI's behaviours, trained with PPO by frsim-ppo.py (the RLGym recipe:
// an observation builder, a lookup table of actions held for a while, points as the reward, many fast
// simulated matches). Every DECIDE_S it reads what the robot sees and picks one of OPTIONS. Option 0 keeps
// the hand-written AI's own choice, so a policy that always picks it plays exactly like that AI, and
// training only has to learn when overriding it scores more.

export const DECIDE_S = .5;
export const OPTIONS = Object.freeze(['ai', 'fire', 'home_sweep', 'field_trip', 'go_home', 'pass_home', 'wall_run',
  'expert_sweep']);
const PHASES = ['auto', 'transition', 'shift1', 'shift2', 'shift3', 'shift4', 'endgame'];
export const OBS_DIM = 36;

const clip = (v, lo = -3, hi = 3) => Math.max(lo, Math.min(hi, Number.isFinite(v) ? v : 0));

/** The observation: only what the live robot has (its pose, hopper reading, HUD and the FUEL it has seen). */
export function optionObservation(s) {
  const phase = PHASES.map(p => +(s.phase === p));
  const obs = [
    ...phase,
    +s.active, +s.off, +s.inside, +s.reserving, +s.dry,
    clip(s.left / 30), clip((s.clock ?? 0) / 140),
    clip(s.x / 8.3), clip(s.z / 4.1), Math.sin(s.yaw ?? 0), Math.cos(s.yaw ?? 0),
    clip(s.fill), clip(s.load / 100), +s.empty, +s.full,
    clip(s.homeFuel / 60), clip(s.fieldFuel / 120), clip(s.wallFuel / 30),
    clip((s.local?.value ?? -10) / 30), clip((s.local?.target.fuel ?? 0) / 40), clip((s.local?.travel ?? 0) / 5),
    clip((s.field?.value ?? -10) / 30), clip((s.field?.target.fuel ?? 0) / 60), clip((s.field?.travel ?? 0) / 8),
    clip(s.eta / 4), clip(s.rate / 10),
    +(s.job === 'local'), +(s.job === 'field'), clip(s.sinceScore / 10),
  ];
  if (obs.length !== OBS_DIM) throw new Error(`Option observation has ${obs.length} values, expected ${OBS_DIM}`);
  return obs;
}

/**
 * The route as the base (frsim-expert-cycles.mjs with --option-policy): every DECIDE_S the policy either keeps
 * following the route or lets the seeing AI drive until the next decision. Option 0 follows the route, so a
 * policy that always picks it plays exactly like the route.
 */
export const ROUTE_OPTIONS = Object.freeze(['route', 'ai']);
export const ROUTE_OBS_DIM = 26;

export function routeObservation(s) {
  const phase = PHASES.map(p => +(s.phase === p));
  const obs = [
    ...phase,
    +s.active, +s.inside, clip(s.left / 30), clip((s.clock ?? 0) / 140),
    clip(s.x / 8.3), clip(s.z / 4.1), Math.sin(s.yaw ?? 0), Math.cos(s.yaw ?? 0),
    clip(s.fill), +s.empty,
    clip(s.homeFuel / 60), clip(s.fieldFuel / 120), clip(s.wallFuel / 30),
    clip(s.gap / 3), clip(s.targetX / 8.3), clip(s.targetZ / 4.1),
    clip(s.rate / 10), clip(s.sinceScore / 10), +(s.previous === 'ai'),
  ];
  if (obs.length !== ROUTE_OBS_DIM) throw new Error(`Route observation has ${obs.length} values, expected ${ROUTE_OBS_DIM}`);
  return obs;
}

function dense(x, { w, b }) {
  const out = new Array(b.length);
  for (let j = 0; j < b.length; j++) {
    let sum = b[j];
    const row = w[j];
    for (let i = 0; i < x.length; i++) sum += row[i] * x[i];
    out[j] = sum;
  }
  return out;
}

/** The exported network (frsim-ppo.py): tanh hidden layers, then a policy head and a value head. */
export class OptionPolicy {
  constructor(net, { explore = false, random = Math.random, options = OPTIONS, obsDim = OBS_DIM } = {}) {
    if (net.obs_dim !== obsDim || net.options?.join() !== options.join()) {
      throw new Error('The option policy was trained for different observations or options');
    }
    this.net = net;
    this.explore = explore;
    this.random = random;
    this.steps = [];
  }

  evaluate(obs) {
    let h = obs;
    for (const layer of this.net.hidden) h = dense(h, layer).map(Math.tanh);
    const logits = dense(h, this.net.policy);
    const value = dense(h, this.net.value)[0];
    const top = Math.max(...logits);
    const exp = logits.map(l => Math.exp(l - top));
    const total = exp.reduce((a, b) => a + b, 0);
    return { probs: exp.map(e => e / total), value };
  }

  choose(obs, valid) {
    const { probs, value } = this.evaluate(obs);
    const masked = probs.map((p, i) => valid[i] ? p : 0);
    const total = masked.reduce((a, b) => a + b, 0) || 1;
    const p = masked.map(v => v / total);
    let action = 0;
    if (this.explore) {
      let r = this.random(), acc = 0;
      action = p.findIndex(v => (acc += v) >= r);
      if (action < 0) action = 0;
    } else {
      action = p.indexOf(Math.max(...p));
    }
    return { action, logp: Math.log(Math.max(p[action], 1e-8)), value };
  }
}

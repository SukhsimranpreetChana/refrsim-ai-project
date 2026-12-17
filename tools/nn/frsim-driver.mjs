// The learned driver: a network that plays the whole match from what the robot knows, without the route.
//
// Every DRIVER_DECIDE_S it reads an observation (the clock and HUB lights, its pose and speed, its hopper reading, and
// the FUEL world model's counts, field-wide on a 16 x 8 grid and close up around the robot) and moves the sticks, the
// way the Rocket League bots do, as discrete choices:
//   right, forward   field speed along x and along z, 13 steps each from full reverse to full ahead
//   heading          which of 32 directions to face
//   fire             hold the load, or let it go: a shot inside our zone while our HUB is lit, a pass home from
//                    outside while it is dark (the controller's rules decide whether a shot or pass is safe now)
// Obstacle clearance, stall recovery, the post-AUTO pause and shot timing stay with the controller it runs in
// (frsim-expert-cycles.mjs).
//
// frsim-driver.py trains it: first by copying (--record-demo: the route's own command is the answer for every state,
// including those the driver gets itself into), then with PPO in live-mode simulator matches, rewarded for points.
//
// The choices cap what training can reach: --driver-policy route plays the route through them. These score 733 of its
// 742 on held-out tracks. An earlier version chose a 1 m grid cell, one of 3 headings and one of 2 speeds twice a
// second, and scored 437.
import { BLUE, HALF_L, HALF_W, TOWER } from '../../js/constants.js';
import { NavGrid, underTrench } from '../../js/nav.js';
import { blueBumperEdge, GAMEPAD_TURN_RATE } from './frsim-controls.mjs';
import { PERIOD_ENDS } from './frsim-edges.mjs';
import { cellCentre as worldCell } from './frsim-fuel-world.mjs';

// Every camera frame (about 6 a second). Deciding every second frame cost the route 100 points.
export const DRIVER_DECIDE_S = 1 / 6;
export const SPEEDS = Object.freeze([-1, -.78, -.58, -.40, -.25, -.12, 0, .12, .25, .40, .58, .78, 1]);
export const HEADINGS = 32;
export const HEADS = Object.freeze([SPEEDS.length, SPEEDS.length, HEADINGS, 2]);
const GRID_X = 16, GRID_Z = 8, CELLS = GRID_X * GRID_Z;
// Close up: 7 x 7 squares of 0.5 m around the robot.
const NEAR = 7, NEAR_CELL = .5;
const PHASES = ['auto', 'transition', 'shift1', 'shift2', 'shift3', 'shift4', 'endgame'];
const PHASE_ENDS = { auto: 20, ...PERIOD_ENDS };
const MATCH_S = 163;
export const DRIVER_OBS_DIM = PHASES.length + 2 + 6 + 2 + 6 + 3 + 2 + 2 + CELLS + NEAR * NEAR;
const TURN_GAIN = 7;
// The robot may slide along walls closer than the planner's grid allows, as the route does (4414 is 0.40-0.49 m
// from centre to bumper).
const tight = new NavGrid(.36);

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const clip = (v, lo = -3, hi = 3) => clamp(Number.isFinite(v) ? v : 0, lo, hi);
const angleError = (a, b) => Math.atan2(Math.sin(a - b), Math.cos(a - b));
const squash = v => Math.log1p(Math.max(0, v)) / 3;

/** The world model's FUEL: field-wide per 1 m cell, and per 0.5 m square around (x, z). */
export function fuelViews(world, x, z) {
  const far = new Float32Array(CELLS), near = new Float32Array(NEAR * NEAR);
  if (!world) return { far, near };
  const half = NEAR * NEAR_CELL / 2, d = world.d;
  for (let index = 0; index < d.length; index++) {
    if (d[index] < .01) continue;
    const at = worldCell(index);
    far[clamp(Math.floor((at.x + HALF_L) / (2 * HALF_L / GRID_X)), 0, GRID_X - 1) * GRID_Z
      + clamp(Math.floor((at.z + HALF_W) / (2 * HALF_W / GRID_Z)), 0, GRID_Z - 1)] += d[index];
    const i = Math.floor((at.x - x + half) / NEAR_CELL), j = Math.floor((at.z - z + half) / NEAR_CELL);
    if (i >= 0 && i < NEAR && j >= 0 && j < NEAR) near[i * NEAR + j] += d[index];
  }
  return { far, near };
}

/**
 * The observation, from what the live robot has. s: { phase, t, lights, x, z, yaw, vx, vz, inside, trenchOpen,
 * fill, high, intakeRecent, scoreRecent, world }. Its own last command is left out: a network copying a controller
 * that mostly keeps going learns to repeat itself instead of looking.
 */
export function driverObservation(s) {
  const known = Number.isFinite(s.t) && Object.hasOwn(PHASE_ENDS, s.phase);
  const left = known ? PHASE_ENDS[s.phase] - s.t : 0;
  const turn = 2 * Math.PI * left / 25;
  const { far, near } = fuelViews(s.world, s.x, s.z);
  const obs = [
    ...PHASES.map(p => +(s.phase === p)),
    clip(left / 25), clip((s.t ?? 0) / MATCH_S),
    // The time left again, as waves of 25, 12.5 and 6.25 s: half a second is too small a step of left / 25 to learn.
    Math.sin(turn), Math.cos(turn), Math.sin(2 * turn), Math.cos(2 * turn), Math.sin(4 * turn), Math.cos(4 * turn),
    +(s.lights?.blue === true), +(s.lights?.red === true),
    clip(s.x / 8.3), clip(s.z / 4.1), Math.sin(s.yaw ?? 0), Math.cos(s.yaw ?? 0), clip((s.vx ?? 0) / 4), clip((s.vz ?? 0) / 4),
    +Boolean(s.inside), +underTrench(s.x, s.z, .30), +Boolean(s.trenchOpen),
    Number.isFinite(s.fill) ? clip(s.fill, 0, 1.2) : -1, +Boolean(s.high),
    clip((s.intakeRecent ?? 0) / 20), clip((s.scoreRecent ?? 0) / 30),
    ...Array.from(far, squash), ...Array.from(near, squash),
  ];
  if (obs.length !== DRIVER_OBS_DIM) throw new Error(`Driver observation has ${obs.length} values, expected ${DRIVER_OBS_DIM}`);
  return obs;
}

const nearest = value => SPEEDS.reduce((best, s, k) => Math.abs(s - value) < Math.abs(SPEEDS[best] - value) ? k : best, 0);

/**
 * The driver's choices closest to a controller's output: the field speed it sent, the heading it is turning to and
 * whether it fired. The heading comes from the plan's own turn request: the sent turn is ramped up over several
 * frames, so its first frames round to not turning at all. The route turns at 7 rad/s per radian of error, the
 * decisions and the seeing AI at 3.8.
 */
export function actionFor(control, yaw, speed) {
  const { executed } = control, plan = control.solo_plan;
  const wanted = plan?.command?.omega;
  const gain = Number.isFinite(wanted) && !/^expert_(cycle|rejoin)$/.test(plan.kind) ? 3.8 : TURN_GAIN;
  const omega = clamp(Number.isFinite(wanted) ? wanted : executed.omega ?? 0, -GAMEPAD_TURN_RATE, GAMEPAD_TURN_RATE);
  const k = Math.round(((Number.isFinite(yaw) ? yaw : 0) + omega / gain) / (2 * Math.PI / HEADINGS));
  return [nearest((executed.vx ?? 0) / speed), nearest((executed.vz ?? 0) / speed), ((k % HEADINGS) + HEADINGS) % HEADINGS,
    executed.shoot || executed.pass ? 1 : 0];
}

/**
 * The command for a choice, held until the next: field speed, a turn toward the heading, intake on, fire if chosen.
 * fine: the same choice between its steps (DriverPolicy.choose), to drive by in its place.
 */
export function driverCommand(robot, input, action, speed, previousOmega = 0, fine = null) {
  const [i, j, , fire] = action, k = fine?.[2] ?? action[2], stands = !SPEEDS[i] && !SPEEDS[j];
  // Standing still is standing still: live, a stick a little over is raised until the robot moves, at 0.9 m/s.
  let vx = stands ? 0 : (fine?.[0] ?? SPEEDS[i]) * speed, vz = stands ? 0 : (fine?.[1] ?? SPEEDS[j]) * speed;
  const limit = Math.max(1, Math.hypot(vx, vz) / speed);
  vx /= limit;
  vz /= limit;
  // A frame is already old when it drives the sticks: turn from where the robot faces now (as the route does).
  const delay = clamp((input.frame_age_ms ?? 0) / 1000, 0, .2);
  const now = robot.yaw + delay * clamp(previousOmega, -GAMEPAD_TURN_RATE, GAMEPAD_TURN_RATE);
  const omega = Number.isFinite(input.yaw_rad)
    ? clamp(TURN_GAIN * angleError(k * 2 * Math.PI / HEADINGS, now), -GAMEPAD_TURN_RATE, GAMEPAD_TURN_RATE) : 0;
  return { vx, vz, omega, intake: !underTrench(robot.pos.x, robot.pos.z, .32), shoot: fire === 1, pass: false, outtake: false };
}

/** Whether the next quarter second of this command keeps the robot clear of walls and structures. */
export function clearAhead(robot, input, { vx, vz }) {
  let { x, z } = robot.pos;
  // FRSim starts 4414 0.40 m from the side wall, a few cm past the grid's last free square, and the players drive off
  // along the wall from there. It counted as blocked, so until 2026-12-17 every match began with a third of a second
  // sideways, off the wall.
  if (Math.abs(z) > HALF_W - .42 && Math.abs(z) < HALF_W - .36 && vz * z <= 0) z = Math.sign(z) * (HALF_W - .42);
  const px = x + .24 * vx, pz = z + .24 * vz;
  return tight.free(x, z) && tight.free(px, pz) && (input.trench_open === true || !underTrench(px, pz, .12));
}

/**
 * The command, or straight along the TRENCH at the same speed where it would cut the corner into the TRENCH's arm or the
 * side wall. Every match starts under one, and the detour around "an obstacle" there led sideways.
 */
export function alongTrench(robot, input, command) {
  const { x, z } = robot.pos, { vx, vz } = command;
  if (!underTrench(x, z, .30) || Math.abs(vx) < 1 || clearAhead(robot, input, command)) return command;
  const along = { ...command, vx: Math.sign(vx) * Math.hypot(vx, vz), vz: 0 };
  return clearAhead(robot, input, along) ? along : command;
}

// Between our wall and the TOWER's uprights (a robot's centre): how far out, and how far to either side of its middle.
const TOWER_LANE_X = -7.25, TOWER_LANE_HALF = .95, TOWER_Z = HALF_W - TOWER.fy, TOWER_SQUARE = .7;

/**
 * The command, held square to our wall while the robot is between it and the TOWER's uprights. There is room for its width
 * and a hand: sweeping along the wall it fits, but turned 20 degrees on the way it was pinned, and neither backing off nor
 * raising the intake got it out. 1 simulated match in 20 stood there for 14 to 85 s (2026-12-17: 461 points in place of
 * 1,062); with this 1 in 70 does, for 4 to 10 s, when it was already turning as it came in. None of 99 live matches did.
 * Coming in from the front it is turned further than TOWER_SQUARE from that, and is left alone.
 */
export function alongTower(robot, input, command) {
  const { x, z } = robot.pos, { yaw } = robot;
  if (x > TOWER_LANE_X || Math.abs(z - TOWER_Z) > TOWER_LANE_HALF || !Number.isFinite(input.yaw_rad)) return command;
  const square = Math.sign(Math.sin(yaw)) * Math.PI / 2, off = angleError(square, yaw);
  return Math.abs(off) > TOWER_SQUARE ? command
    : { ...command, omega: clamp(TURN_GAIN * off, -GAMEPAD_TURN_RATE, GAMEPAD_TURN_RATE) };
}

const FREE_PUSH = .25, STUCK_M = .12, STUCK_S = 1.2, IDLE_S = 7, BACK_OFF_S = .8, GIVES_S = .4, TURN_STEPS = 4,
  LOOKED_AWAY_S = .7;

/**
 * Backs the robot off when it is stuck, turning as it goes: it has pushed for a while without moving, or stood for
 * longer with our HUB lit and nothing scored. The same view gives the same choice, so nothing else ends it: in one
 * simulated match it wedged between our TOWER's uprights, 17 degrees round from how it went in, and stayed there from
 * shift 4 to the end (740 points, 0 in End Game). A way that gives nothing is left for the next at once.
 *
 * A volley's first point shows 4.7 s after its first FUEL leaves (2.5 s to count, 2.2 s to read), so IDLE_S is longer. At
 * 4 s it stopped 27 volleys in 20 live matches (2026-12-17), most of them in End Game. And it forgets what it saw before
 * a gap: the pause after AUTO counted as 3 s of pushing, and TELEOP began with the robot backing away from home.
 */
export class Unstick {
  constructor() {
    this.from = null;       // where and when it last got anywhere
    this.pushing = null;    // since when it has pushed there
    this.score = null;      // the last score, and when it last rose
    this.move = null;       // the way out: { choice: [right, forward, heading], at, until, x, z }
    this.tries = 0;
    this.last = null;       // when it last looked
  }

  /** The speeds and heading to choose in place of the driver's, or null. lit: our HUB is. score: ours on the HUD. */
  update({ x, z }, now, [i, j], { yaw = 0, lit = false, score = null } = {}) {
    if (now - (this.last ?? now) > LOOKED_AWAY_S) this.from = this.pushing = this.move = this.score = null;
    this.last = now;
    if (!this.score || (score ?? 0) > this.score.points) this.score = { points: score ?? 0, t: now };
    else if (score === null) this.score.t = now;      // unread: that says nothing about the volley
    const move = this.move;
    if (move) {
      const gives = Math.hypot(x - move.x, z - move.z) > .05;
      if (now < move.until && (gives || now - move.at < GIVES_S)) return move.choice;
      if (!gives && this.tries % 8) return this.backOff(x, z, now, yaw);
      this.move = this.from = null;
    }
    if (!this.from || Math.hypot(x - this.from.x, z - this.from.z) > STUCK_M) {
      this.from = { x, z, t: now };
      this.pushing = null;
    }
    if (Math.hypot(SPEEDS[i], SPEEDS[j]) < FREE_PUSH) this.pushing = null;
    else this.pushing ??= now;
    const idle = lit && now - Math.max(this.from.t, this.score.t) >= IDLE_S;
    if (!idle && !(this.pushing !== null && now - this.pushing >= STUCK_S)) return null;
    // Straight back first, then to either side of that; a way with room to go before one without.
    const back = Math.round(Math.atan2(-SPEEDS[j], -SPEEDS[i]) / (Math.PI / 4));
    const ways = [0, 1, -1, 2, -2, 3, -3, 4].map(n => (back + n) * Math.PI / 4);
    const open = way => tight.free(x + .5 * Math.cos(way), z + .5 * Math.sin(way));
    this.ways = [...ways.filter(open), ...ways.filter(way => !open(way))];
    this.tries = 0;
    return this.backOff(x, z, now, yaw);
  }

  backOff(x, z, now, yaw) {
    const way = this.ways[this.tries++ % 8];
    const facing = Math.round(yaw / (2 * Math.PI / HEADINGS)) + (this.tries % 2 ? TURN_STEPS : -TURN_STEPS);
    this.move = { at: now, until: now + BACK_OFF_S, x, z,
      choice: [nearest(.6 * Math.cos(way)), nearest(.6 * Math.sin(way)), ((facing % HEADINGS) + HEADINGS) % HEADINGS] };
    return this.move.choice;
  }
}

/**
 * Whether the trigger passes home now: out of our zone, and staying out while the press lasts, with our HUB dark. FRSim's
 * passes get there from anywhere: of 4,519 in 15 replays 95% landed in our zone, 96% from within 1.1 m of the middle and
 * 98% while turning faster than 3 rad/s. Until 2026-12-17 lanes round the HUBs, the middle and turning were ruled out;
 * live that blocked the trigger for 5 s of each two dark shifts, with a full hopper that could take in nothing more.
 */
export function passClear(robot, input, { vx }) {
  const { x, z } = robot.pos;
  if (input.inside_blue_zone !== false || input.hub_lights?.blue !== false || input.hub_lights?.red === false
      || !/^shift[1-4]$/.test(input.phase ?? '') || underTrench(x, z, .32)) return false;
  return x + .42 * Math.min(vx, input.velocity_mps?.[0] ?? 0, 0) > blueBumperEdge(input.yaw_rad) + .15;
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

function softmax(logits) {
  const top = Math.max(...logits);
  const exp = logits.map(l => Math.exp(l - top));
  const total = exp.reduce((a, b) => a + b, 0);
  return exp.map(e => e / total);
}

/** The share of a normal distribution below z (Abramowitz and Stegun 26.2.17). */
function normalShare(z) {
  const t = 1 / (1 + .2316419 * Math.abs(z));
  const tail = Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI)
    * t * (.319381530 + t * (-.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  return z > 0 ? 1 - tail : tail;
}

/** The exported network (frsim-driver.py): tanh hidden layers, one softmax head per choice, and a value head. */
export class DriverPolicy {
  /** memory: how much like the last one each exploring draw is (draw). */
  constructor(net, { explore = false, random = Math.random, memory = 0 } = {}) {
    if (net.obs_dim !== DRIVER_OBS_DIM || net.heads?.join() !== HEADS.join()) {
      throw new Error('The driver policy was trained for different observations or choices');
    }
    this.net = net;
    this.explore = explore;
    this.random = random;
    this.memory = memory;
    this.leaning = HEADS.map(() => null);
    this.steps = [];
  }

  /**
   * The random number a head's choice is drawn with. Each choice stays as likely as the network says, but with a memory a
   * leaning lasts (0.7: about half a second). Drawn afresh six times a second the leanings cancel out, and nothing ever
   * tries pushing a pile for a whole second.
   */
  draw(head) {
    const fresh = this.random();
    if (!this.memory) return fresh;
    const normal = Math.sqrt(-2 * Math.log(1 - fresh)) * Math.cos(2 * Math.PI * this.random()), last = this.leaning[head];
    this.leaning[head] = last === null ? normal : this.memory * last + Math.sqrt(1 - this.memory ** 2) * normal;
    return normalShare(this.leaning[head]);
  }

  evaluate(obs) {
    let h = obs;
    for (const layer of this.net.hidden) h = dense(h, layer).map(Math.tanh);
    const logits = dense(h, this.net.policy);
    const heads = [];
    let at = 0;
    for (const size of HEADS) {
      heads.push(softmax(logits.slice(at, at + size)));
      at += size;
    }
    return { heads, value: dense(h, this.net.value)[0] };
  }

  /** greedy: the likeliest choice of each, even while exploring (a held start: nothing is learned from it). */
  choose(obs, _answer = null, { greedy = false } = {}) {
    const { heads, value } = this.evaluate(obs), sampling = this.explore && !greedy;
    const action = [];
    let logp = 0;
    for (const [head, p] of heads.entries()) {
      let k = p.indexOf(Math.max(...p));
      if (sampling) {
        const r = this.draw(head);
        let acc = 0;
        k = p.findIndex(v => (acc += v) >= r);
        if (k < 0) k = p.length - 1;
      }
      action.push(k);
      logp += Math.log(Math.max(p[k], 1e-8));
    }
    return { action, logp, value, fine: sampling ? null : this.between(heads, action) };
  }

  /**
   * The sticks and heading between the likeliest step and its neighbours, by how likely each is. Played as whole steps
   * the choice flickers between neighbours, and every change of speed costs FRSim's 4414 shots. Round 516 scored 1,053
   * this way and 1,020 in whole steps (32 tracks, +32 ±15).
   */
  between(heads, action) {
    const near = (p, k, at, wrap) => {
      let weight = 0, sum = 0;
      for (const n of [-1, 0, 1]) {
        const i = wrap ? (k + n + p.length) % p.length : k + n;
        if (!(p[i] > 0)) continue;
        weight += p[i];
        sum += p[i] * at(i, n);
      }
      return sum / weight;
    };
    return [near(heads[0], action[0], i => SPEEDS[i]), near(heads[1], action[1], i => SPEEDS[i]),
      action[2] + near(heads[2], action[2], (_, n) => n, true)];
  }
}

/**
 * --driver-policy route: the route's own commands played through the driver's choices. What it scores is the most a
 * perfect copy could, so it separates a network that copies badly from choices that can't express the route.
 */
export class RouteThroughDriver {
  constructor() {
    this.fromRoute = true;
    this.steps = [];
  }

  choose(obs, answer) {
    return { action: answer, logp: 0, value: 0 };
  }
}

/**
 * --record-demo: at each decision, the observation and the route's answer to it.
 * perturb (--demo-perturb): the chance per second of knocking the robot off the route's path for 0.6-1.6 s.
 * mix (--demo-mix, with --driver-policy): the share of the match after the opening that the learned driver drives, in
 * turns of 3-10 s. Either way the route keeps answering, so the demonstrations show the way out of the states a
 * drifting driver gets into.
 */
export class DemoRecorder {
  constructor({ perturb = 0, mix = 0, random = Math.random } = {}) {
    this.decisions = [];
    this.perturb = perturb;
    this.mix = mix;
    this.random = random;
    this.driverTurn = null;
    this.turnUntil = -Infinity;
    this.knock = null;
    this.turns = 0;
  }

  /** Whether the learned driver, not the route, drives at match time t. The route always plays the first 4 s. */
  driverDrives(t, now) {
    if (!this.mix || !Number.isFinite(t) || t < 4) return false;
    if (now >= this.turnUntil) {
      this.driverTurn = this.driverTurn === null ? this.random() < this.mix : !this.driverTurn;
      const length = 3 + 7 * this.random();
      this.turnUntil = now + (this.driverTurn ? length : length * (1 - this.mix) / this.mix);
      if (this.driverTurn) this.turns++;
    }
    return this.driverTurn;
  }

  /** The knock in force at match time t, if any: a drive in a random direction (field m/s). Called once a frame. */
  knockAt(t, now) {
    if (!this.perturb || !Number.isFinite(t) || t < 4) return null;
    if (this.knock && now < this.knock.until) return this.knock;
    this.knock = null;
    if (this.random() >= this.perturb / 6) return null;
    const angle = 2 * Math.PI * this.random(), speed = 1.2 + 1.8 * this.random();
    this.knock = { vx: speed * Math.cos(angle), vz: speed * Math.sin(angle), until: now + .6 + this.random() };
    this.turns++;
    return this.knock;
  }
}

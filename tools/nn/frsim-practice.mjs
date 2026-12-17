// Practice for the learned driver (frsim-driver.py ppo): fields it can't have memorised, and turns at trying piles.
//
// FRSim stages the same FUEL in the same rows and our robot always starts under the same TRENCH, so a path that worked
// once keeps working, and a driver trained only there learns the path instead of looking for FUEL. A practice field
// (frsim-transfer.mjs --vary SEED) moves FUEL into piles at random places, starts the robot anywhere along the line
// and changes how far and how wide the HUB rolls FUEL back out.
import { BLUE, HALF_L, HALF_W, TIMING } from '../../js/constants.js';
import { Field } from '../../js/field.js';
import { NavGrid } from '../../js/nav.js';
import { HEADINGS, SPEEDS } from './frsim-driver.mjs';

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
// A FUEL is 0.15 m across: clear of walls and structures by its radius.
const carpet = new NavGrid(.12);
const robots = new NavGrid(.43);
const PITCH = .156;
const ROBOT_CLEAR = .68;
const HUB_X = Math.abs(Field.hubCenter(BLUE).x);
// Robot centres on the starting line: under a TRENCH (4414's usual start, and its mirror), beside a BUMP, in front of
// the HUB. Under a TRENCH the robot is against the wall, its intake along it (frsim_live_vision.py START).
const STARTS = [[-3.757, -3.637], [-3.757, 3.637], [-4.66, -1.524], [-4.66, 1.524], [-4.66, 0]];

/**
 * A practice field. count: FUEL staged in the neutral zone. real: its own staged [x, z] positions, some of which stay.
 * Returns { points: [x, z] per FUEL, start: [x, z, yaw], exitScale, exitSpread } (the last two multiply and add).
 */
export function practiceField(random, count, real = []) {
  const taken = new Set();
  const key = (x, z) => `${Math.round(x / PITCH)},${Math.round(z / PITCH)}`;
  const points = [];
  const [sx, sz] = random() < .4 ? STARTS[0] : STARTS[Math.floor(STARTS.length * random())];
  const trench = Math.abs(sz) > 3;
  const start = [sx, sz + (trench ? 0 : .3 * (random() - .5)), trench ? Math.sign(sz) * 1.583 : .5 * (random() - .5)];
  const put = (x, z) => {
    // Not under the robot either: a pile there wedged it for a whole match.
    if (Math.hypot(x - start[0], z - start[1]) < ROBOT_CLEAR) return false;
    // Not on the BUMPs' slopes or under a TRENCH, either side.
    if (points.length >= count || taken.has(key(x, z)) || !carpet.free(x, z) || Math.abs(Math.abs(x) - HUB_X) < .75) return false;
    taken.add(key(x, z));
    points.push([x, z]);
    return true;
  };
  // Some of the real rows stay: all of one side, or a random share.
  const keep = random(), side = random() < .5 ? -1 : 1, oneSided = random() < .35;
  for (const [x, z] of real) {
    if (oneSided ? z * side > 0 : random() < .6 * keep) put(Math.round(x / PITCH) * PITCH, Math.round(z / PITCH) * PITCH);
  }
  // The rest in 4-11 piles between our wall and 3.5 m past the middle, a fifth of them in our own zone.
  const piles = 4 + Math.floor(8 * random());
  for (let n = 0, tries = 0; points.length < count && tries < 400; tries++) {
    const home = random() < .2;
    const cx = home ? -HALF_L + .4 + 3.2 * random() : -2.6 + 6.1 * random(), cz = (2 * random() - 1) * (HALF_W - .4);
    if (!carpet.free(cx, cz)) continue;
    const size = Math.round((count / piles) * (.5 + random()));
    const ring = .5 * PITCH * Math.sqrt(size / .8) * (1 + 1.2 * random());
    const spots = [];
    for (let x = -ring; x <= ring; x += PITCH) for (let z = -ring; z <= ring; z += PITCH) if (Math.hypot(x, z) <= ring) spots.push([x, z]);
    spots.sort(() => random() - .5);
    let placed = 0;
    for (const [x, z] of spots) if (placed < size && put(Math.round((cx + x) / PITCH) * PITCH, Math.round((cz + z) / PITCH) * PITCH)) placed++;
    n++;
  }
  return { points, start, exitScale: .8 + .4 * random(), exitSpread: 30 * (random() - .3) };
}

// Match time (AUTO 0-20 s, the pause to 23, the transition to 33...) against the game's TELEOP clock.
const TELEOP_FROM = TIMING.auto + TIMING.autoGap;

/** A moment of a match a later one can start from: where our robot and the FUEL are, and how much it holds. */
export function takeMoment(game) {
  const { robot, match, fuel } = game, round = v => +v.toFixed(2);
  return { t: round(match.phaseTime + TELEOP_FROM), x: round(robot.pos.x), z: round(robot.pos.z), yaw: round(robot.yaw),
    hopper: robot.stored.length, fuel: fuel.balls.filter(b => b.state === 'field' && b.pos.y < .3).map(b => [round(b.pos.x), round(b.pos.z)]) };
}

/**
 * Start the match from a moment: one of ours (--moments), or of an expert's replay (frsim-driver.py moments). The robot
 * is already at its pose with min(8, hopper) preloaded. Blue won AUTO, as our matches go, so it is dark in shift 1.
 */
export function startMoment(game, moment) {
  const { robot, match, fuel } = game;
  robot.intakeDeploy = 1;
  const loose = fuel.balls.filter(b => b.state === 'field');
  robot.loadFuel(loose.splice(0, Math.max(0, moment.hopper - robot.stored.length)));
  // FUEL that was in the air or inside a HUB then comes to rest where our HUB returns it.
  const carpetFuel = moment.fuel.filter(([x, z]) => Math.hypot(x - moment.x, z - moment.z) >= ROBOT_CLEAR);
  loose.forEach((ball, k) => {
    const [x, z] = carpetFuel[k] ?? [-1.2 + .16 * ((k * 7) % 10 - 5), .16 * ((k * 3) % 14 - 7)];
    fuel._place(ball, clamp(x, -HALF_L + .08, HALF_L - .08), .077, clamp(z, -HALF_W + .08, HALF_W - .08));
  });
  match.phase = 'teleop';
  match.phaseTime = moment.t - TELEOP_FROM;
  match.t = moment.t + TIMING.preMatch;
  match.firstInactive = 'blue';
  match.score.blue.autoFuel = 100;
  match.lastShift = match.shiftIndex();
  match.prevActive = { blue: match.hubActive('blue'), red: match.hubActive('red') };
  // When our light went out, for the FUEL that still counts just after it. Until 2026-12-17 it scored nothing in a clip.
  if (!match.prevActive.blue) match.lastDeactivate.blue = match.t - (moment.t - TELEOP_FROM - TIMING.transition) % (2 * TIMING.shift);
}

// The first load is home and the first shots can leave; late in shift 2 is this much further on (78 s is 20).
const LATE_FROM_S = 5.3, LATE_BY_S = 58, HOME_X = -4;

/**
 * Plays AUTO at home as the driver plays late in shift 2 (--late-auto UNTIL, while exploring): it is shown that clock in
 * place of its own. With 60 FUEL lying round it, it parked from 5 to 14 s of AUTO and took in none, then left for more;
 * in shift 2 it sweeps as it shoots, and shown shift 2's clock round 660 scored 148 in AUTO, not 116. What it does not know
 * is what to do next, empty as TELEOP begins. So it learns from these turns only where they turn out better, and from the
 * rest of the opening by itself.
 */
export class LateShift {
  constructor(driver, until) {
    this.driver = driver;
    this.until = until;
  }

  choose(_world, { x, t, seen }) {
    if (!Number.isFinite(t) || t < LATE_FROM_S || t >= this.until || !(x < HOME_X)) return null;
    return this.driver.choose(seen({ phase: 'shift2', t: t + LATE_BY_S })).action.slice(0, 3);
  }
}

/**
 * Turns at trying a pile while exploring (--seek): about one every `every` seconds, for 2-5 s, the robot drives intake
 * first through a pile picked from the FUEL world model instead of playing the driver's choice. Small random changes to
 * the sticks six times a second cancel out, so on its own the driver would only ever try its usual path a little to
 * the left or right. The trainer learns from a turn only if it paid (frsim-driver.py).
 */
export class SeekTurns {
  constructor(random, every = 14) {
    this.random = random;
    this.every = every;
    this.turn = null;
    this.last = null;
    this.turns = 0;
  }

  /** The [right, forward, heading] choice for this decision, or null while the driver plays its own. */
  choose(world, { x, z, yaw, fill, t, now }, speed) {
    const dt = this.last === null ? 0 : clamp(now - this.last, 0, .5);
    this.last = now;
    if (!world || !Number.isFinite(t) || !Number.isFinite(x) || t < 1) return null;
    if (this.turn && (now > this.turn.until || fill > .95)) this.turn = null;
    if (!this.turn) {
      if (this.random() >= dt / this.every || fill > .8) return null;
      const target = this.pile(world, x, z);
      if (!target) return null;
      this.turn = { target, until: now + 2 + 3 * this.random() };
      this.turns++;
    }
    let { target } = this.turn;
    if (Math.hypot(target.x - x, target.z - z) < .35) {
      // Through it: on to the next pile from here.
      target = this.turn.target = this.pile(world, x, z) ?? target;
    }
    const step = robots.los(x, z, target.x, target.z) ? target
      : robots.plan(x, z, target.x, target.z).find(p => Math.hypot(p.x - x, p.z - z) > .3) ?? target;
    const d = Math.max(.05, Math.hypot(step.x - x, step.z - z));
    const pace = Math.hypot(target.x - x, target.z - z) < 1 ? .58 : 1;
    const ux = (step.x - x) / d, uz = (step.z - z) / d;
    const nearest = v => SPEEDS.reduce((best, s, k) => Math.abs(s - v) < Math.abs(SPEEDS[best] - v) ? k : best, 0);
    const k = Math.round(Math.atan2(-uz, ux) / (2 * Math.PI / HEADINGS));
    return [nearest(pace * ux), nearest(pace * uz), ((k % HEADINGS) + HEADINGS) % HEADINGS];
  }

  /** One of the best few piles: FUEL within about 0.75 m, per second of getting there. */
  pile(world, x, z) {
    const blocks = world.blocks(.5), options = [];
    for (const key of blocks.keys()) {
      const [i, j] = key.split(',').map(Number);
      const at = { x: -HALF_L + (i + .5) * .5, z: -HALF_W + (j + .5) * .5 };
      if (at.x > 4 || Math.hypot(at.x - x, at.z - z) < .5) continue;
      let fuel = 0;
      for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) fuel += blocks.get(`${i + a},${j + b}`) ?? 0;
      if (fuel < 8) continue;
      const free = robots.free(at.x, at.z) ? at : robots.center(robots.nearestFree(robots.cell(at.x, at.z)));
      options.push({ ...free, fuel, worth: fuel / (Math.hypot(at.x - x, at.z - z) / 3.5 + 1.2) });
    }
    options.sort((a, b) => b.worth - a.worth);
    // Far enough apart to be different piles.
    const best = [];
    for (const o of options) if (best.length < 4 && best.every(b => Math.hypot(b.x - o.x, b.z - o.z) > 1)) best.push(o);
    return best.length ? best[Math.floor(this.random() ** 1.5 * best.length)] : null;
  }
}

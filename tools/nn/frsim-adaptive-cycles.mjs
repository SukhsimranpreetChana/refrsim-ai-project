import { BLUE, BUMP, HALF_L, HALF_W, HUB, TRENCH } from '../../js/constants.js';
import { Field } from '../../js/field.js';
import { obstacleAt, towerRect, underTrench } from '../../js/nav.js';
import { returnLane, towerPickup, wallPickup } from '../../js/tactical4414.js';
import { feedLane, fieldNavigation, gamepadControl, GAMEPAD_TURN_RATE, keyboardCommand } from './frsim-controls.mjs';
import { DrivePlanner } from './frsim-drive-planner.mjs';
import { LiveCycles } from './frsim-live-cycles.mjs';
import { railSweep, scoringWindow, SoloPlanner, sweepCandidates } from './frsim-solo-planner.mjs';
import { DECIDE_S, OPTIONS, optionObservation } from './frsim-option-policy.mjs';
import { expertPose, expertRoute } from './frsim-expert-cycles.mjs';

const hub = Field.hubCenter(BLUE).x;
const homeX = Field.allianceLineX(BLUE) - .62;
const fieldX = hub + 1.30;
const bump = (HUB.size + BUMP.width) / 2;
const trench = HALF_W - TRENCH.clearWidth / 2;
const tower = towerRect(BLUE);
const stopped = { vx: 0, vz: 0, omega: 0, intake: false, shoot: false, pass: false, outtake: false };
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

/**
 * The decision weights of the seeing AI (`--brain-weights`): what this planner trades off when it chooses
 * where to collect, when to go home, when to shoot and when to pass. The defaults are the hand-set values it
 * has always used, and since 2026-12-10 the AUTO window, dry-zone and line-up rules (FRSIM-TRAINER.md);
 * frsim-learn.py tunes them from the best-scoring matches. [default, min, max] each.
 */
export const BRAIN_WEIGHTS = Object.freeze({
  shot_rate: [.76, .4, 1.0],          // share of the shooter's rate a volley is planned at
  take_share: [.87, .4, 1.0],         // share of a sweep's FUEL the intake is expected to take
  min_gain_field: [5, 0, 20],         // FUEL a neutral-zone sweep must add to be worth it
  min_gain_home: [.69, 0, 6],         // ... and a sweep in our zone
  travel_slack: [-.32, -2, 2],        // seconds a field sweep may overrun the window
  travel_cost_field: [2.05, 0, 6],    // FUEL a second of a field trip costs
  travel_cost_home: [1.25, 0, 6],     // ... and of a sweep in our zone
  score_delay: [.73, 0, 2.5],         // seconds from arriving home to the first FUEL scoring
  reserve_min_s: [4.10, 1, 10],       // dark shift: seconds before the light the robot always heads home
  reserve_light_s: [2.60, 0, 8],      // ... and margin over the trip home when nearly empty
  reserve_heavy_s: [.92, 0, 6],       // ... and when loaded
  return_margin_s: [1.42, 0, 5],      // lit: margin when coming home to shoot the load in time
  volley_start_fill: [.29, .05, .8],  // hopper reading that starts a volley at home
  volley_keep_fill: [.16, .02, .6],   // ... and keeps one going
  home_fuel_base: [12, 0, 40],        // FUEL in our zone that a trip out must beat
  home_fuel_weight: [.33, 0, 1.5],    // value of each FUEL in our zone above that
  leave_bias: [2.7, -5, 12],          // extra value a trip out must show over staying home
  local_fill_max: [.69, .2, 1],       // fullest hopper that still sweeps our zone
  leave_fill_max: [.29, .05, .9],     // fullest hopper that still leaves home
  leave_left_min: [3.4, 0, 10],       // fewest lit seconds left to leave home
  return_load: [14, 3, 80],           // lit, outside: FUEL aboard that sends the robot home
  return_left_s: [2.0, 0, 8],         // lit, outside: margin over the trip home at which it heads back
  feed_fill: [.68, .2, 1],            // dark shift: hopper reading that passes from where it is
  field_pace: [2.83, 1, 4.3],         // m/s sweeping the neutral zone
  home_pace: [2.26, 1, 4.3],          // m/s sweeping our zone
  align_pace: [3.12, 1.5, 4.3],       // m/s lining up a neutral-zone sweep
  hopper_spikes: [0, 0, 1],           // > 0.5: hold back one-frame false hopper readings (frsim-drive-planner)
  auto_window_s: [10, 0, 10],         // seconds of the lit transition counted in AUTO's scoring window
  home_dry_s: [3, 1, 30],             // lit, in our zone this long scoring slower than home_dry_rate: go out
  home_dry_rate: [1.5, 0, 6],         // ... FUEL a second (0: only when nothing scored at all)
  fire_sweeping: [0, 0, 1],           // > 0.5: at home, fire the load while sweeping instead of standing still
  align_extra_s: [1.5, 0, 4],         // extra seconds a sweep may take lining up before it counts as failed
  align_intake: [1, 0, 1],            // > 0.5: keep the intake down while lining up a sweep in our zone
  wall_pace: [1.7, .3, 2.5],          // m/s running the alliance wall (the wall_run option)
  load_count: [0, 0, 1],              // > 0.5: count the load down from the last real hopper reading at the shooter's
                                      // rate, and don't take a reading of 0 for empty while the count says otherwise
  steady_trench: [0, 0, 1],           // > 0.5: once the TRENCH is open (an empty robot fits under it), keep it open
                                      // until a trip's intake loads the robot or the hopper reads high for 0.45 s
});

/** The 2026-12-09 planner's values for the rules added since, for controllers that must play as before. */
export const LEGACY_BRAIN = Object.freeze({
  auto_window_s: 0, home_dry_s: 30, home_dry_rate: 0, fire_sweeping: 0, align_extra_s: 0, align_intake: 0,
});

export function brainWeights(overrides = {}) {
  const weights = {};
  for (const [name, [value, low, high]] of Object.entries(BRAIN_WEIGHTS)) {
    const given = overrides[name];
    if (given !== undefined && (!Number.isFinite(given) || given < low || given > high)) {
      throw new Error(`Expected brain weight ${name} in ${low}..${high}`);
    }
    weights[name] = given ?? value;
  }
  for (const name of Object.keys(overrides)) {
    if (!Object.hasOwn(BRAIN_WEIGHTS, name)) throw new Error(`Unknown brain weight ${name}`);
  }
  return weights;
}
const distance = (a, b) => Math.hypot(b.x - a.x, b.z - a.z);
const heading = (a, b) => Math.atan2(a.z - b.z, b.x - a.x);
const angle = (a, b) => Math.atan2(Math.sin(a - b), Math.cos(a - b));

function move(robot, input, nav, target, speed, face = null, tolerance = .23) {
  const { x, z } = robot.pos;
  const point = nav.los(x, z, target.x, target.z) ? target
    : nav.plan(x, z, target.x, target.z).find(p => distance(robot.pos, p) > tolerance) ?? target;
  const lead = clamp((input.frame_age_ms ?? 0) / 1000, 0, .17);
  const [vx, vz] = input.velocity_mps ?? [0, 0];
  const dx = point.x - x - lead * vx, dz = point.z - z - lead * vz;
  const d = Math.hypot(dx, dz);
  const pace = d > tolerance ? Math.min(speed, Math.max(.68, 3.55 * d)) / d : 0;
  const yaw = robot.yaw + lead * clamp(input.omega_rad_s ?? 0, -4.8, 4.8);
  const omega = face != null && Number.isFinite(input.yaw_rad) ? clamp(3.5 * angle(face, yaw), -3.35, 3.35) : 0;
  return { vx: pace * dx, vz: pace * dz, omega };
}

function exits(robot, open) {
  const nav = fieldNavigation(open);
  const { x, z } = robot.pos;
  const lanes = open ? [bump, -bump, trench, -trench] : [bump, -bump];
  return lanes.map(lane => ({ x: fieldX, z: lane, trench: Math.abs(lane) === trench,
    distance: nav.distance(x, z, fieldX, lane) + (Math.abs(lane) === trench ? 0 : .88) }));
}

function home(robot, canTrench, blockedLane = null) {
  const nav = fieldNavigation(canTrench);
  return returnLane({ ...robot, halfL: .40 }, nav, { x: homeX, z: robot.pos.z }, canTrench, [], blockedLane)
    ?? { x: homeX, z: Math.sign(robot.pos.z || 1) * bump, distance: 5.8, trench: false };
}

function freeSegments(nav, point, low, high) {
  const segments = [];
  let start = null, previous = null;
  const steps = Math.ceil((high - low) / .16);
  for (let i = 0; i <= steps; i++) {
    const along = low + (high - low) * i / steps;
    const { x, z } = point(along);
    if (nav.free(x, z)) {
      start ??= along;
      previous = along;
    } else if (start != null) {
      segments.push([start, previous]);
      start = null;
    }
  }
  if (start != null) segments.push([start, previous]);
  return segments;
}

/**
 * The route's way of clearing our zone (4-5 FUEL a second against the AI's 2): run the alliance wall's longest clear
 * stretch facing the wall, intake down, firing when lit. Passes and HUB outflow pile up there, often out of sight.
 */
function wallRun(robot, nav, fuel) {
  const path = -HALF_L + .52;
  const point = at => ({ x: path, z: at });
  const count = ([lo, hi]) => fuel.filter(([x, z]) => x < -HALF_L + 1.05 && z >= lo - .3 && z <= hi + .3).length;
  const [lo, hi] = freeSegments(nav, point, -3.43, 3.43).filter(([a, b]) => b - a >= 1.2)
    .sort((a, b) => count(b) - count(a))[0] ?? [];
  if (lo == null || count([lo, hi]) < 6) return null;
  const direction = Math.abs(robot.pos.z - lo) <= Math.abs(robot.pos.z - hi) ? 1 : -1;
  const entry = point(direction > 0 ? lo : hi);
  // Like the route: face along the wall, tilted toward it, with the side near it, so the intake sweeps the strip
  // (facing the wall only pushes the FUEL along it: 1.4 a second against 2.3-3.0).
  return { ...point(direction > 0 ? hi : lo), entry, face: Math.atan2(-direction, -.15), fuel: 0, rail: true, wall: true };
}

/** Samples of the expert's recorded match (frsim-4414-live-route.json) inside our zone: where its sweeps went. */
let expertHome = null;
function nearestExpertHome(robot) {
  const route = expertRoute();
  expertHome ??= route.pose_x_z_yaw.map((p, i) => [i, p]).filter(([, p]) => p[0] < -4.45);
  let best = null, bestDistance = Infinity;
  for (const [i, [x, z]] of expertHome) {
    const d = Math.hypot(x - robot.pos.x, z - robot.pos.z);
    if (d < bestDistance) { bestDistance = d; best = i; }
  }
  return best == null || bestDistance > 2.5 ? null : { tau: best / route.samples_per_second, distance: bestDistance };
}

function homeSweeps(robot, input, nav) {
  const candidates = sweepCandidates(robot, input, nav, true, -HALF_L + .55, homeX, true, { maxRun: 4.85 });
  const rail = railSweep(robot, input, nav);
  if (rail) candidates.push(rail);
  // A few nearby balls can still score in the final seconds. Stop at intake reach of a wall or tower.
  const chassis = { ...robot, halfL: .40, halfW: .48 };
  const local = input.fuel.filter(([x, z]) => x < homeX + .66 && distance(robot.pos, { x, z }) < 4.85);
  for (const { edge, path, alongZ, sign } of [
    { edge: -HALF_L, path: -HALF_L + .64, alongZ: true, sign: -1 },
    { edge: -HALF_W, path: -HALF_W + .60, alongZ: false, sign: -1 },
    { edge: HALF_W, path: HALF_W - .60, alongZ: false, sign: 1 },
  ]) {
    const [axis, cross] = alongZ ? [1, 0] : [0, 1];
    const railFuel = local.filter(p => Math.abs(p[cross] - edge) < .58);
    if (railFuel.length < 9) continue;
    const point = at => alongZ ? { x: path, z: at } : { x: at, z: path };
    const bounds = alongZ ? [-3.43, 3.43] : [-7.66, homeX];
    for (const [lo, hi] of freeSegments(nav, point, ...bounds)) {
      const positions = railFuel.map(p => p[axis]).filter(p => p >= lo - .30 && p <= hi + .30).sort((a, b) => a - b);
      if (positions.length < 9) continue;
      for (const direction of [-1, 1]) {
        const first = direction < 0 ? positions.at(-1) : positions[0];
        const last = direction < 0 ? positions[0] : positions.at(-1);
        const entry = point(clamp(first - .16 * direction, lo, hi));
        const end = point(clamp(last + .08 * direction, lo, hi));
        if (distance(entry, end) < .82 || !nav.los(entry.x, entry.z, end.x, end.z)) continue;
        const face = alongZ ? Math.atan2(-.28 * direction, sign) : Math.atan2(-sign, .28 * direction);
        candidates.push({ ...end, entry, face, fuel: positions.length, rail: true });
      }
    }
  }
  const cells = new Set();
  for (const [x, z] of local) {
    const ball = { x, z };
    const key = `${Math.floor(x * 2)},${Math.floor(z * 2)}`;
    if (cells.has(key)) continue;
    cells.add(key);
    const aim = heading(robot.pos, ball);
    const stand = (obstacleAt(x, z, .12) ? towerPickup(chassis, nav, tower, ball) : null)
      ?? wallPickup(chassis, nav, ball) ?? {
        x: Math.min(homeX + .07, x - .52 * Math.cos(aim)),
        z: clamp(z + .52 * Math.sin(aim), -3.46, 3.46),
        face: aim,
      };
    if (stand.x > homeX + .10 || !nav.los(robot.pos.x, robot.pos.z, stand.x, stand.z)) continue;
    const fuel = local.filter(([bx, bz]) => {
      const dx = bx - stand.x, dz = bz - stand.z;
      const along = dx * Math.cos(stand.face) - dz * Math.sin(stand.face);
      const across = dx * Math.sin(stand.face) + dz * Math.cos(stand.face);
      return along > .19 && along < .91 && Math.abs(across) < .48;
    }).length;
    if (fuel) candidates.push({ ...stand, fuel, pickup: ball, bite: true });
  }
  return candidates;
}

function midfieldStrips(origin, fuel, nav, maxX) {
  const result = [];
  const minX = hub + 1.13;
  const onCarpet = fuel.filter(([x, z]) => x >= minX && x <= maxX + .10 && Math.abs(z) < 3.94);
  for (const alongZ of [true, false]) {
    const [along, across] = alongZ ? [1, 0] : [0, 1];
    const [low, high] = alongZ ? [-3.46, 3.46] : [minX, maxX];
    const [from, to] = alongZ ? [minX, maxX] : [-3.36, 3.36];
    for (let strip = from + .16; strip <= to; strip += .46) {
      const line = onCarpet.filter(point => Math.abs(point[across] - strip) < .49);
      if (line.length < 11) continue;
      const ranks = line.map(point => point[along]).sort((a, b) => a - b);
      const point = at => alongZ ? { x: strip, z: at } : { x: at, z: strip };
      for (const sign of [-1, 1]) {
        const front = sign > 0 ? ranks[0] : ranks.at(-1);
        const back = sign > 0 ? ranks.at(-1) : ranks[0];
        const entry = point(clamp(front - .87 * sign, low, high));
        const end = point(clamp(back - .23 * sign, low, high));
        if (distance(entry, end) < 1.05 || !nav.los(entry.x, entry.z, end.x, end.z)
            || !nav.los(origin.x, origin.z, entry.x, entry.z)) continue;
        const start = alongZ ? entry.z : entry.x;
        const run = distance(entry, end);
        const fuel = line.filter(p => (p[along] - start) * sign >= .12 && (p[along] - start) * sign <= run + .69).length;
        result.push({ ...end, entry, face: heading(entry, end), fuel });
      }
    }
  }
  return result;
}

class FuelDecision extends SoloPlanner {
  constructor(motion, teacher, weights = brainWeights()) {
    super({ feed: true });
    this.motion = motion;
    this.teacher = teacher;
    this.w = weights;
    this.job = null;
    this.search = null;
    this.failed = [];
    this.offPhase = null;
    this.reserving = false;
    this.hopperLowAt = null;
    this.fullReads = 0;
    this.lastScore = null;
    this.lastGainAt = -Infinity;
    this.outsideAt = -Infinity;
    this.scoreLog = [];
    this.volleyAt = null;
    this.returnedAt = -Infinity;
    this.lastLook = -Infinity;
    this.lane = null;
    this.selector = null;
    this.nextDecision = -Infinity;
    this.option = null;
  }

  /** Every DECIDE_S, ask the learned policy (frsim-option-policy.mjs) which behaviour to run, then run it. */
  policyStep(robot, model, input, visible, s) {
    const { now, inside, off, active, left, load } = s;
    if (now >= this.nextDecision) {
      this.nextDecision = now + DECIDE_S;
      const local = inside && (active || this.reserving)
        ? this.bestSweep(robot, model, visible, left, load, { local: true }) : null;
      let field = null;
      if (inside) {
        for (const exit of exits(robot, input.trench_open)) {
          if (exit.distance / (.78 * robot.cfg.drive.maxSpeed) >= left - 1.1 && !off) continue;
          const choice = this.bestSweep(robot, model, visible, left, load, { local: false, feed: off, exit });
          if (choice && (!field || choice.value > field.value)) field = choice;
        }
      } else {
        field = this.bestSweep(robot, model, visible, left, load, { local: false, feed: off, reserve: this.reserving });
      }
      const fuel = visible.fuel;
      const recent = this.scoreLog.filter(([at]) => at <= now - 3).pop();
      const rate = recent && input.scores.blue != null ? (input.scores.blue - recent[1]) / 3 : 0;
      const obs = optionObservation({ ...s, phase: input.phase, reserving: this.reserving, clock: input.clock_s,
        x: robot.pos.x, z: robot.pos.z, yaw: input.yaw_rad, full: this.fullReads >= 2,
        homeFuel: fuel.filter(([x, z]) => x < homeX + .35 && Math.abs(z) < HALF_W).length,
        fieldFuel: fuel.filter(([x]) => x > fieldX).length, wallFuel: fuel.filter(([x]) => x < -HALF_L + .9).length,
        local, field, rate, sinceScore: now - this.lastGainAt,
        job: this.job ? (this.job.local ? 'local' : 'field') : null });
      const wall = inside && (active || this.reserving) ? wallRun(robot, fieldNavigation(false), fuel) : null;
      const valid = [true, inside && active && !s.empty, Boolean(local), Boolean(field), !inside, off && !this.reserving,
        Boolean(wall), inside && active && input.phase !== 'auto' && Boolean(nearestExpertHome(robot))];
      const { action, logp, value } = this.selector.choose(obs, valid);
      this.selector.steps.push({ t: +now.toFixed(3), obs: obs.map(v => +v.toFixed(4)), valid: valid.map(Number), action,
        logp: +logp.toFixed(5), value: +value.toFixed(4), score: input.scores.blue ?? null });
      this.option = { action, local, field, wall };
    }
    return this.runOption(robot, model, input, visible, s);
  }

  /** Follow the expert's recorded path through our zone from where it passes nearest, at its pace. */
  expertSweep(robot, input) {
    const route = expertRoute();
    const now = input.capture_s;
    const track = route.pose_x_z_yaw, rate = route.samples_per_second;
    let follow = this.expert;
    const off = i => Math.hypot(track[i][0] - robot.pos.x, track[i][1] - robot.pos.z);
    if (!follow || now - follow.at > 1.0 || off(Math.min(track.length - 1, Math.round(follow.tau * rate))) > 1.4) {
      const start = nearestExpertHome(robot);
      if (!start) return null;
      follow = this.expert = { tau: start.tau, at: now };
    }
    follow.tau += Math.min(.5, now - follow.at);
    follow.at = now;
    const i = Math.round(follow.tau * rate);
    if (i >= track.length - 1 || track[i][0] > -4.3) {
      this.expert = null;
      return null;
    }
    const target = expertPose(follow.tau + .6, route);
    const speed = clamp(Math.hypot(target.x - robot.pos.x, target.z - robot.pos.z) / .6, .4, 3.6);
    const travel = move(robot, input, fieldNavigation(false), target, speed, target.yaw);
    this.job = null;
    return this.plan('expert_sweep', robot, target, travel, { intake: true, shoot: input.hub_lights.blue === true });
  }

  runOption(robot, model, input, visible, { inside, off, left, load }) {
    const option = this.option;
    switch (OPTIONS[option?.action ?? 0]) {
      case 'fire':
        return inside ? this.score(robot, input) : null;
      case 'home_sweep':
        if (!inside) return null;
        if (!this.job?.local) {
          if (!option.local) return null;
          this.setJob(option.local, robot, input);
          option.local = null;
        }
        return this.pursue(robot, model, visible, left, load, off);
      case 'field_trip':
        if (!this.job || this.job.local) {
          if (!option.field) return null;
          this.setJob(option.field, robot, input);
          option.field = null;
        }
        return this.pursue(robot, model, visible, left, load, off);
      case 'go_home':
        return inside ? null : this.returnHome(robot, input);
      case 'expert_sweep':
        return inside ? this.expertSweep(robot, input) : null;
      case 'wall_run':
        if (!inside) return null;
        if (!this.job?.target?.wall) {
          if (!option.wall) return null;
          this.setJob({ target: option.wall, local: true, value: 0, shots: 0, travel: 0 }, robot, input);
          option.wall = null;
        }
        return this.pursue(robot, model, visible, left, load, off);
      case 'pass_home':
        if (!off) return null;
        if (inside) {
          const exit = exits(robot, input.trench_open).sort((a, b) => a.distance - b.distance)[0];
          const { point, travel } = this.crossing(robot, input, exit, false);
          return this.plan('depart_to_feed', robot, point, travel, {}, { drive_crossing: true });
        }
        return feedLane(robot.pos.x, robot.pos.z) ? this.plan('feed_stockpile', robot, null, {}, { pass: true }) : null;
      default:
        return null;
    }
  }

  plan(kind, robot, target, travel = {}, mechanisms = {}, details = {}) {
    return { kind, target: target ?? robot.pos, ...details, command: { ...stopped, ...travel, ...mechanisms } };
  }

  bestSweep(robot, model, input, left, load, { local, feed = false, reserve = false, exit = null }) {
    const nav = fieldNavigation(false);
    const origin = exit ?? robot.pos;
    const start = { ...robot, pos: origin };
    const speed = robot.cfg.drive.maxSpeed;
    const w = this.w;
    const rate = w.shot_rate * robot.cfg.shooter.bps;
    const capacity = robot.cfg.storage.capacity;
    const transition = this.teacher && !local && !feed && input.phase === 'auto' && left <= 8.9
      && this.returnedAt > -Infinity;
    const directReturn = local || exit || feed ? 0 : home(robot, false).distance / (.81 * speed);
    const teacherSpeed = Math.hypot(model.vx, model.vz);
    const teacherHeading = Math.atan2(-model.vz, model.vx);
    const maxX = input.phase === 'auto' ? -.12 : feed ? 2.65 : 3.17;
    const candidates = local ? homeSweeps(robot, input, nav) : [
      ...sweepCandidates(start, input, nav, false, hub + 1.0, maxX, true, { maxRun: 6.35 }),
      ...midfieldStrips(origin, input.fuel, nav, maxX),
    ];
    let best = null;
    for (const target of candidates) {
      if (this.failed.some(f => distance(f, target) < .66)) continue;
      const staging = target.entry ? nav.distance(origin.x, origin.z, target.entry.x, target.entry.z) : 0;
      const sweep = distance(target.entry ?? origin, target);
      const departure = (exit?.distance ?? 0) / (.83 * speed);
      const pickupTime = departure + staging / (.81 * speed) + sweep / ((local ? .56 : .72) * speed);
      const returnTime = local || (feed && !reserve) ? 0
        : home({ ...robot, pos: target }, false).distance / (.81 * speed);
      const aimTime = Number.isFinite(input.yaw_rad) ? .16 + .25 * Math.abs(angle(target.face, robot.yaw)) : .36;
      const travel = pickupTime + returnTime + aimTime;
      // Firing on the way to a home sweep makes room in the hopper before the first pickup.
      const room = capacity - load + (local && w.fire_sweeping > .5 ? Math.min(load, rate * pickupTime) : 0);
      const visibleFuel = Math.min(room, w.take_share * target.fuel);
      const carried = local ? 0 : load;
      const firstScore = local ? .38 + staging / (.81 * speed) + .46 * sweep / (.56 * speed) + aimTime : travel + w.score_delay;
      const withinWindow = Math.min(carried + visibleFuel, Math.max(0, left - firstScore) * rate);
      // A second AUTO pickup can finish shooting in Transition. Discount that credit
      // so an equally valuable sweep that scores sooner wins.
      const afterAuto = transition ? .77 * Math.min(carried + visibleFuel - withinWindow,
        Math.max(0, 9.4 - Math.max(0, firstScore - left)) * rate) : 0;
      const shots = feed ? visibleFuel : withinWindow + afterAuto;
      const baselineShots = feed || local ? 0 : Math.min(load, Math.max(0, left - directReturn - .75) * rate);
      const gain = shots - baselineShots;
      if (gain < (local ? w.min_gain_home : w.min_gain_field)
          || travel > left + (local ? .18 : transition ? 1.25 : w.travel_slack)) continue;
      const relative = angle(heading(this.teacher ? robot.pos : origin, this.teacher ? exit ?? target.entry ?? target : target),
        teacherHeading);
      const preference = teacherSpeed > .65 ? Math.cos(relative)
        * (this.teacher ? 2.2 * clamp((teacherSpeed - .65) / 2.1, 0, 1) : .24) : 0;
      const value = gain - (local ? w.travel_cost_home : w.travel_cost_field) * travel + preference;
      const option = { target, travel, shots, gain, value, exit, local, firstScore };
      if (best == null || option.value > best.value) best = option;
    }
    return best;
  }

  sweepMotion(robot, model, input, target, pace, aim) {
    const nav = fieldNavigation(false);
    const motion = move(robot, input, nav, target, pace, aim);
    if (!this.teacher || input.inside_blue_zone || target.bite || target.rail
        || !nav.los(robot.pos.x, robot.pos.z, target.x, target.z)) return motion;
    const speed = Math.hypot(motion.vx, motion.vz);
    const proposed = Math.hypot(model.vx, model.vz);
    const alignment = motion.vx * model.vx + motion.vz * model.vz;
    if (speed < 1 || proposed < 1 || alignment < .76 * speed * proposed) return motion;
    const vx = .84 * motion.vx + .16 * speed * model.vx / proposed;
    const vz = .84 * motion.vz + .16 * speed * model.vz / proposed;
    const { x, z } = robot.pos;
    return nav.los(x, z, x + .48 * vx, z + .48 * vz) ? { ...motion, vx, vz } : motion;
  }

  setJob(choice, robot, input) {
    const staging = choice.target.entry ? distance(robot.pos, choice.target.entry) : 0;
    const sweep = distance(choice.target.entry ?? robot.pos, choice.target);
    this.job = { ...choice, stage: choice.exit ? 'depart' : choice.target.entry ? 'align' : 'sweep',
      until: input.capture_s + (choice.exit ? choice.exit.distance / 2.5 + 1.65
        : Math.max(1.12, staging / 2.35 + sweep / 1.85 + .85) + (choice.target.entry ? this.w.align_extra_s : 0)),
      anchor: robot.pos, advanced: input.capture_s, review: input.capture_s + .67 };
    this.search = null;
    this.volleyAt = null;
  }

  score(robot, input) {
    this.volleyAt ??= input.capture_s;
    return this.plan('score_load', robot, null, {}, { shoot: true });
  }

  crossing(robot, input, target, returning) {
    const arm = target.trench;
    const nav = fieldNavigation(arm && input.trench_open);
    const speed = robot.cfg.drive.maxSpeed;
    const { x, z } = robot.pos;
    const direction = returning ? -1 : 1;
    const now = input.capture_s;
    const entry = { x: hub - direction * 1.52, z: target.z };
    if (!this.lane || this.lane.z !== target.z || this.lane.direction !== direction || now - this.lane.seen > .70) {
      this.lane = { z: target.z, direction, crossed: false, x, progress: now };
    }
    const lane = this.lane;
    lane.seen = now;
    const error = lane.z - z;
    const approaching = (x - hub) * direction < -.77;
    if (approaching && Math.abs(error) > (arm ? .27 : .43)) lane.crossed = false;
    if (!lane.crossed && Math.abs(error) < (arm ? .18 : .21) && (x - entry.x) * direction >= -.38) {
      lane.crossed = true;
      lane.progress = now;
      lane.x = x;
    }
    if (!lane.crossed && approaching) {
      const travel = move(robot, input, nav, entry, speed * .94, arm ? null : returning ? Math.PI : 0, .13);
      return { point: entry, travel };
    }
    const advance = (x - lane.x) * direction;
    if (advance > .19 || (input.velocity_mps?.[0] ?? 0) * direction > .48) {
      lane.progress = now;
      lane.x = x;
    }
    if (approaching && now - lane.progress >= 1.25 && !arm && lane.crossed) lane.blocked = true;
    const toGoal = (target.x - x) * direction;
    const forward = clamp(4.3 * toGoal, .72, speed);
    return { point: target, travel: { vx: direction * forward, vz: clamp(4.0 * error, -.67, .67), omega: 0 } };
  }

  returnHome(robot, input) {
    const low = this.hopperLowAt !== null && input.capture_s - this.hopperLowAt > .4;
    const target = home(robot, input.trench_open && low);
    this.job = { stage: 'return', target, started: input.capture_s };
    const { point, travel } = this.crossing(robot, input, target, true);
    return this.plan('return_with_load', robot, point, travel, {}, { home: target, drive_crossing: true });
  }

  pursue(robot, model, input, left, load, off) {
    const job = this.job;
    if (!job) return null;
    const now = input.capture_s;
    const inside = input.inside_blue_zone === true;
    if (job.stage === 'return') {
      if (inside && robot.pos.x <= homeX + .16) {
        this.job = null;
        this.volleyAt = null;
        this.returnedAt = now;
        return null;
      }
      if (this.lane?.blocked && this.lane.z === job.target.z && now - job.started > 1.25 && robot.pos.x > hub + .86) {
        job.target = home(robot, false, job.target.z);
        job.started = now;
        this.lane = null;
      } else if (job.target.trench && !input.trench_open && !underTrench(robot.pos.x, robot.pos.z, .18)) {
        job.target = home(robot, false);
      }
      const { point, travel } = this.crossing(robot, input, job.target, true);
      const shoot = inside && input.hub_lights.blue === true;
      return this.plan('return_with_load', robot, point, travel, { shoot }, { home: job.target, drive_crossing: true });
    }
    if (job.stage === 'depart') {
      if (robot.pos.x >= fieldX - .22) {
        const fresh = this.bestSweep(robot, model, input, left, load, { local: false, feed: off, reserve: this.reserving });
        this.job = null;
        if (!fresh) return null;
        this.setJob(fresh, robot, input);
        return this.pursue(robot, model, input, left, load, off);
      }
      if (now > job.until || (job.exit.trench && !input.trench_open && !underTrench(robot.pos.x, robot.pos.z, .18))) {
        this.job = null;
        this.failed.push({ ...job.target, until: now + 2.8 });
        return null;
      }
      const { point, travel } = this.crossing(robot, input, job.exit, false);
      return this.plan(off ? 'depart_to_feed' : 'depart_for_midfield_refill', robot, point,
        travel, {}, {
          exit: job.exit, drive_crossing: true, pickup: job.target, expected_fuel: job.target.fuel, predicted_fuel_scored: job.shots,
          predicted_travel_s: job.travel, alternate_fuel: job.alternate,
        });
    }
    if (job.local !== inside) {
      this.job = null;
      return null;
    }
    if (job.stage === 'align') {
      if (distance(robot.pos, job.target.entry) < .40) {
        job.stage = 'sweep';
        job.advanced = now;
      } else if (now > job.until) {
        this.job = null;
        this.failed.push({ ...job.target, until: now + 2.8 });
        return null;
      } else {
        if (this.teacher && now >= job.review && distance(robot.pos, job.target.entry) > 1.05) {
          job.review = now + .67;
          const visible = this.bestSweep(robot, model, input, left, load,
            { local: job.local, feed: off, reserve: this.reserving });
          if (visible && visible.target.fuel >= Math.max(job.target.fuel + 14, job.target.fuel * 1.35)
              && visible.value > job.value + 6) {
            this.setJob(visible, robot, input);
            return this.pursue(robot, model, input, left, load, off);
          }
        }
        const pass = off && !this.reserving && feedLane(robot.pos.x, robot.pos.z);
        const travel = this.sweepMotion(robot, model, input, job.target.entry, job.local ? 2.53 : this.w.align_pace,
          job.target.face);
        const collect = this.teacher && load < .68 * robot.cfg.storage.capacity && Number.isFinite(input.yaw_rad)
          && Math.abs(travel.omega) < 1.35 && this.fuelInReach(robot, input.fuel, travel);
        return this.plan(pass ? 'feed_stockpile' : job.local ? 'line_up_home_sweep' : 'line_up_midfield_sweep',
          robot, job.target.entry, travel, {
            intake: pass || collect || (job.local && this.w.align_intake > .5 && load < .9 * robot.cfg.storage.capacity),
            pass, shoot: job.local && !off },
          { pickup: job.target, expected_fuel: job.target.fuel, predicted_fuel_scored: job.shots });
      }
    }
    if (distance(robot.pos, job.anchor) >= .29) {
      job.anchor = robot.pos;
      job.advanced = now;
    }
    const arrived = distance(robot.pos, job.target) < (job.target.bite ? .29 : .35);
    const faceError = Number.isFinite(input.yaw_rad) ? Math.abs(angle(job.target.face, robot.yaw)) : .0;
    if (job.target.bite && arrived && faceError < .5) job.atIntake ??= now;
    const scanned = job.atIntake != null && now - job.atIntake >= .44;
    const overshoot = arrived && !job.target.bite;
    const deadline = now >= job.until || now - job.advanced > 1.25;
    if (scanned || overshoot || deadline || (!job.local && !off && this.fullReads >= 2)) {
      this.job = null;
      this.failed.push({ ...job.target, until: now + (deadline ? 3.1 : 1.35) });
      return null;
    }
    const near = job.target.pickup && distance(robot.pos, job.target.pickup) < 1.30;
    const aim = job.target.bite || near || !job.target.pickup ? job.target.face : heading(robot.pos, job.target.pickup);
    const error = Number.isFinite(input.yaw_rad) ? Math.abs(angle(aim, robot.yaw)) : 0;
    const pace = (near || job.target.entry) && error > .95 ? .82 : job.target.wall ? this.w.wall_pace : job.target.rail ? 1.71
      : job.local ? this.w.home_pace : this.w.field_pace;
    const travel = this.sweepMotion(robot, model, input, job.target, pace, aim);
    const pass = off && !this.reserving && !inside && feedLane(robot.pos.x, robot.pos.z);
    return this.plan(pass ? 'feed_stockpile' : job.local ? 'sweep_home_fuel' : 'sweep_midfield_fuel',
      robot, job.target, travel, { intake: true, shoot: job.local && !off, pass },
      { expected_fuel: job.target.fuel, predicted_fuel_scored: job.shots, alternate_fuel: job.alternate });
  }

  fuelInReach(robot, fuel, motion) {
    const c = Math.cos(robot.yaw), s = Math.sin(robot.yaw);
    const x = robot.pos.x + .22 * motion.vx, z = robot.pos.z + .22 * motion.vz;
    let reachable = 0;
    for (const [bx, bz] of fuel) {
      const dx = bx - x, dz = bz - z;
      const forward = c * dx - s * dz;
      const lateral = s * dx + c * dz;
      if (forward > .26 && forward < 1.0 && Math.abs(lateral) < .48) reachable++;
      if (reachable >= 3) return true;
    }
    return false;
  }

  look(robot, input, left, outside, off) {
    const x = robot.pos.x, z = robot.pos.z;
    const now = input.capture_s;
    const nav = fieldNavigation(false);
    if (left > 5.4 && !outside && input.camera?.basis?.[2]?.[0] < -.52 && now - this.lastLook > 3.8) {
      this.lastLook = now;
      return this.plan('look_at_midfield', robot, null, {}, { shoot: !off }, { flip_camera: true });
    }
    if (!this.search || this.search.outside !== outside || distance(robot.pos, this.search) < .46 || now > this.search.until) {
      this.search = outside ? {
        x: input.phase === 'auto' ? -.63 : clamp(x + (x < -.8 ? 1.75 : -.87), -1.85, 2.35),
        z: Math.abs(z) > 2.40 ? Math.sign(z) * 1.40 : -Math.sign(z || 1) * 2.16,
      } : { x: clamp(x, -7.10, -5.34), z: z > .25 ? -2.14 : 2.24 };
      Object.assign(this.search, { until: now + 2.4, outside });
    }
    const pass = outside && off && !this.reserving && feedLane(x, z);
    return this.plan(pass ? 'feed_stockpile' : outside ? 'search_midfield' : 'search_home_fuel', robot, this.search,
      move(robot, input, nav, this.search, 2.63, heading(robot.pos, this.search)),
      { intake: true, shoot: !outside && !off, pass });
  }

  choose(robot, model, input) {
    const { phase, capture_s: now } = input;
    const w = this.w;
    if (input.starting_exit) {
      const target = input.starting_exit;
      return this.plan('clear_starting_trench', robot, target,
        { vx: 3.72, vz: clamp(3.6 * (target.z - robot.pos.z), -.68, .68) }, {}, { drive_crossing: true });
    }
    const lit = scoringWindow(input);
    // A solo robot wins AUTO, so the transition after it is lit too: a load collected late in AUTO still scores.
    const window = lit && phase === 'auto' && w.auto_window_s > 0 ? { ...lit, close: lit.close + w.auto_window_s } : lit;
    if (!window) {
      if (phase === 'auto' && input.inside_blue_zone === true) {
        const search = this.look(robot, input, 0, false, false);
        return this.plan('find_fuel_while_reading_auto', robot, search.target,
          { vx: search.command.vx, vz: search.command.vz });
      }
      return this.plan('read_hub', robot);
    }
    const active = input.hub_lights.blue === true;
    const off = !active && /^shift[1-4]$/.test(phase);
    const inside = input.inside_blue_zone === true;
    const { x, z } = robot.pos;
    const left = Math.max(0, (active ? window.close : window.open) - (input.clock_age_s ?? 0));
    const stalled = input.stalled_volley;
    if (stalled && inside && left > 1.15 && distance(robot.pos, stalled.target) > .35
        && now - stalled.at < 2.05) {
      this.job = this.search = this.volleyAt = null;
      return this.plan('recover_stalled_volley', robot, stalled.target,
        move(robot, input, fieldNavigation(false), stalled.target, 2.45));
    }
    if ((off ? phase : null) !== this.offPhase) {
      this.offPhase = off ? phase : null;
      this.reserving = false;
      if (this.job?.stage !== 'return') this.job = null;
      this.search = null;
      this.volleyAt = null;
    }
    this.failed = this.failed.filter(f => f.until >= now);
    if (input.scores.blue != null && this.lastScore !== input.scores.blue) {
      this.lastScore = input.scores.blue;
      this.lastGainAt = now;
    }
    if (input.scores.blue != null) {
      this.scoreLog.push([now, input.scores.blue]);
      while (this.scoreLog.length > 2 && this.scoreLog[1][0] <= now - 31) this.scoreLog.shift();
    }
    const raw = input.observed_hopper_fill;
    this.hopperLowAt = raw != null && raw < .15 && !input.high_hopper_fuel ? this.hopperLowAt ?? now : null;
    const packed = raw >= .77 || (input.high_hopper_fuel && raw >= .45);
    this.fullReads = packed ? this.fullReads + 1 : 0;
    let fill = Math.max(input.hopper_fill ?? 0, input.remembered_fill ?? 0);
    const capacity = robot.cfg.storage.capacity;
    let counted = false;
    if (w.load_count > .5) {
      // A loaded hopper often reads 0 for seconds (the camera can't see into it), so trust two real readings in a
      // row and otherwise take off what the shooter can have fired since.
      const dt = this.countAt == null ? 0 : clamp(now - this.countAt, 0, .5);
      this.countAt = now;
      const real = raw != null && raw >= .15;
      if (real && this.lastRealRead) this.loadCount = raw * capacity;
      else if (input.previous_shoot) this.loadCount = Math.max(0, (this.loadCount ?? 0) - robot.cfg.shooter.bps * dt);
      this.lastRealRead = real;
      counted = (this.loadCount ?? 0) >= 12;
      if (counted) fill = Math.max(fill, this.loadCount / capacity);
    }
    const empty = this.hopperLowAt != null && now - this.hopperLowAt > .44 && !counted;
    if (empty && inside && now - this.lastGainAt > 1.30) fill = Math.min(fill, .11);
    const load = fill * capacity;
    const visible = { ...input, fuel: this.motion.fuel.points };
    const nav = fieldNavigation(input.trench_open);
    const eta = home(robot, false).distance / (.81 * robot.cfg.drive.maxSpeed);
    if (!inside) this.outsideAt = now;
    // Our zone is dry when a lit HUB hasn't scored for a while with the robot home: what it can see there
    // (FUEL pressed against the walls, mostly) isn't reaching the HUB, so the neutral zone is worth the trip.
    const before = this.scoreLog.filter(([at]) => at <= now - w.home_dry_s).pop();
    const gained = before && input.scores.blue != null ? input.scores.blue - before[1] : Infinity;
    const dry = active && inside && phase !== 'auto' && now - this.outsideAt > w.home_dry_s
      && gained <= w.home_dry_s * w.home_dry_rate;
    if (dry && this.job?.local) this.job = null;

    const midfieldSight = input.opening_side && phase === 'auto' && active && visible.fuel.filter(([bx, bz]) =>
      bx > fieldX + .15 && bx <= .21 && bz * input.opening_side <= 3.05).length;
    if (input.opening_side && phase === 'auto' && active && (this.motion.opening || midfieldSight < 14)) {
      // The trench exit establishes where to approach the first pile. The current FUEL map
      // chooses the sweep column, and corroborated load or time determines when to return.
      const returning = this.motion.opening?.mode === 'return';
      const opening = this.motion.openingTrip(robot, input, input.opening_side, this.fullReads >= 2 ? .84 : 0,
        left, { observedExit: true });
      if (opening) {
        const shoot = opening.kind === 'auto_return_over_bump' && inside;
        return { ...opening, drive_crossing: true, command: { ...opening.command, shoot } };
      }
      if (returning && inside) this.returnedAt = now;
    }

    if (off) {
      const teacherHolding = this.teacher && !model.pass && fill >= .72 && left <= 5.2;
      if (!this.reserving && (teacherHolding
          || left <= Math.max(w.reserve_min_s, eta + (fill < .47 ? w.reserve_light_s : w.reserve_heavy_s)))) {
        this.reserving = true;
        if (this.job?.stage !== 'return') this.job = null;
      }
      if (!this.reserving) {
        if (input.score_timing === 'grace' && inside && load >= 7) return this.score(robot, input);
        if (this.motion.push || (!inside && fill < .31)) {
          const push = this.motion.pushHome(robot, input, left);
          if (push) return push;
        }
      }
      if (this.reserving && !inside && this.job?.stage !== 'return'
          && (this.fullReads >= 2 || left <= eta + .72)) return this.returnHome(robot, input);
    }

    if (active && !inside && x > fieldX - .45 && (this.fullReads >= 2
        || (load >= 7 && left <= eta + w.return_margin_s + load / (.71 * robot.cfg.shooter.bps)))) {
      if (this.job?.stage !== 'return') return this.returnHome(robot, input);
    }
    if (this.selector) {
      const chosen = this.policyStep(robot, model, input, visible,
        { now, inside, off, active, left, fill, load, empty, dry, eta });
      if (chosen) return chosen;
    }
    const unloading = now - this.returnedAt < 1.5;
    const volleyReady = this.volleyAt == null || now - this.volleyAt < 2.15 || now - this.lastGainAt < 1.55;
    if (this.teacher && inside && active && left > 2.1 && !unloading && fill >= .29 && fill < .54
        && model.shoot && model.intake && Number.isFinite(input.yaw_rad) && this.job?.stage !== 'return') {
      // Let a depleted volley pick up a substantial pile already aligned with the intake.
      const choice = this.job?.local ? this.job : this.bestSweep(robot, model, visible, left, load, { local: true });
      if (choice?.target.fuel >= 16 && Math.abs(angle(choice.target.face, robot.yaw)) < .57
          && distance(robot.pos, choice.target.entry ?? choice.target) < 2.4) {
        if (!this.job?.local) this.setJob(choice, robot, input);
        const sweep = this.pursue(robot, model, visible, left, load, off);
        if (sweep) return sweep;
      }
    }
    if (inside && active && this.job?.stage !== 'return' && (unloading
        || (volleyReady && (fill >= w.volley_start_fill || (this.volleyAt != null && !empty && fill >= w.volley_keep_fill))))) {
      if (w.fire_sweeping > .5 && !unloading && !dry && fill < w.local_fill_max && this.job?.stage !== 'depart') {
        const sweep = this.job?.local ? this.job : this.bestSweep(robot, model, visible, left, load, { local: true });
        if (sweep && sweep.value >= -.7) {
          if (this.job !== sweep) this.setJob(sweep, robot, input);
          const plan = this.pursue(robot, model, visible, left, load, off);
          if (plan) return plan;
        }
      }
      if (this.job?.stage !== 'depart') this.job = null;
      return this.score(robot, input);
    }
    const underway = this.pursue(robot, model, visible, left, load, off);
    if (underway) return underway;
    if (inside && active && now - this.returnedAt < 1.5) return this.score(robot, input);
    const local = inside && (active || this.reserving) && fill < w.local_fill_max && !dry
      ? this.bestSweep(robot, model, visible, left, load, { local: true }) : null;
    let best = local;
    if (inside && !this.reserving && (off || dry || (fill < w.leave_fill_max && left > w.leave_left_min))) {
      const homeFuel = visible.fuel.filter(([x, z]) => x < homeX + .35 && Math.abs(z) < HALF_W).length;
      const homeValue = off || dry ? 0 : Math.max(local?.value ?? 0, (homeFuel - w.home_fuel_base) * w.home_fuel_weight);
      for (const exit of exits(robot, input.trench_open)) {
        if (exit.distance / (.78 * robot.cfg.drive.maxSpeed) >= left - 1.1) continue;
        const choice = this.bestSweep(robot, model, visible, left, load, { local: false, feed: off, exit });
        if (choice && choice.value > Math.max(homeValue + (off || dry ? 0 : w.leave_bias), best?.value ?? 0)) {
          best = { ...choice, alternate: local?.shots ?? 0 };
        }
      }
    } else if (!inside && x > fieldX - .45) {
      best = this.bestSweep(robot, model, visible, left, load, { local: false, feed: off, reserve: this.reserving });
    }
    if (best && best.value >= (best.local ? -.7 : 0)) {
      this.setJob(best, robot, input);
      const plan = this.pursue(robot, model, visible, left, load, off);
      if (plan) return plan;
    }

    if (inside && off && !this.reserving) {
      const exit = exits(robot, input.trench_open).sort((a, b) => a.distance - b.distance)[0];
      const { point, travel } = this.crossing(robot, input, exit, false);
      return this.plan('depart_to_feed', robot, point, travel, {}, { drive_crossing: true });
    }
    if (inside && off) return this.plan('hold_next_shift_load', robot);
    if (!inside && x < fieldX - .45 && load < 10 && left > 4.3) {
      const exit = exits(robot, input.trench_open).sort((a, b) => a.distance - b.distance)[0];
      const { point, travel } = this.crossing(robot, input, exit, false);
      return this.plan('clear_midfield_crossing', robot, point, travel, {}, { drive_crossing: true });
    }
    if (!inside && (this.reserving || (active && (load >= w.return_load || left <= eta + w.return_left_s)))) {
      return this.returnHome(robot, input);
    }
    if (inside && active && (left <= 1.03 || (!empty && (fill >= .17 && (this.volleyAt == null || now - this.volleyAt < 1.35
        || now - this.lastGainAt < 2.25))))) return this.score(robot, input);
    if (!inside && off && !this.reserving && fill >= w.feed_fill && feedLane(x, z)) {
      return this.plan('feed_stockpile', robot, null, {}, { pass: true });
    }
    this.volleyAt = null;
    return this.look(robot, input, left, !inside, off);
  }
}

export class AdaptiveCycles extends DrivePlanner {
  constructor(speed, { teacher = false, weights = {}, policy = null } = {}) {
    const motion = new LiveCycles(speed);
    const w = brainWeights(weights);
    super({ analog: true, soloPlanner: new FuelDecision(motion, teacher, w), hopperSpikes: w.hopper_spikes > .5,
      headingTurnRate: GAMEPAD_TURN_RATE, analogTurnRate: GAMEPAD_TURN_RATE });
    this.weights = w;
    this.solo.selector = policy;
    this.motion = motion;
    this.visiblyLightAt = null;
    this.openingChecked = false;
    this.openingExit = null;
    this.openingSide = null;
    this.scoringAttempt = null;
    this.stalledVolley = null;
  }

  watchVolley(input) {
    const { capture_s: now, position_x_m: x, position_z_m: z, scores, velocity_mps: velocity } = input;
    const pos = { x, z };
    const stalled = this.stalledVolley;
    if (stalled && distance(pos, stalled.origin) > .70) {
      const evidence = input.chassis_visible && input.observed_hopper_fill >= .24;
      const gathered = this.previous?.intake && Math.hypot(...(velocity ?? [0, 0])) > .55
        && input.fuel.some(([bx, bz]) => Math.hypot(x - bx, z - bz) < 1.15);
      if (evidence || gathered) this.stalledVolley = null;
    }
    const shooting = this.previous?.shoot && input.score_held !== false && input.inside_blue_zone === true
      && input.hub_lights.blue === true && Number.isFinite(x) && Number.isFinite(z);
    const prior = this.scoringAttempt;
    if (!shooting || this.stalledVolley) this.scoringAttempt = null;
    else if (!prior || now - prior.seen > .65 || distance(pos, prior.origin) > .48
        || (scores.blue != null && scores.blue > (prior.score ?? -1))) {
      this.scoringAttempt = { at: now, seen: now, origin: pos, score: scores.blue };
    } else {
      prior.seen = now;
      const readable = (input.score_age_s ?? Infinity) < 1.9 && scores.blue != null;
      if (now - prior.at >= (readable ? 3.15 : 4.8)) {
        // A ball-colored backdrop or jam can keep the visual hopper reading high indefinitely.
        // Leave the spot and suppress that reading for scoring until we have fresh cargo evidence.
        const target = { x: clamp(x < -6.3 ? x + 1.25 : x - .82, -6.8, -5.32), z: clamp(z, -2.38, 2.38) };
        this.stalledVolley = { at: now, origin: pos, target };
        this.scoringAttempt = null;
      }
    }
    return this.stalledVolley;
  }

  observe(input) {
    const observed = super.observe(input);
    const light = observed.observed_hopper_fill != null && observed.observed_hopper_fill < .18 && !input.high_hopper_fuel;
    this.visiblyLightAt = light ? this.visiblyLightAt ?? observed.capture_s : null;
    const cleared = light && observed.capture_s - this.visiblyLightAt >= .50
      && (this.previous?.shoot || this.previous?.pass || (observed.remembered_fill ?? 0) < .23);
    const heading = observed.pickup_heading;
    const { position_x_m: x, position_z_m: z, capture_s: now, phase, clock_s: clock } = observed;
    const inOpening = x >= hub - 1.10 && x < fieldX - .10 && Math.abs(Math.abs(z) - trench) < .32;
    if (!this.openingChecked && Number.isFinite(x) && Number.isFinite(z)) {
      this.openingChecked = true;
      if (phase === 'auto' && inOpening && (clock == null || clock >= 17) && (input.scores.blue ?? 0) <= 8) {
        this.openingExit = { x: fieldX, z: Math.sign(z) * trench, until: now + 3.8 };
        this.openingSide = Math.sign(z);
      }
    }
    if (this.openingExit && (!inOpening || phase !== 'auto' || now > this.openingExit.until
        || observed.carrying_fuel || observed.observed_hopper_fill > .27)) this.openingExit = null;
    const opening = this.openingExit;
    const stalled = this.watchVolley(observed);
    let trenchOpen = observed.trench_open || cleared || !!opening;
    if (this.weights.steady_trench > .5) {
      // As the route's steady_trench: a nearly empty hopper reads 0 and 0.28-0.34 on alternate frames, so one high
      // frame shut the TRENCH, dropped a departure under it and sent the robot to a BUMP lane instead, back and
      // forth for up to 7 s at the start of a dark shift.
      const fill = observed.observed_hopper_fill;
      const high = input.high_hopper_fuel === true || (Number.isFinite(fill) && fill >= .26);
      this.highSince = high ? this.highSince ?? now : null;
      const loaded = observed.trip_loaded || (this.highSince != null && now - this.highSince >= .45);
      this.steadyOpen = !loaded && (trenchOpen || this.steadyOpen);
      trenchOpen = this.steadyOpen;
    }
    const state = { ...observed, starting_exit: opening, opening_side: this.openingSide,
      trench_open: trenchOpen,
      ...(stalled ? { stalled_volley: stalled, high_hopper_fuel: false, observed_hopper_fill: 0,
        hopper_fill: 0, remembered_fill: 0 } : {}),
      previous_shoot: this.previous?.shoot === true,
      yaw_rad: observed.yaw_rad ?? heading?.yaw_rad ?? null,
      yaw_source: observed.yaw_source === 'unknown' && heading ? heading.source : observed.yaw_source };
    this.motion.fuel.observe(state, this.previous);
    return state;
  }

  command(robot, model, input) {
    const control = this.motion.shape(robot, input, super.command(robot, model, input));
    this.previous = control.executed;
    const keyboard = keyboardCommand(robot, control.executed, input, {
      escape: this.escape?.side || (input.starting_exit ? 1 : 0),
      feed: control.solo_plan?.kind === 'feed_stockpile', scoreTiming: control.score_timing,
      keepHome: control.executed.shoot && input.inside_blue_zone === true, keyboardTurnRate: 4.8,
    });
    return gamepadControl({ ...control, keyboard: { keys: keyboard.keys, turn: keyboard.turn } },
      input, robot, robot.cfg.drive.maxSpeed);
  }
}

import { BLUE, BUMP, HALF_L, HALF_W, HUB, TRENCH } from '../../js/constants.js';
import { Field } from '../../js/field.js';
import { obstacleAt, towerRect, underTrench } from '../../js/nav.js';
import { returnLane, towerPickup, wallPickup } from '../../js/tactical4414.js';
import { feedLane, fieldNavigation, gamepadControl, GAMEPAD_TURN_RATE, keyboardCommand } from './frsim-controls.mjs';
import { DrivePlanner } from './frsim-drive-planner.mjs';
import { LiveCycles } from './frsim-live-cycles.mjs';
import { railSweep, scoringWindow, SoloPlanner, sweepCandidates } from './frsim-solo-planner.mjs';

const hub = Field.hubCenter(BLUE).x;
const homeX = Field.allianceLineX(BLUE) - .62;
const fieldX = hub + 1.30;
const bump = (HUB.size + BUMP.width) / 2;
const trench = HALF_W - TRENCH.clearWidth / 2;
const tower = towerRect(BLUE);
const stopped = { vx: 0, vz: 0, omega: 0, intake: false, shoot: false, pass: false, outtake: false };
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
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
  constructor(motion, teacher) {
    super({ feed: true });
    this.motion = motion;
    this.teacher = teacher;
    this.job = null;
    this.search = null;
    this.failed = [];
    this.offPhase = null;
    this.reserving = false;
    this.hopperLowAt = null;
    this.fullReads = 0;
    this.lastScore = null;
    this.lastGainAt = -Infinity;
    this.volleyAt = null;
    this.returnedAt = -Infinity;
    this.lastLook = -Infinity;
    this.lane = null;
  }

  plan(kind, robot, target, travel = {}, mechanisms = {}, details = {}) {
    return { kind, target: target ?? robot.pos, ...details, command: { ...stopped, ...travel, ...mechanisms } };
  }

  bestSweep(robot, model, input, left, load, { local, feed = false, reserve = false, exit = null }) {
    const nav = fieldNavigation(false);
    const origin = exit ?? robot.pos;
    const start = { ...robot, pos: origin };
    const speed = robot.cfg.drive.maxSpeed;
    const rate = .76 * robot.cfg.shooter.bps;
    const capacity = robot.cfg.storage.capacity;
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
      const visibleFuel = Math.min(capacity - load, .87 * target.fuel);
      const carried = local ? 0 : load;
      const firstScore = local ? .38 + staging / (.81 * speed) + .46 * sweep / (.56 * speed) + aimTime : travel + .73;
      const shots = feed ? visibleFuel : Math.min(carried + visibleFuel, Math.max(0, left - firstScore) * rate);
      const baselineShots = feed || local ? 0 : Math.min(load, Math.max(0, left - directReturn - .75) * rate);
      const gain = shots - baselineShots;
      if (gain < (local ? .69 : 5) || travel > left + (local ? .18 : -.32)) continue;
      const relative = angle(heading(this.teacher ? robot.pos : origin, this.teacher ? exit ?? target.entry ?? target : target),
        teacherHeading);
      const preference = teacherSpeed > .65 ? Math.cos(relative)
        * (this.teacher ? 2.2 * clamp((teacherSpeed - .65) / 2.1, 0, 1) : .24) : 0;
      const value = gain - (local ? 1.25 : 2.05) * travel + preference;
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
        : Math.max(1.12, staging / 2.35 + sweep / 1.85 + .85)),
      anchor: robot.pos, advanced: input.capture_s };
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
        const pass = off && !this.reserving && feedLane(robot.pos.x, robot.pos.z);
        const travel = this.sweepMotion(robot, model, input, job.target.entry, job.local ? 2.53 : 3.12, job.target.face);
        return this.plan(pass ? 'feed_stockpile' : job.local ? 'line_up_home_sweep' : 'line_up_midfield_sweep',
          robot, job.target.entry, travel, { intake: pass, pass, shoot: job.local && !off },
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
    const pace = (near || job.target.entry) && error > .95 ? .82 : job.target.rail ? 1.71 : job.local ? 2.26 : 2.83;
    const travel = this.sweepMotion(robot, model, input, job.target, pace, aim);
    const pass = off && !this.reserving && !inside && feedLane(robot.pos.x, robot.pos.z);
    return this.plan(pass ? 'feed_stockpile' : job.local ? 'sweep_home_fuel' : 'sweep_midfield_fuel',
      robot, job.target, travel, { intake: true, shoot: job.local && !off, pass },
      { expected_fuel: job.target.fuel, predicted_fuel_scored: job.shots, alternate_fuel: job.alternate });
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
    if (input.starting_exit) {
      const target = input.starting_exit;
      return this.plan('clear_starting_trench', robot, target,
        { vx: 3.72, vz: clamp(3.6 * (target.z - robot.pos.z), -.68, .68) }, {}, { drive_crossing: true });
    }
    const window = scoringWindow(input);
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
    const raw = input.observed_hopper_fill;
    this.hopperLowAt = raw != null && raw < .15 && !input.high_hopper_fuel ? this.hopperLowAt ?? now : null;
    this.fullReads = raw >= .77 || input.high_hopper_fuel ? this.fullReads + 1 : 0;
    let fill = Math.max(input.hopper_fill ?? 0, input.remembered_fill ?? 0);
    const empty = this.hopperLowAt != null && now - this.hopperLowAt > .44;
    if (empty && inside && now - this.lastGainAt > 1.30) fill = Math.min(fill, .11);
    const load = fill * robot.cfg.storage.capacity;
    const visible = { ...input, fuel: this.motion.fuel.points };
    const nav = fieldNavigation(input.trench_open);
    const eta = home(robot, false).distance / (.81 * robot.cfg.drive.maxSpeed);

    if (off) {
      const teacherHolding = this.teacher && !model.pass && fill >= .72 && left <= 5.2;
      if (!this.reserving && (teacherHolding || left <= Math.max(4.10, eta + (fill < .47 ? 2.60 : .92)))) {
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
        || (load >= 7 && left <= eta + 1.42 + load / (.71 * robot.cfg.shooter.bps)))) {
      if (this.job?.stage !== 'return') return this.returnHome(robot, input);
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
        || (volleyReady && (fill >= .29 || (this.volleyAt != null && !empty && fill >= .16))))) {
      if (this.job?.stage !== 'depart') this.job = null;
      return this.score(robot, input);
    }
    const underway = this.pursue(robot, model, visible, left, load, off);
    if (underway) return underway;
    if (inside && active && now - this.returnedAt < 1.5) return this.score(robot, input);
    const local = inside && (active || this.reserving) && fill < .69
      ? this.bestSweep(robot, model, visible, left, load, { local: true }) : null;
    let best = local;
    if (inside && !this.reserving && (off || (fill < .29 && left > 3.4))) {
      const homeFuel = visible.fuel.filter(([x, z]) => x < homeX + .35 && Math.abs(z) < HALF_W).length;
      const homeValue = off ? 0 : Math.max(local?.value ?? 0, (homeFuel - 12) * .33);
      for (const exit of exits(robot, input.trench_open)) {
        if (exit.distance / (.78 * robot.cfg.drive.maxSpeed) >= left - 1.1) continue;
        const choice = this.bestSweep(robot, model, visible, left, load, { local: false, feed: off, exit });
        if (choice && choice.value > Math.max(homeValue + (off ? 0 : 2.7), best?.value ?? 0)) {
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
    if (!inside && (this.reserving || (active && (load >= 14 || left <= eta + 2.0)))) return this.returnHome(robot, input);
    if (inside && active && (left <= 1.03 || (!empty && (fill >= .17 && (this.volleyAt == null || now - this.volleyAt < 1.35
        || now - this.lastGainAt < 2.25))))) return this.score(robot, input);
    if (!inside && off && !this.reserving && fill >= .68 && feedLane(x, z)) {
      return this.plan('feed_stockpile', robot, null, {}, { pass: true });
    }
    this.volleyAt = null;
    return this.look(robot, input, left, !inside, off);
  }
}

export class AdaptiveCycles extends DrivePlanner {
  constructor(speed, { teacher = false } = {}) {
    const motion = new LiveCycles(speed);
    super({ analog: true, soloPlanner: new FuelDecision(motion, teacher),
      headingTurnRate: GAMEPAD_TURN_RATE, analogTurnRate: GAMEPAD_TURN_RATE });
    this.motion = motion;
    this.visiblyLightAt = null;
    this.openingChecked = false;
    this.openingExit = null;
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
      }
    }
    if (this.openingExit && (!inOpening || phase !== 'auto' || now > this.openingExit.until
        || observed.carrying_fuel || observed.observed_hopper_fill > .27)) this.openingExit = null;
    const opening = this.openingExit;
    const state = { ...observed, starting_exit: opening, trench_open: observed.trench_open || cleared || !!opening,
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

// Plan FUEL trips from the partial field observations available to the live bot.
import { readFileSync } from 'node:fs';
import { BLUE, BUMP, HALF_L, HALF_W, HUB, TRENCH } from '../../js/constants.js';
import { Field } from '../../js/field.js';
import { obstacleAt, towerRect } from '../../js/nav.js';
import { returnLane, towerPickup, wallPickup } from '../../js/tactical4414.js';
import { feedLane, fieldNavigation } from './frsim-controls.mjs';

const replay = JSON.parse(readFileSync(new URL('./frsim-4414-solo-profile.json', import.meta.url)));
const feedProfile = JSON.parse(readFileSync(new URL('./frsim-4414-feed-profile.json', import.meta.url)));
const gate = Field.hubCenter(BLUE).x;
const line = Field.allianceLineX(BLUE);
const homeX = line - .55;
const bump = (HUB.size + BUMP.width) / 2;
const trench = HALF_W - TRENCH.clearWidth / 2;
const midfieldX = gate + 1.37;
const maxFeedX = 2.43;
const reserveSeconds = 2.25;
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
const distance = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
const angleError = (target, yaw) => Math.atan2(Math.sin(target - yaw), Math.cos(target - yaw));
const shiftEnds = { transition: 130, shift1: 105, shift2: 80, shift3: 55, shift4: 30, endgame: 0 };

export function scoringWindow(input) {
  if (!Number.isFinite(input.clock_s) || input.hub_lights.blue == null) return null;
  const active = input.hub_lights.blue;
  const phase = input.phase;
  const time = input.clock_s;
  if (phase === 'auto') return active ? { open: 0, close: time } : null;
  if (!(phase in shiftEnds)) return null;
  const left = Math.max(0, time - shiftEnds[phase]);
  if (active) return { open: 0, close: phase === 'shift4' ? time : left };
  return { open: left, close: phase === 'shift3' || phase === 'shift4' ? time : left + 25 };
}

function motion(robot, target, nav, fraction, face = null) {
  const { x, z } = robot.pos;
  const path = nav.plan(x, z, target.x, target.z);
  const point = path.find(p => distance(robot.pos, p) > .22) ?? target;
  const dx = point.x - x, dz = point.z - z;
  const d = Math.hypot(dx, dz);
  const gain = d > .10 ? Math.min(fraction * robot.cfg.drive.maxSpeed / d, 4.2) : 0;
  const rotation = face == null ? 0 : clamp(4.4 * angleError(face, robot.yaw), -5.5, 5.5);
  return { vx: dx * gain, vz: dz * gain, omega: rotation };
}

function collectMotion(robot, target, input, nav, speed, midfield = false) {
  const headingKnown = Number.isFinite(input.yaw_rad);
  const { x, z } = robot.pos;
  if (!target.pickup) return motion(robot, target, nav, speed, headingKnown ? target.face : null);
  const remaining = distance(robot.pos, target.pickup);
  if (!headingKnown) {
    const safe = midfield && remaining < 1.2 && target.x > x
      ? { x, z: Math.abs(target.z - z) > .38 ? target.z : clamp(z + .73 * Math.sign(z || 1), -3.42, 3.42) }
      : target;
    return motion(robot, safe, nav, safe === target ? speed : .42);
  }
  const targetBearing = Math.atan2(z - target.pickup.z, target.pickup.x - x);
  const offShift = midfield && input.hub_lights.blue === false;
  const missedSide = offShift && remaining > .38 && Math.abs(angleError(targetBearing, target.face)) > .62
    && input.fuel.some(([bx, bz]) => Math.hypot(bx - target.pickup.x, bz - target.pickup.z) < .31);
  const aim = remaining > .62 || missedSide ? targetBearing : target.face;
  const error = Math.abs(angleError(aim, robot.yaw));
  if (missedSide && error > .72 && (input.hopper_fill ?? 0) < .70) {
    return motion(robot, robot.pos, nav, 0, aim);
  }
  if (midfield && target.x > x && x > -.20 && remaining < 1.25 && error > .95) {
    return motion(robot, robot.pos, nav, 0, aim);
  }
  let pace = speed;
  if (remaining < 1.20 && error > .88) pace = Math.min(speed, .32);
  if (remaining > 2.15 && nav.los(x, z, target.pickup.x, target.pickup.z)) pace = Math.max(speed, .78);
  return motion(robot, target, nav, pace, aim);
}

function modelPreference(robot, model, target) {
  const speed = Math.hypot(model.vx, model.vz), range = distance(robot.pos, target);
  if (speed < .45 || range < .40) return 0;
  const alignment = (model.vx * (target.x - robot.pos.x) + model.vz * (target.z - robot.pos.z)) / (speed * range);
  return .38 * alignment;
}

function homeRoute(robot, tall, clear) {
  const nav = fieldNavigation(clear && !tall);
  const home = { x: homeX, z: robot.pos.z };
  return returnLane({ ...robot, halfL: .40 }, nav, home, clear && !tall) ?? {
    ...home, distance: nav.distance(robot.pos.x, robot.pos.z, home.x, home.z),
  };
}

function predictedShots(load, drive, window, rate) {
  const firingTime = window.close - Math.max(window.open, drive) - .62;
  return Math.min(load, Math.max(0, firingTime) * rate);
}

function cycleValue(load, drive, window, rate, carryIntoTransition) {
  const shots = predictedShots(load, drive, window, rate);
  if (!carryIntoTransition) return shots;
  // The AUTO gap pauses driving. Budget the remaining drive after it against
  // Transition, while still giving an AUTO score priority over a later one.
  const transitionTime = Math.max(0, 10 - Math.max(0, drive - window.close) - .62);
  return shots + .82 * Math.min(load - shots, transitionTime * rate);
}

function departure(robot, canTrench) {
  const nav = fieldNavigation(canTrench);
  const lanes = canTrench ? [bump, -bump, trench, -trench] : [bump, -bump];
  return lanes.map(z => {
    const target = { x: gate + 1.42, z };
    const distanceToLane = nav.distance(robot.pos.x, robot.pos.z, target.x, target.z);
    return { target, cost: distanceToLane + (Math.abs(z) === bump ? .55 : 0) };
  }).sort((a, b) => a.cost - b.cost)[0].target;
}

function sweepCandidates(robot, input, nav, atHome, minX = -7.70, maxX = 2.8) {
  const cells = new Map();
  const { x, z } = robot.pos;
  for (const [bx, bz] of input.fuel) {
    if ((atHome && bx > homeX + .25) || (!atHome && bx < Math.max(line + .25, minX))) continue;
    if (!atHome && bx > maxX + .20) continue;
    if (input.phase === 'auto' && bx > .21) continue;
    if (Math.hypot(bx - x, bz - z) > (atHome ? 4.1 : 5.8)) continue;
    const key = `${Math.floor(bx / .72)},${Math.floor(bz / .72)}`;
    const cell = cells.get(key) ?? { x: 0, z: 0, count: 0 };
    cell.x += bx;
    cell.z += bz;
    cell.count++;
    cells.set(key, cell);
  }
  const candidates = [];
  for (const cell of cells.values()) {
    if (cell.count < 3) continue;
    const target = { x: cell.x / cell.count, z: cell.z / cell.count };
    const d = distance(robot.pos, target);
    if (d < .60) continue;
    const ux = (target.x - x) / d, uz = (target.z - z) / d;
    const end = {
      x: clamp(target.x + .65 * ux, atHome ? -7.70 : minX, atHome ? homeX : input.phase === 'auto' ? -.06 : maxX),
      z: clamp(target.z + .65 * uz, -3.49, 3.49),
    };
    if (!nav.free(end.x, end.z) || (atHome && !nav.los(x, z, end.x, end.z))) continue;
    let fuel = 0;
    for (const [bx, bz] of input.fuel) {
      const along = (bx - x) * ux + (bz - z) * uz;
      const cross = (bz - z) * ux - (bx - x) * uz;
      if (along > .25 && along <= d + .9 && Math.abs(cross) <= .45) fuel++;
    }
    const depth = atHome ? Math.abs(end.x - replay.scoring_zone_x_m) : 0;
    candidates.push({ ...end, face: Math.atan2(-uz, ux), fuel, pickup: target,
      merit: fuel / (.9 + d) - .12 * depth });
  }
  return candidates.sort((a, b) => b.merit - a.merit).slice(0, 5);
}

function stockpileSweep(robot, model, input, nav, maxX) {
  const { x, z } = robot.pos;
  const reach = .40 + robot.cfg.intake.reach;
  const halfWidth = robot.cfg.intake.width / 2 + .06;
  const points = input.fuel.filter(([bx, bz]) => bx >= midfieldX && bx <= maxX + reach
    && Math.hypot(bx - x, bz - z) <= 4.5);
  const yaw = input.yaw_rad;
  let best = null;
  // Compare complete intake-width strips. A pile can span several of the cells
  // used to find a single pickup, especially along a wall or behind the HUB.
  for (let i = 0; i < 32; i++) {
    const face = (yaw ?? 0) + i * Math.PI / 16;
    const ux = Math.cos(face), uz = -Math.sin(face);
    const along = [];
    for (const [bx, bz] of points) {
      const dx = bx - x, dz = bz - z;
      const forward = ux * dx + uz * dz;
      if (forward >= .28 && forward < 4.5 && Math.abs(dx * uz - dz * ux) <= halfWidth) along.push(forward);
    }
    if (along.length < 5) continue;
    const align = Number.isFinite(yaw) ? Math.abs(angleError(face, yaw)) / 2.1 : .65;
    for (const run of [.65, 1.18, 1.95, 2.85, 3.65]) {
      const at = { x: x + run * ux, z: z + run * uz };
      if (at.x < midfieldX || at.x > maxX || Math.abs(at.z) > 3.49 || !nav.los(x, z, at.x, at.z)) continue;
      const lane = feedLane(at.x, at.z) && z * at.z > 0;
      const fuel = along.filter(v => v < run + reach).length;
      if (fuel < 5) continue;
      const value = fuel / (.65 + run / 2.3 + .75 * align)
        + (lane ? 1.8 : 0) - .85 * Math.max(0, at.x - x - .35)
        + modelPreference(robot, model, at);
      if (!best || value > best.value) best = { ...at, face, fuel, value };
    }
  }
  return best;
}

function stockpileMotion(robot, target, input, nav, speed) {
  const { x, z } = robot.pos;
  const direction = Math.atan2(z - target.z, target.x - x);
  const ux = Math.cos(direction), uz = -Math.sin(direction);
  let nextFuel = Infinity;
  const width = robot.cfg.intake.width / 2 + .08;
  for (const [bx, bz] of input.fuel) {
    const dx = bx - x, dz = bz - z;
    const along = dx * ux + dz * uz;
    if (along > .25 && Math.abs(dx * uz - dz * ux) < width) nextFuel = Math.min(nextFuel, along);
  }
  const yaw = input.yaw_rad;
  const error = Number.isFinite(yaw) ? Math.abs(angleError(direction, yaw)) : Math.PI;
  // Brake before first contact so a wide swerve chassis does not shove the pile sideways.
  const misaligned = error > .88 && nextFuel < 1.05;
  const command = motion(robot, target, nav, speed, Number.isFinite(yaw) ? direction : null);
  if (misaligned) {
    const { omega } = command;
    return { vx: 0, vz: 0, omega: Number.isFinite(yaw) ? omega : 4.2 };
  }
  if (error < .30) command.omega = 0;
  return command;
}

function pushOnReturn(robot, input, nav, home, fill) {
  const { x, z } = robot.pos;
  if (home.trench || fill < .82 || Math.abs(home.z - z) > .24 || !Number.isFinite(input.yaw_rad)
      || Math.abs(angleError(Math.PI, robot.yaw)) > .48) return null;
  const loose = input.fuel.filter(([bx, bz]) => bx > line + .05 && bx < x - .24
    && Math.abs(bz - home.z) < robot.cfg.frame.width / 2);
  const target = { x: line - .90, z: home.z };
  if (loose.length < 9 || x - Math.max(...loose.map(([bx]) => bx)) > 1.06
      || !nav.los(x, z, target.x, target.z)) return null;
  return { ...target, fuel: loose.length };
}

function railSweep(robot, input, nav) {
  const { x, z } = robot.pos;
  const rails = [
    { fixed: -HALF_L + .62, axis: 'z', min: -3.46, max: 3.46, nz: 0, nx: -1 },
    { fixed: -HALF_W + .62, axis: 'x', min: -7.67, max: homeX, nz: -1, nx: 0 },
    { fixed: HALF_W - .62, axis: 'x', min: -7.67, max: homeX, nz: 1, nx: 0 },
  ];
  let best = null;
  for (const { fixed, axis, min, max, nx, nz } of rails) {
    const along = robot.pos[axis], away = axis === 'z' ? x - fixed : z - fixed;
    if (Math.abs(away) > 1.25) continue;
    const spot = s => axis === 'z' ? { x: fixed, z: s } : { x: s, z: fixed };
    const start = spot(clamp(along, min, max));
    for (const sign of [-1, 1]) {
      const end = spot(clamp(along + 1.7 * sign, min, max));
      const run = Math.abs(end[axis] - along);
      if (run < .72 || !nav.los(x, z, start.x, start.z) || !nav.los(start.x, start.z, end.x, end.z)) continue;
      const laneFuel = input.fuel.filter(([bx, bz]) => {
        const alongFuel = ((axis === 'z' ? bz : bx) - along) * sign;
        return alongFuel >= .05 && alongFuel < run + .24
          && (bx - start.x) * nx + (bz - start.z) * nz > .16;
      }).length;
      const face = Math.atan2(-(nz + .52 * sign * Math.abs(nx)), nx + .52 * sign * Math.abs(nz));
      const turn = Number.isFinite(input.yaw_rad) ? Math.abs(angleError(face, robot.yaw)) : 1;
      const value = laneFuel / (1 + Math.abs(away) + .4 * turn);
      if (laneFuel >= 9 && (!best || value > best.value)) best = { ...end, face, fuel: laneFuel, value };
    }
  }
  return best;
}

export class SoloPlanner {
  constructor({ feed = false } = {}) {
    this.feed = feed;
    this.opening = undefined;
    this.returning = null;
    this.sweep = null;
    this.volley = null;
    this.secondTrip = null;
    this.collection = null;
    this.feeding = null;
    this.pushing = null;
    this.homeSupply = null;
    this.homeSearch = null;
    this.rail = null;
    this.endgameRefill = null;
    this.endgameRefillUsed = false;
    this.lastLit = null;
    this.lastInactive = null;
  }

  scoreTiming(robot, input) {
    if (!this.feed || !Number.isFinite(input.clock_s) || !(input.phase in shiftEnds)) return null;
    const end = shiftEnds[input.phase];
    const clock = input.clock_s;
    const time = input.capture_s;
    if (input.hub_lights.blue === true) {
      this.lastLit = { end, clock, time };
      this.lastInactive = null;
      return null;
    }
    if (input.hub_lights.blue === false && input.hub_lights.red === true) this.lastInactive = { end, time };
    const age = input.clock_age_s ?? 0;
    const distanceToHub = Math.hypot(robot.pos.x - gate, robot.pos.z);
    const flight = clamp(.75 + .115 * distanceToHub, .92, 1.45);
    const toOpen = clock - end - age;
    if (this.lastInactive?.end === end && time - this.lastInactive.time <= 1.2
        && /^shift[1-4]$/.test(input.phase) && toOpen >= -1 && toOpen <= flight + .12) return 'lead';

    const lit = this.lastLit;
    if (lit && lit.end > 0 && lit.clock - lit.end <= 3 && Math.abs(clock - lit.end) <= 3) {
      const elapsed = Math.max(time - lit.time, lit.end - clock);
      if (elapsed < HUB.scoreGrace - flight - .12) return 'grace';
    }
    return null;
  }

  stockpile(robot, model, input, window, fill) {
    if (!this.feed || !/^shift[1-4]$/.test(input.phase)
        || input.hub_lights.blue !== false || input.hub_lights.red !== true) {
      this.feeding = this.pushing = null;
      return null;
    }
    const { x, z } = robot.pos, now = input.capture_s;
    const nav = fieldNavigation(input.trench_open);
    const home = homeRoute(robot, fill > .25, input.trench_open);
    const returnLead = Math.max(feedProfile.retreat_s, home.distance / (.81 * robot.cfg.drive.maxSpeed) + 1.15);
    const secondsToOpen = window.open - (input.clock_age_s ?? 0);
    const reserving = secondsToOpen - returnLead <= reserveSeconds;
    if (this.pushing && (x <= this.pushing.target.x + .22 || now >= this.pushing.expires || secondsToOpen < .65)) {
      this.pushing = null;
    }
    if (!this.pushing && reserving && secondsToOpen >= returnLead + .65 && input.inside_blue_zone === false) {
      const target = pushOnReturn(robot, input, nav, home, fill);
      if (target) this.pushing = { target, expires: now + returnLead + .6 };
    }
    if (this.pushing) {
      this.feeding = null;
      const { target } = this.pushing;
      return { kind: 'push_fuel_home', target, expected_fuel: target.fuel,
        command: { ...motion(robot, target, nav, .62), intake: true, shoot: false } };
    }
    if (window.open <= feedProfile.retreat_s) {
      this.feeding = null;
      return null;
    }
    if (reserving && input.inside_blue_zone === true) {
      this.feeding = null;
      const pickup = fill < .64 ? this.collectHomeSupply(robot, input, nav, window) : null;
      return { kind: 'collect_return_load', target: pickup?.target ?? robot.pos, return_lead_s: returnLead,
        command: { ...(pickup?.command ?? { vx: 0, vz: 0, omega: 0, intake: true }), shoot: false } };
    }
    if (secondsToOpen <= returnLead) {
      this.feeding = null;
      if (!input.inside_blue_zone && !this.returning) this.returning = { target: home, start: now };
      return null;
    }
    if (x < gate + 1.18) {
      if (this.feeding?.kind !== 'departure' || now >= this.feeding.until) {
        const lane = departure(robot, input.trench_open);
        this.feeding = { kind: 'departure', target: lane, until: now + 1.7 };
      }
      const target = this.feeding.target;
      return { kind: 'start_stockpile', target, command: {
        ...motion(robot, target, nav, .97), intake: Math.abs(target.z) === bump, shoot: false,
      } };
    }
    const safeToFeed = feedLane(x, z);
    const loaded = fill >= .57;
    const collectionMaxX = reserving ? clamp(x + .32, midfieldX + .35, 1.65) : maxFeedX;
    if (this.feeding?.kind !== 'sweep' || now >= this.feeding.until
        || distance(robot.pos, this.feeding.target) < .36
        || this.feeding.reserving !== reserving || this.feeding.target.x > collectionMaxX
        || (!reserving && loaded && !feedLane(this.feeding.target.x, this.feeding.target.z))) {
      const candidates = sweepCandidates(robot, input, nav, false, midfieldX, collectionMaxX)
        .filter(p => nav.los(x, z, p.x, p.z));
      let best = null;
      for (const target of candidates) {
        const clearLane = feedLane(target.x, target.z);
        if (!reserving && loaded && (!clearLane || (safeToFeed && z * target.z < 0))) continue;
        const preference = modelPreference(robot, model, target);
        const value = target.merit + preference
          + (reserving ? -.34 * Math.abs(target.z - home.z) : clearLane ? 1.25 : 0);
        if (!best || value > best.value) best = { target: { ...target, model_preference: preference }, value };
      }
      const wide = !loaded && stockpileSweep(robot, model, input, nav, collectionMaxX);
      if (wide && wide.fuel >= Math.max(16, 1.18 * (best?.target.fuel ?? 0))) {
        this.feeding = { kind: 'sweep', target: wide, until: now + clamp(distance(robot.pos, wide) / 2.2 + .8, 1.4, 2.5), reserving };
      } else if (best) this.feeding = { kind: 'sweep', target: best.target, until: now + 1.15, reserving };
      else this.feeding = null;
    }
    const target = this.feeding?.target;
    const speed = clamp(Math.max(2.5, feedProfile.sweep_mps) / robot.cfg.drive.maxSpeed, .48, .83);
    const projectedX = x + .68 * model.vx;
    const moving = !reserving && !loaded && Math.hypot(model.vx, model.vz) > .75
      && model.vx <= .15 && projectedX >= midfieldX && projectedX <= maxFeedX;
    const search = reserving
      ? { x: clamp(x - .82, midfieldX + .30, -.55), z: home.z }
      : loaded ? { x: clamp(x, midfieldX + .22, maxFeedX), z: Math.sign(z || 1) * 1.90 }
      : { x: -.64, z: Math.abs(z) > 2.45 ? -Math.sign(z) * 1.65 : Math.sign(z || 1) * 2.9 };
    const aim = reserving && Number.isFinite(input.yaw_rad)
      ? Math.atan2(z - search.z, search.x - x) : null;
    const travel = target ? (target.pickup ? collectMotion(robot, target, input, nav, speed, true)
      : stockpileMotion(robot, target, input, nav, speed))
      : moving ? { vx: model.vx, vz: model.vz, omega: model.omega }
      : motion(robot, search, nav, !reserving && loaded && !safeToFeed ? .84 : speed, aim);
    return { kind: reserving ? 'collect_return_load' : 'feed_stockpile',
      target: target ?? (moving ? null : search), return_lead_s: returnLead,
      command: { ...travel, intake: true, pass: !reserving, shoot: false } };
  }

  transitionPickup(robot, input, fill) {
    const trip = this.secondTrip;
    if (!trip) return null;
    if (input.phase !== 'auto' && input.phase !== 'transition') {
      this.secondTrip = null;
      return null;
    }
    const time = input.capture_s, nav = fieldNavigation(input.trench_open);
    trip.elapsed += clamp(time - trip.seen, 0, .24);
    trip.seen = time;
    if (!trip.pickup && robot.pos.x < midfieldX) {
      if (trip.elapsed < 4.4) {
        return { kind: 'depart_for_transition', target: trip.target,
          command: { ...motion(robot, trip.target, nav, .98),
            intake: Math.abs(trip.target.z) === bump, shoot: false } };
      }
      this.secondTrip = null;
      return null;
    }
    if (!trip.pickup) {
      const target = sweepCandidates(robot, input, nav, false, midfieldX, .20)
        .find(p => nav.los(robot.pos.x, robot.pos.z, p.x, p.z));
      const z = clamp(robot.pos.z - .92 * Math.sign(robot.pos.z || trip.target.z), -3.22, 3.22);
      trip.pickup = target ?? { x: -.65, z, pickup: { x: -.95, z },
        face: Math.atan2(robot.pos.z - z, -.95 - robot.pos.x) };
      trip.elapsed = 0;
      trip.loadReads = 0;
    }
    const offRamp = robot.pos.x >= gate + 1.58;
    trip.loadReads = offRamp && input.observed_hopper_fill >= .57 ? trip.loadReads + 1 : 0;
    if (trip.loadReads >= 2 || trip.elapsed >= 1.85 || (trip.elapsed >= .62
        && (fill >= .80 || distance(robot.pos, trip.pickup) < .40))) {
      this.secondTrip = null;
      this.returning = { target: homeRoute(robot, true, false), start: time };
      return null;
    }
    return { kind: 'pickup_for_transition', target: trip.pickup,
      command: { ...collectMotion(robot, trip.pickup, input, nav, .67, true), intake: true, shoot: false } };
  }

  openingSweep(robot, input, window, fill) {
    const { x, z } = robot.pos;
    if (input.phase !== 'auto') {
      this.opening = null;
      return null;
    }
    if (this.opening === undefined) {
      const ready = window.close >= 18 && x > -6.0 && x < -3.15 && fill <= .21;
      if (ready) {
        const lane = departure(robot, input.trench_open);
        this.opening = { lane, side: Math.sign(lane.z), stage: 'cross' };
      } else this.opening = null;
    }
    const plan = this.opening;
    if (!plan || window.close < 20 - (replay.first_return_s + 1.6) || fill > (this.feed ? .84 : .58)) {
      this.opening = null;
      return null;
    }
    const open = fieldNavigation(input.trench_open);
    const stripX = clamp(this.feed ? feedProfile.opening_x_m : replay.opening_sweep_x_m - .32, -1.25, -.08);
    if (plan.stage === 'cross' && (x >= gate + 1.24 || (x > gate + 1 && distance(robot.pos, plan.lane) < .32))) {
      plan.stage = 'line_up';
    }
    const entryZ = plan.side * (HALF_W - (this.feed ? 1.08 : 1.63));
    if (plan.stage === 'line_up' && x >= stripX - .51 && Math.abs(z - entryZ) < .75) plan.stage = 'sweep';
    const crossing = plan.stage === 'cross';
    const underArm = crossing && Math.abs(plan.lane.z) === trench;
    if (underArm && !input.trench_open) {
      if (x > gate - .8) return null;
      plan.lane = departure(robot, false);
      plan.side = Math.sign(plan.lane.z);
    }
    const face = plan.side * Math.PI / 2;
    const width = this.feed ? feedProfile.opening_width_m : replay.opening_sweep_width_m;
    const target = crossing ? plan.lane : plan.stage === 'line_up'
      ? { x: stripX, z: entryZ }
      : { x: stripX, z: clamp(entryZ - plan.side * width, -3.46, 3.46) };
    if (plan.stage === 'sweep' && (distance(robot.pos, target) < .38 || plan.side * (z - target.z) < .21)) {
      this.opening = null;
      return null;
    }
    return { kind: 'opening_sweep', target, stage: plan.stage, command: {
      ...motion(robot, target, open, crossing ? 1 : .84, crossing ? null : face),
      intake: !crossing || Math.abs(plan.lane.z) === bump, shoot: false,
    } };
  }

  collectHomeSupply(robot, input, nav, window) {
    if (!this.feed || window.close < 1.25 || input.phase === 'auto') return null;
    const now = input.capture_s;
    if (this.homeSupply && (this.homeSupply.until <= now || this.homeSupply.phase !== input.phase
        || distance(robot.pos, this.homeSupply) < .38)) this.homeSupply = null;
    if (!this.homeSupply) {
      const points = input.fuel.filter(([x, z]) => x < homeX + .14 && Math.hypot(x - robot.pos.x, z - robot.pos.z) < 5.5);
      if (points.length < 10) return null;
      const chassis = { ...robot, halfL: .40, halfW: .48 };
      const tower = towerRect(BLUE);
      let best = null;
      for (const [x, z] of points) {
        const nearObstacle = obstacleAt(x, z, .12) || !nav.free(x, z);
        const towerStand = nearObstacle ? towerPickup(chassis, nav, tower, { x, z }) : null;
        const stand = towerStand ?? wallPickup(chassis, nav, { x, z });
        if (nearObstacle && !stand) continue;
        const at = stand ?? { x: Math.min(homeX, x), z };
        const run = distance(robot.pos, at);
        if (run < .64 || at.x > homeX + .12 || !nav.free(at.x, at.z)) continue;
        const pile = points.filter(([bx, bz]) => Math.hypot(bx - x, bz - z) < .69).length;
        const value = pile / (1 + run + (nav.los(robot.pos.x, robot.pos.z, at.x, at.z) ? 0 : .7));
        if (!best || value > best.value) best = { ...at, pile, value };
      }
      if (!best) return null;
      this.homeSupply = { ...best, until: now + 1.22, phase: input.phase };
    }
    const target = this.homeSupply;
    const face = Number.isFinite(input.yaw_rad) ? target.face ?? Math.atan2(robot.pos.z - target.z, target.x - robot.pos.x) : null;
    return { kind: 'collect_home_supply', target, expected_fuel: target.pile,
      command: { ...motion(robot, target, nav, .54, face), intake: true, shoot: true } };
  }

  lookForHomeFuel(robot, input, nav) {
    const now = input.capture_s;
    if (!this.homeSearch || distance(robot.pos, this.homeSearch) < .52 || now >= this.homeSearch.until) {
      this.homeSearch = {
        x: clamp(robot.pos.x, -6.85, -5.21),
        z: robot.pos.z > .45 ? -1.95 : 2.35,
        until: now + 2.5,
      };
    }
    const target = this.homeSearch;
    const face = Number.isFinite(input.yaw_rad) ? Math.atan2(robot.pos.z - target.z, target.x - robot.pos.x) : null;
    return { kind: 'look_for_home_fuel', target,
      command: { ...motion(robot, target, nav, .64, face), intake: true, shoot: true } };
  }

  planEndgameRefill(robot, model, input, window, rate) {
    const nav = fieldNavigation(false);
    const { x, z } = robot.pos;
    const travelSpeed = .72 * robot.cfg.drive.maxSpeed;
    const close = window.close - (input.clock_age_s ?? 0);
    let best;
    for (const lane of [bump, -bump]) {
      const exit = { x: gate + 1.42, z: lane };
      const outbound = nav.distance(x, z, exit.x, exit.z);
      const fromExit = { ...robot, pos: exit };
      for (const target of sweepCandidates(fromExit, input, nav, false, midfieldX, 1.30)) {
        const sweep = distance(exit, target);
        if (sweep > 3.5 || !nav.los(exit.x, exit.z, target.x, target.z)) continue;
        const returnRoute = homeRoute({ ...robot, pos: target }, true, false);
        const travel = (outbound + sweep + returnRoute.distance) / travelSpeed + 1.25;
        const shots = predictedShots(.72 * target.fuel, travel, { ...window, close }, rate);
        if (shots < 5.5 || close - travel < 2.8) continue;
        const value = shots - 1.15 * travel + modelPreference(robot, model, target);
        if (!best || value > best.value) best = { exit, target, travel, value };
      }
    }
    if (!best) return null;
    this.endgameRefillUsed = true;
    this.endgameRefill = { ...best, stage: 'depart', started: input.capture_s };
    return this.followEndgameRefill(robot, input, window);
  }

  followEndgameRefill(robot, input, window) {
    const trip = this.endgameRefill;
    const now = input.capture_s;
    const inside = input.inside_blue_zone === true;
    const nav = fieldNavigation(false);
    if (trip.stage !== 'return') {
      const route = homeRoute(robot, true, false);
      const returnTime = route.distance / (.70 * robot.cfg.drive.maxSpeed) + 2.;
      const left = window.close - (input.clock_age_s ?? 0);
      if (left <= returnTime || now - trip.started >= 5.8) {
        trip.stage = 'return';
      } else if (trip.stage === 'depart') {
        if (robot.pos.x < trip.exit.x - .18) return {
          kind: 'depart_for_endgame_refill', target: trip.exit, expected_fuel: trip.target.fuel,
          predicted_travel_s: trip.travel,
          command: { ...motion(robot, trip.exit, nav, .96), intake: true, shoot: false },
        };
        trip.stage = 'collect';
        trip.collectUntil = now + clamp(distance(robot.pos, trip.target) / (robot.cfg.drive.maxSpeed * .52) + .33, .7, 2.4);
      }
      if (trip.stage === 'collect') {
        if (distance(robot.pos, trip.target) > .36 && now < trip.collectUntil) return {
          kind: 'collect_endgame_refill', target: trip.target, expected_fuel: trip.target.fuel,
          command: { ...collectMotion(robot, trip.target, input, nav, .70, true), intake: true, shoot: false },
        };
        trip.stage = 'return';
      }
    }
    if (inside) {
      this.endgameRefill = null;
      return null;
    }
    trip.home ??= homeRoute(robot, true, false);
    return { kind: 'return_endgame_refill', target: trip.home,
      command: { ...motion(robot, trip.home, nav, .96), intake: true, shoot: false } };
  }

  choose(robot, model, input) {
    const time = input.capture_s, inside = input.inside_blue_zone === true;
    const active = input.hub_lights.blue === true;
    const { x, z } = robot.pos;
    const cfg = robot.cfg;
    const capacity = cfg.storage.capacity;
    const fill = Math.max(input.hopper_fill ?? 0, input.remembered_fill ?? 0);
    const load = fill * capacity;
    const shiftFour = this.feed && input.phase === 'shift4' && active;
    if ((!shiftFour || inside) && this.collection?.phase === 'shift4') this.collection = null;
    if (this.feed && (input.inside_blue_zone === false || (!active && input.score_timing !== 'grace'))) {
      this.volley = this.homeSearch = null;
    }
    if (input.score_timing && inside && load >= 5 && (!this.volley || time - this.volley.gainAt < 2.8)) {
      return { kind: 'finish_load', target: { x, z }, score_timing: input.score_timing,
        command: { vx: 0, vz: 0, omega: 0, intake: true, shoot: true } };
    }
    const window = scoringWindow(input);
    if (!window) return null;
    if (this.endgameRefill && input.phase === 'endgame' && active) {
      const refill = this.followEndgameRefill(robot, input, window);
      if (refill) return refill;
    }
    const opening = this.openingSweep(robot, input, window, fill);
    if (opening) return opening;
    const stockpile = this.stockpile(robot, model, input, window, fill);
    if (stockpile) return stockpile;

    if (this.feed) {
      const trip = this.transitionPickup(robot, input, fill);
      if (trip) return trip;
    } else {
      if (this.secondTrip && (x >= gate + 1.15 || time >= this.secondTrip.expires)) this.secondTrip = null;
      if (this.secondTrip) return {
        kind: 'depart_for_transition', target: this.secondTrip.target,
        command: { ...motion(robot, this.secondTrip.target, fieldNavigation(input.trench_open), .98),
          intake: true, shoot: false },
      };
    }
    if (this.returning && (inside || time - this.returning.start > 4.3)) this.returning = null;
    const nav = fieldNavigation(input.trench_open);
    const rate = Math.min(.61 * replay.scoring_burst_fuel_per_second, .65 * cfg.shooter.bps);
    if (!inside && x > homeX + .10) {
      const route = this.returning?.target ?? homeRoute(robot, fill > .25, input.trench_open);
      const eta = route.distance / (.74 * cfg.drive.maxSpeed);
      const early = input.phase === 'auto' || input.phase === 'transition';
      const full = fill >= (this.feed ? (early ? .76 : .87) : (early ? .57 : .79));
      const mustLeave = active ? window.close <= eta + .65 + load / rate
        : window.open <= eta + 1.2 && load >= 17;
      const staged = this.feed && !active && /^shift[1-4]$/.test(input.phase)
        && window.open <= Math.max(feedProfile.retreat_s, eta + 1.1);
      const carryIntoTransition = input.phase === 'auto' && window.close <= 11;
      const committedSweep = shiftFour && this.collection?.phase === 'shift4' ? this.collection : null;
      if (committedSweep && (full || mustLeave || time >= committedSweep.expires
          || distance(robot.pos, committedSweep) < .36)) {
        this.collection = null;
        this.returning = { target: route, start: time };
      }
      let best = this.returning ? null : committedSweep;
      if (!best && (early || shiftFour) && active && !full && (!mustLeave || carryIntoTransition) && !this.returning
          && x > gate + .85 && x <= 1.9) {
        const now = cycleValue(load, eta, window, rate, carryIntoTransition);
        for (const candidate of sweepCandidates(robot, input, nav, false)) {
          const extra = Math.min(capacity - load, .75 * candidate.fuel);
          if (extra < 7 || !nav.los(x, z, candidate.x, candidate.z)) continue;
          if (shiftFour && candidate.x > x + .55) continue;
          const walk = nav.distance(x, z, candidate.x, candidate.z);
          const exit = homeRoute({ ...robot, pos: candidate }, true, false);
          const arrive = (walk + exit.distance) / (.71 * cfg.drive.maxSpeed) + .34;
          if (shiftFour && arrive - eta > 1.9) continue;
          const projected = cycleValue(load + extra, arrive, window, rate, carryIntoTransition);
          const value = projected - .35 * arrive + (shiftFour ? modelPreference(robot, model, candidate) : 0);
          if (value >= now + 3.5 && (!best || value > best.value)) best = { ...candidate, value };
        }
      }
      if (!best || (this.collection && (distance(robot.pos, this.collection) < .30 || time >= this.collection.expires))) {
        this.collection = null;
      }
      if (best && shiftFour) {
        this.collection ??= { ...best, phase: 'shift4',
          expires: time + clamp(distance(robot.pos, best) / (.58 * cfg.drive.maxSpeed), .8, 2.2) };
        const target = this.collection;
        return { kind: 'sweep_on_scoring_return', target, expected_fuel: target.fuel,
          command: { ...collectMotion(robot, target, input, nav, .76, true), intake: true, shoot: false } };
      }
      if (best && early) {
        this.collection ??= { ...best, expires: time + .95 };
        const target = this.collection;
        const face = Number.isFinite(input.yaw_rad) ? target.face : null;
        return { kind: 'sweep_for_scoring_window', target, expected_fuel: target.fuel,
          command: { ...motion(robot, target, nav, .71, face), intake: true, shoot: false } };
      }
      const worthReturning = load >= 9
        && (mustLeave || (active && (full || ((early || shiftFour) && load >= 22 && !best))));
      if (!this.returning && (staged || worthReturning)) {
        this.returning = { target: route, start: time };
      }
      if (this.returning) {
        this.sweep = null;
        const target = this.returning.target;
        return { kind: 'return_with_load', target, predicted_shots: predictedShots(load, eta, window, rate),
          command: { ...motion(robot, target, nav, .94), intake: this.feed && !active && x > midfieldX,
            shoot: false } };
      }
    }
    if (!inside || !active) {
      this.sweep = this.volley = this.homeSearch = null;
      return null;
    }
    const score = input.scores.blue;
    if (this.feed || load >= 3) {
      this.volley ??= { score, gainAt: time, last: time };
      if (score != null && (this.volley.score == null || score > this.volley.score)) {
        this.volley.score = score;
        this.volley.gainAt = time;
      }
      if (this.feed && input.phase === 'endgame') {
        const lowRead = input.observed_hopper_fill != null && input.observed_hopper_fill <= .20;
        if (lowRead) {
          if (time - this.volley.last > 1.5) this.volley.lowSince = time;
          this.volley.lowSince ??= time;
        } else {
          this.volley.lowSince = null;
        }
      }
      this.volley.last = time;
    } else if (this.volley && time - this.volley.last > .9) {
      this.volley = null;
    }
    // A bright hopper image can be a stationary floor pile. Judge a parked
    // volley by scoreboard activity, independently of the trench clearance latch.
    const stalledScoring = this.feed && this.volley && time - this.volley.gainAt >= 2.8;
    const feeding = load >= 3 && !stalledScoring && (!this.volley || time - this.volley.gainAt < 2.8
      || (input.hopper_fill ?? 0) >= .24);
    if (this.rail && (this.rail.expires < time || distance(robot.pos, this.rail) < .27
        || this.rail.phase !== input.phase)) this.rail = null;
    if (this.feed && !['auto', 'transition'].includes(input.phase) && window.close > 2.3
        && (fill < .48 || stalledScoring) && (!this.sweep || fill < .15)) {
      const target = this.rail ?? railSweep(robot, input, nav);
      if (target) {
        this.rail ??= { ...target, phase: input.phase, expires: time + 1.7 };
        const face = Number.isFinite(input.yaw_rad) ? target.face : null;
        return { kind: 'sweep_home_rail', target, expected_fuel: target.fuel,
          command: { ...motion(robot, target, nav, .42, face), intake: true, shoot: true } };
      }
    }
    if (this.sweep && (distance(robot.pos, this.sweep) < .42 || time >= this.sweep.expires)) this.sweep = null;
    if (!this.sweep && (!feeding || fill < .69) && window.close > 1.6) {
      const options = sweepCandidates(robot, input, nav, true);
      const target = this.feed ? options.map(p => ({ ...p, model_preference: modelPreference(robot, model, p) }))
        .sort((a, b) => (b.merit + b.model_preference) - (a.merit + a.model_preference))[0] : options[0];
      if (target?.fuel >= (feeding ? 6 : 4)) this.sweep = { ...target, expires: time + 2.4 };
    }
    if (this.sweep && (!feeding || fill < .82)) {
      const face = Number.isFinite(input.yaw_rad) ? this.sweep.face : null;
      const speed = feeding ? .48 : .66;
      const travel = this.feed ? collectMotion(robot, this.sweep, input, nav, speed)
        : motion(robot, this.sweep, nav, speed, face);
      return { kind: 'sweep_alliance_zone', target: this.sweep, expected_fuel: this.sweep.fuel,
        command: { ...travel, intake: true, shoot: true } };
    }
    if (feeding) {
      return { kind: 'finish_load', target: { x, z },
        command: { vx: 0, vz: 0, omega: 0, intake: model.intake, shoot: true } };
    }
    const homeSupply = this.collectHomeSupply(robot, input, nav, window);
    if (input.phase === 'endgame' && stalledScoring && !this.endgameRefillUsed
        && (input.score_age_s ?? Infinity) <= 2.5 && time - (this.volley.lowSince ?? time) >= .55
        && (homeSupply?.expected_fuel ?? 0) <= 5) {
      const refill = this.planEndgameRefill(robot, model, input, window, rate);
      if (refill) return refill;
    }
    if (homeSupply) return homeSupply;
    if (input.phase === 'auto' && window.close >= 3.5 && window.close <= 11 && (load < 7 || stalledScoring)) {
      const target = departure(robot, input.trench_open);
      this.secondTrip = this.feed ? { target, seen: time, elapsed: 0 } : { target, expires: time + 2.55 };
      return { kind: 'depart_for_transition', target,
        command: { ...motion(robot, target, nav, .98), intake: true, shoot: false } };
    }
    if (stalledScoring && window.close >= .8) return this.lookForHomeFuel(robot, input, nav);
    return null;
  }
}

// HUB-outflow recirculation for the 4414 expert route.
//
// The replayed route assumes FUEL will be where the expert found it. Live, it often is not,
// so the robot can sit at a scoring spot with an empty hopper while the HUB is lit. In the
// 549-point live match it parked empty for the last nine seconds with 30-40 FUEL in view,
// most of it HUB outflow on the neutral side of the BUMP. This module takes over only in that
// situation: lit HUB, empty hopper, stalled score. It sweeps the best visible cluster, returns
// over the nearest BUMP lane while scoring, then hands control back to the route.
import { BLUE, BUMP, HUB } from '../../js/constants.js';
import { Field } from '../../js/field.js';
import { fieldNavigation } from './frsim-controls.mjs';
import { scoringWindow, sweepCandidates } from './frsim-solo-planner.mjs';

const line = Field.allianceLineX(BLUE);
const hubX = Field.hubCenter(BLUE).x;
const bumpLane = (HUB.size + BUMP.width) / 2;
const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
const angleError = (a, b) => Math.atan2(Math.sin(a - b), Math.cos(a - b));
const distance = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
const idle = { vx: 0, vz: 0, omega: 0, intake: false, shoot: false, pass: false, outtake: false };
const activePhases = new Set(['transition', 'shift1', 'shift2', 'shift3', 'shift4', 'endgame']);

function steer(robot, target, speed, input, nav) {
  const { x, z } = robot.pos;
  const lead = clamp((input.frame_age_ms ?? 0) / 1000, 0, .18);
  const [vx, vz] = input.velocity_mps ?? [0, 0];
  let point = target;
  if (!nav.los(x, z, target.x, target.z)) {
    point = nav.plan(x, z, target.x, target.z).find(p => Math.hypot(p.x - x, p.z - z) > .25) ?? target;
  }
  const dx = point.x - x - lead * vx, dz = point.z - z - lead * vz;
  const gain = Math.min(4.0, speed / Math.max(.05, Math.hypot(dx, dz)));
  return { vx: dx * gain, vz: dz * gain };
}

function face(robot, input, yaw) {
  return Number.isFinite(input.yaw_rad) ? clamp(3.8 * angleError(yaw, robot.yaw), -3.25, 3.25) : 0;
}

export function homeSpot(robot) {
  // Score from just behind the nearer BUMP; the loaded robot returns over it, not under a TRENCH.
  const lane = Math.abs(robot.pos.z - bumpLane) <= Math.abs(robot.pos.z + bumpLane) ? bumpLane : -bumpLane;
  return { x: line - .95, z: lane };
}

export class Recirculation {
  constructor(params, speed) {
    this.params = params;
    this.speed = speed;
    this.trip = null;
    this.emptySince = null;
    this.holdSince = null;
    this.lastScore = undefined;
    this.scoreChangedAt = -Infinity;
    this.cooldownUntil = -Infinity;
    this.trips = 0;
  }

  allowed(input) {
    if (!activePhases.has(input.phase) || input.hub_lights?.blue !== true) return false;
    return input.phase === 'endgame' || this.params.recirc_all_active;
  }

  track(input, routeSpeed) {
    const now = input.capture_s;
    // The live failure is the route holding a waypoint; a moving route already has a plan.
    this.holdSince = routeSpeed < this.params.recirc_route_speed ? this.holdSince ?? now : null;
    const score = input.scores?.blue;
    if (score != null && score !== this.lastScore) {
      this.lastScore = score;
      this.scoreChangedAt = now;
    }
    const fill = input.observed_hopper_fill ?? input.hopper_fill;
    const empty = Number.isFinite(fill) && fill < .15 && !input.high_hopper_fuel;
    this.emptySince = empty ? this.emptySince ?? now : null;
    return fill;
  }

  secondsLeft(input) {
    const window = scoringWindow(input);
    return window && window.open === 0 ? window.close - (input.clock_age_s ?? 0) : null;
  }

  update(robot, input, fuel, routeSpeed = 0) {
    const fill = this.track(input, routeSpeed);
    if (!this.params.recirc) return null;
    const now = input.capture_s;
    const left = this.secondsLeft(input);
    if (this.trip) {
      if (!this.allowed(input) || left == null) return this.finish(now, 'window_closed');
      return this.trip.mode === 'collect' ? this.collect(robot, input, fill, left) : this.return(robot, input, left);
    }
    if (!this.allowed(input) || input.inside_blue_zone !== true || now < this.cooldownUntil || left == null) return null;
    if (this.emptySince == null || now - this.emptySince < this.params.recirc_wait_s) return null;
    if (this.holdSince == null || now - this.holdSince < this.params.recirc_wait_s) return null;
    if (now - this.scoreChangedAt < this.params.recirc_stall_s) return null;
    const sweep = this.chooseSweep(robot, { ...input, fuel }, left);
    if (!sweep) return null;
    this.trip = { mode: 'collect', sweep, started: now, budget: sweep.outbound + 1.2 };
    this.trips++;
    return this.collect(robot, input, fill, left);
  }

  chooseSweep(robot, input, left) {
    const reach = this.params.recirc_reach_m;
    const options = { maxRun: reach };
    const home = sweepCandidates(robot, input, fieldNavigation(true), true, -7.70, line - .30, false, options);
    // Neutral-zone sweeps stop short of the far side of our HUB, where the outflow lands.
    const outflow = sweepCandidates(robot, input, fieldNavigation(true), false, line + .25, hubX + reach, false, options);
    let best = null;
    for (const candidate of [...home, ...outflow]) {
      if (candidate.fuel < this.params.recirc_min_fuel) continue;
      const outbound = distance(robot.pos, candidate) / (.80 * this.speed);
      const back = distance(candidate, homeSpot({ pos: candidate })) / (.75 * this.speed);
      // Leave time to drive out, come back over the BUMP and empty at least part of the load.
      if (outbound + back + 1.1 > left) continue;
      const value = candidate.fuel / (outbound + back + 1.1);
      if (!best || value > best.value) best = { ...candidate, outbound, back, value };
    }
    return best;
  }

  collect(robot, input, fill, left) {
    const trip = this.trip;
    const target = trip.sweep;
    // The HUD's high-hopper flag reads true at 14-43% full live, so the fill reading decides.
    const full = Number.isFinite(fill) ? fill >= this.params.recirc_fill : input.high_hopper_fuel === true;
    const late = left <= distance(robot.pos, homeSpot(robot)) / (.75 * this.speed) + 1.0;
    const arrived = distance(robot.pos, target) < .35;
    if (full || late || arrived || input.capture_s - trip.started > trip.budget) {
      trip.mode = 'return';
      trip.reason = full ? 'full' : late ? 'late' : arrived ? 'swept' : 'timeout';
      trip.home = homeSpot(robot);
      return this.return(robot, input, left);
    }
    const near = distance(robot.pos, target.pickup ?? target) < 1.1;
    const speed = near ? 1.9 : .86 * this.speed;
    return { kind: 'recirc_collect', target, expected_fuel: target.fuel, trip: this.trips,
      command: { ...idle, ...steer(robot, target, speed, input, fieldNavigation(true)),
        omega: face(robot, input, target.face), intake: true, shoot: true } };
  }

  return(robot, input, left) {
    const trip = this.trip;
    if (input.inside_blue_zone === true && robot.pos.x < line - .55) return this.finish(input.capture_s, trip.reason);
    const home = trip.home ?? homeSpot(robot);
    // A loaded hopper can stand above the TRENCH arm, so plan the return without TRENCHES.
    return { kind: 'recirc_return', target: home, trip: this.trips, seconds_left: left,
      command: { ...idle, ...steer(robot, home, .92 * this.speed, input, fieldNavigation(false)),
        omega: face(robot, input, Math.PI), intake: true, shoot: true } };
  }

  finish(now, reason) {
    this.trip = null;
    this.cooldownUntil = now + 1.0;
    // Require a fresh stall before the next trip, so a returning load gets time to score.
    this.scoreChangedAt = now;
    this.lastReason = reason;
    return null;
  }
}

// Closed-loop driving along a scoring and FUEL-feeding route learned from a solo replay.
import { readFileSync } from 'node:fs';
import { underTrench } from '../../js/nav.js';
import { fieldNavigation, keyboardCommand } from './frsim-controls.mjs';
import { DrivePlanner } from './frsim-drive-planner.mjs';

const episode = JSON.parse(readFileSync(new URL('./frsim-4414-expert-route.json', import.meta.url)));
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const angleError = (target, yaw) => Math.atan2(Math.sin(target - yaw), Math.cos(target - yaw));
const gamepadTurnRate = 4.8;
const phaseEnds = { auto: 20, transition: 33, shift1: 58, shift2: 83, shift3: 108, shift4: 133, endgame: 163 };

export const expertRouteSource = { total: episode.blue_total, personal_fuel: episode.personal_fuel };

export function expertPose(time) {
  const track = episode.pose_x_z_yaw;
  const index = clamp(time * episode.samples_per_second, 0, track.length - 1);
  const i = Math.floor(index), mix = index - i;
  const [x, z, yaw] = track[i];
  const [nextX, nextZ, nextYaw] = track[Math.min(i + 1, track.length - 1)];
  return { x: x + mix * (nextX - x), z: z + mix * (nextZ - z),
    yaw: yaw + mix * angleError(nextYaw, yaw) };
}

function gamepadControl(control, input, robot, maxSpeed) {
  const { vx, vz, omega, intake, shoot, pass, outtake } = control.executed;
  const forward = input.drive_frame === 'robot'
    ? Number.isFinite(input.yaw_rad) && [Math.cos(robot.yaw), -Math.sin(robot.yaw)]
    : input.camera?.basis?.[2] && [input.camera.basis[2][0], input.camera.basis[2][2]];
  const length = forward ? Math.hypot(...forward) : 0;
  const [fx, fz] = length > .2 ? forward.map(value => value / length) : [0, 0];
  return { ...control, gamepad: { right: clamp((vz * fx - vx * fz) / maxSpeed, -1, 1),
    forward: clamp((vx * fx + vz * fz) / maxSpeed, -1, 1),
    turn: clamp(omega / gamepadTurnRate, -1, 1), intake, score: shoot || pass, outtake } };
}

export class ExpertCycles {
  constructor({ speed = 14.1 * .3048 } = {}) {
    this.speed = speed;
    this.guard = new DrivePlanner({ feed: true, analog: true });
    this.clock = null;
    this.startedOnRoute = null;
    this.lightSince = null;
    this.lastLight = -Infinity;
    this.lastSeen = null;
    this.heading = null;
  }

  observe(input) {
    const observation = this.guard.observe(input);
    const fill = observation.observed_hopper_fill;
    if (this.lastSeen === null || observation.capture_s - this.lastSeen > .45) this.lightSince = null;
    this.lastSeen = observation.capture_s;
    if (Number.isFinite(fill) && fill < .19 && !input.high_hopper_fuel) {
      this.lightSince ??= observation.capture_s;
      this.lastLight = observation.capture_s;
    } else if (fill >= .26 || input.high_hopper_fuel) {
      this.lightSince = null;
    }
    const visiblyLight = !input.high_hopper_fuel && this.lightSince !== null
      && this.lastLight - this.lightSince >= .33 && observation.capture_s - this.lastLight <= .70;
    let yaw = observation.yaw_rad;
    if (Number.isFinite(yaw)) {
      const previous = this.heading;
      const dt = previous ? observation.capture_s - previous.time : Infinity;
      if (dt > 0 && dt <= .45 && Number.isFinite(observation.omega_rad_s)) {
        const predicted = previous.yaw + dt * clamp(observation.omega_rad_s, -9, 9);
        yaw = angleError(predicted + .55 * angleError(yaw, predicted), 0);
      }
      this.heading = { yaw, time: observation.capture_s };
    }
    return { ...observation, yaw_rad: yaw, trench_open: observation.trench_open || visiblyLight };
  }

  matchTime(input) {
    if (!Object.hasOwn(phaseEnds, input.phase) || !Number.isFinite(input.clock_s)) return null;
    const base = (input.phase === 'auto' ? 20 : 163) - input.clock_s;
    const time = input.capture_s;
    if (!this.clock || this.clock.base !== base || this.clock.phase !== input.phase) {
      this.clock = { base, phase: input.phase, time: time - clamp(input.clock_age_s ?? 0, 0, .70) };
    }
    return base + clamp(time - this.clock.time, 0, .98);
  }

  command(robot, model, input) {
    const t = this.matchTime(input);
    const { x, z } = robot.pos;
    if (t !== null && this.startedOnRoute === null) {
      const start = expertPose(0);
      this.startedOnRoute = input.phase === 'auto' && t <= 2.2 && Math.hypot(x - start.x, z - start.z) < .88;
    }
    let target = this.startedOnRoute && t !== null ? expertPose(t) : null;
    const gap = target ? Math.hypot(target.x - x, target.z - z) : Infinity;
    const blockedTrench = !input.trench_open && underTrench(x, z, .06);
    if (target && blockedTrench && input.phase === 'auto' && t <= .65
        && !input.carrying_fuel && !input.high_hopper_fuel && (input.observed_hopper_fill ?? 0) < .24) {
      const start = expertPose(0);
      if (Math.hypot(x - start.x, z - start.z) < .48) {
        // Wait briefly for a usable hopper reading before leaving the starting trench.
        const stop = { vx: 0, vz: 0, omega: 0, intake: false, shoot: false, pass: false, outtake: false };
        const control = keyboardCommand(robot, stop, input, { analog: true });
        control.reasons.push('expert_wait_preload_read');
        return gamepadControl(control, input, robot, this.speed);
      }
    }
    const fallback = !target || blockedTrench;
    if (fallback) {
      const control = this.guard.command(robot, model, input);
      control.reasons.push(this.startedOnRoute === false ? 'expert_start_mismatch'
        : blockedTrench ? 'expert_loaded_trench' : 'expert_route_unavailable');
      return gamepadControl(control, input, robot, this.speed);
    }

    const behind = expertPose(t - .13), ahead = expertPose(t + .20);
    const active = input.hub_lights.blue === true, inside = input.inside_blue_zone === true;
    const shootTiming = this.guard.solo.scoreTiming(robot, input);
    const shoot = inside && (active || shootTiming !== null);
    const face = expertPose(t + .18).yaw;
    const omega = Number.isFinite(input.yaw_rad) ? clamp(7 * angleError(face, robot.yaw), -gamepadTurnRate, gamepadTurnRate) : 0;
    // Track the demonstrated speed, with feedback from the current pose and a
    // small contribution from the checkpoint when it agrees on direction.
    let vx = (ahead.x - behind.x) / .33 + 3.35 * (target.x - x);
    let vz = (ahead.z - behind.z) / .33 + 3.35 * (target.z - z);
    if (vx * model.vx + vz * model.vz > 0 && gap < .65) {
      vx = .94 * vx + .06 * model.vx;
      vz = .94 * vz + .06 * model.vz;
    }
    const blockedAhead = !input.trench_open && underTrench(ahead.x, ahead.z, .07);
    const rejoin = gap > 1.95 || blockedAhead;
    if (rejoin) {
      const nav = fieldNavigation(input.trench_open);
      const remain = phaseEnds[input.phase] - t;
      let best = null;
      for (const lead of [.65, 1.35, 2.2, 3.0]) {
        const at = expertPose(t + Math.min(Math.max(0, remain - .08), lead));
        if (!nav.free(at.x, at.z)) continue;
        const length = nav.distance(x, z, at.x, at.z);
        const cost = length / (.86 * this.speed) + .24 * lead;
        if (!best || cost < best.cost) best = { at, cost };
      }
      if (!best || best.cost > Math.min(3.5, remain + 1.6)) {
        const control = this.guard.command(robot, model, input);
        control.reasons.push('expert_rejoin_unavailable');
        return gamepadControl(control, input, robot, this.speed);
      }
      target = best.at;
      const point = nav.plan(x, z, target.x, target.z).find(p => Math.hypot(p.x - x, p.z - z) > .25) ?? target;
      vx = 4.8 * (point.x - x);
      vz = 4.8 * (point.z - z);
    }
    const limit = Math.max(1, Math.hypot(vx, vz) / this.speed);
    vx /= limit;
    vz /= limit;

    const trench = underTrench(x, z, .32);
    const feedWindow = episode.feed_windows_s[input.phase];
    const feedTime = feedWindow && t >= feedWindow[0] - .55 && t <= feedWindow[1] + .45;
    const demonstratedPass = gap < 1.35 && !trench && input.inside_blue_zone === false && input.hub_lights.blue === false
      && input.hub_lights.red === true && feedTime;
    const intake = !trench;
    const plan = { kind: rejoin ? 'expert_rejoin' : 'expert_cycle', target, reference_time_s: t, route_error_m: gap,
      command: { vx, vz, omega, intake, shoot, pass: rejoin && !!feedTime && !demonstratedPass && input.inside_blue_zone === false,
        outtake: false } };
    const future = expertPose(t + .24);
    const px = x + .24 * vx, pz = z + .24 * vz;
    // A verified replay route can pass closer to the wall or tower than the
    // generic grid. Use that clearance only while tracking the same path.
    const routeClear = !rejoin && Math.hypot(px - future.x, pz - future.z) < 1.18
      && (input.trench_open || !underTrench(px, pz, .12));
    const ctl = keyboardCommand(robot, plan.command, input, { analog: true, scoreTiming: shootTiming,
      keyboardTurnRate: gamepadTurnRate, routeClear, feed: rejoin && !!feedTime });
    if (demonstratedPass) {
      ctl.keys.push('space');
      ctl.executed.pass = true;
      ctl.reasons.push('expert_feed_corridor');
    }
    ctl.reasons.unshift(plan.kind);
    return gamepadControl({ ...ctl, solo_plan: plan }, input, robot, this.speed);
  }
}

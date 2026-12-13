// Closed-loop driving along a scoring and FUEL-feeding route learned from a solo replay.
import { readFileSync } from 'node:fs';
import { BLUE, HALF_W, TRENCH } from '../../js/constants.js';
import { Field } from '../../js/field.js';
import { underTrench } from '../../js/nav.js';
import { blueBumperEdge, feedLane, fieldNavigation, gamepadControl, GAMEPAD_TURN_RATE as gamepadTurnRate, ShotTrigger,
  keyboardCommand } from './frsim-controls.mjs';
import { DrivePlanner } from './frsim-drive-planner.mjs';
import { AdaptiveRefill } from './frsim-adaptive-refill.mjs';
import { LiveCycles } from './frsim-live-cycles.mjs';
import { AdaptiveCycles, LEGACY_BRAIN } from './frsim-adaptive-cycles.mjs';
import { defaultParams, validateParams } from './frsim-params.mjs';
import { Recirculation } from './frsim-recirc.mjs';
import { FieldDecisions } from './frsim-decisions.mjs';
import { WindowEdges } from './frsim-edges.mjs';

const episode = JSON.parse(readFileSync(new URL('./frsim-4414-expert-route.json', import.meta.url)));
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const angleError = (target, yaw) => Math.atan2(Math.sin(target - yaw), Math.cos(target - yaw));
const phaseEnds = { auto: 20, transition: 33, shift1: 58, shift2: 83, shift3: 108, shift4: 133, endgame: 163 };
const trenchInnerZ = HALF_W - TRENCH.clearWidth;
const trenchCenterZ = HALF_W - TRENCH.clearWidth / 2;
const blueTrenchEnd = Field.hubCenter(BLUE).x + TRENCH.depth / 2;
const validPose = pose => Array.isArray(pose) && pose.length === 3 && pose.every(Number.isFinite);

export const expertRouteSource = { total: episode.blue_total, personal_fuel: episode.personal_fuel };

let liveRoute = null;
/** The route the focus model plays (frsim-4414-live-route.json), loaded on first use. */
export function expertRoute() {
  liveRoute ??= loadExpertRoute(new URL('./frsim-4414-live-route.json', import.meta.url));
  return liveRoute;
}

export function loadExpertRoute(path) {
  const route = JSON.parse(readFileSync(path, 'utf8'));
  const poses = route?.pose_x_z_yaw;
  const hz = route?.samples_per_second;
  if (!Number.isFinite(hz) || hz <= 0 || !Array.isArray(poses) || (poses.length - 1) / hz < phaseEnds.endgame
      || poses.some(pose => !validPose(pose))) {
    throw new Error('Expected a full-match expert route with finite x, z and yaw samples');
  }
  const alternate = route.opposite_trench_opening;
  if (alternate !== undefined && (!Array.isArray(alternate) || alternate.length <= phaseEnds.auto * hz
      || alternate.length >= poses.length || alternate.some(pose => !validPose(pose))
      || Math.abs(poses[0][1]) < trenchInnerZ || Math.abs(alternate[0][1]) < trenchInnerZ
      || poses[0][1] * alternate[0][1] >= 0)) {
    throw new Error('Expected an opening from the opposite trench that rejoins the full-match route');
  }
  if (route.live_cycles !== undefined && typeof route.live_cycles !== 'boolean') {
    throw new Error('Expected a boolean live_cycles setting');
  }
  for (const [phase, window] of Object.entries(route.feed_windows_s ?? {})) {
    if (!Object.hasOwn(phaseEnds, phase) || !Array.isArray(window) || window.length !== 2
        || !window.every(Number.isFinite) || window[0] > window[1]) {
      throw new Error('Expected valid phase windows for passing');
    }
  }
  for (const spans of [route.planned_spans_s, route.settled_volley_s, route.scoring_pauses_s]) {
    if (spans === undefined) continue;
    if (!Array.isArray(spans) || spans.some(span => !Array.isArray(span) || span.length !== 2
      || !span.every(Number.isFinite) || span[0] < 0 || span[1] > phaseEnds.endgame || span[0] > span[1])) {
      throw new Error('Expected ordered route time spans within the match clock');
    }
  }
  if (route.refill_scans !== undefined && (!Array.isArray(route.refill_scans)
      || route.refill_scans.some(scan => {
        if (!scan || typeof scan !== 'object') return true;
        const { at, from, center, to, range, travel_cost, min_z = -1.95, max_z = 2.03 } = scan;
        return ![at, from, center, to, range, travel_cost, min_z, max_z].every(Number.isFinite)
          || at < phaseEnds.shift4 || at > from || from >= center || center >= to || to > phaseEnds.endgame
          || range <= 0 || range > 1.65 || travel_cost < 0 || min_z >= max_z;
      }))) {
    throw new Error('Expected a valid End Game refill scan');
  }
  if (route.guarded_feed_phases !== undefined && (!Array.isArray(route.guarded_feed_phases)
      || route.guarded_feed_phases.some(phase => !/^shift[1-4]$/.test(phase)))) {
    throw new Error('Expected valid shifts for guarded route passing');
  }
  if (route.guarded_feed_windows_s !== undefined && (!route.guarded_feed_windows_s
      || typeof route.guarded_feed_windows_s !== 'object' || Array.isArray(route.guarded_feed_windows_s)
      || Object.entries(route.guarded_feed_windows_s).some(([phase, window]) => {
        if (!/^shift[1-4]$/.test(phase) || !Array.isArray(window) || window.length !== 3
            || !window.every(Number.isFinite)) return true;
        const [start, end, clearance] = window;
        return start < phaseEnds[phase] - 25 || end > phaseEnds[phase] || start >= end
          || clearance <= 0 || clearance >= 2.5;
      }))) {
    throw new Error('Expected a shift time window and HUB clearance for guarded passing');
  }
  const refill = route.adaptive_refill;
  if (refill !== undefined && (!refill || typeof refill !== 'object' || Array.isArray(refill)
      || !Object.values(refill).every(Number.isFinite)
      || (refill.sweepPace ?? 2.79) <= 0
      || (refill.leaveFill ?? .18) < 0 || (refill.leaveFill ?? .18) > 1
      || (refill.repeatAt ?? 147) < 133 || (refill.repeatAt ?? 147) >= 163)) {
    throw new Error('Expected a valid adaptive refill profile');
  }
  return route;
}

export function expertPose(time, route = episode) {
  const track = route.pose_x_z_yaw;
  const index = clamp(time * route.samples_per_second, 0, track.length - 1);
  const i = Math.floor(index), mix = index - i;
  const [x, z, yaw] = track[i];
  const [nextX, nextZ, nextYaw] = track[Math.min(i + 1, track.length - 1)];
  return { x: x + mix * (nextX - x), z: z + mix * (nextZ - z),
    yaw: yaw + mix * angleError(nextYaw, yaw) };
}

export class ExpertCycles {
  constructor({ speed = 14.1 * .3048, route = episode, params = defaultParams() } = {}) {
    this.params = validateParams(params);
    this.speed = this.params.speed_mps ?? speed;
    this.route = route;
    this.poseAt = time => expertPose(time, this.route);
    this.guard = new DrivePlanner({ feed: true, analog: true, crossings: this.params.smooth_crossings,
      hopperSpikes: this.params.hopper_spikes,
      ...(route.live_cycles ? { headingBudget: .52, headingTurnRate: gamepadTurnRate } : {}) });
    this.clock = null;
    this.startedOnRoute = null;
    this.trenchStartSide = null;
    this.lightSince = null;
    this.lastLight = -Infinity;
    this.lastSeen = null;
    this.heading = null;
    this.refillOffsets = new Map();
    this.adaptiveRefill = route.adaptive_refill ? new AdaptiveRefill({ ...route.adaptive_refill,
      moreTrips: Boolean(this.params.endgame_trips), lastTripS: this.params.endgame_trip_s }) : null;
    this.live = route.live_cycles ? new LiveCycles(this.speed, this.params) : null;
    this.recirc = this.params.recirc ? new Recirculation(this.params, this.speed) : null;
    const decisions = new FieldDecisions(this.params, this.speed);
    this.decisions = decisions.enabled() ? decisions : null;
    this.trigger = this.params.always_shoot
      ? new ShotTrigger({ passUntil: this.params.pass_until_s, prespin: this.params.prespin_s }) : null;
    this.edges = this.params.edge_shots ? new WindowEdges(this.params) : null;
    this.steadyOpen = false;
    this.highSince = null;
    this.adaptivePilot = null;
    this.adaptivePhase = null;
    this.emptyFinishAt = null;
    this.nextPickupCheck = -Infinity;
    this.lastConfirmedScore = null;
    this.lastScoreChange = -Infinity;
  }

  observe(input) {
    if (this.adaptivePhase !== input.phase) this.adaptivePilot = null;
    if (this.adaptivePilot) return this.adaptivePilot.observe(input);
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
    const estimated = this.live && yaw == null ? observation.pickup_heading : null;
    // A hopper that looks light may still hold a trip's load: the reading often shows 0 when full.
    let trenchOpen = (observation.trench_open || visiblyLight) && !observation.trip_loaded;
    if (this.params.steady_trench) {
      // Live, a nearly empty hopper reads 0 and 0.28-0.34 on alternate frames. One high frame shut the
      // TRENCH, the robot at its mouth was then inside an obstacle and backed away for 1-2 s. Once open,
      // the TRENCH stays open until a trip's intake loads the robot or the reading stays high 0.45 s.
      const now = observation.capture_s;
      const high = input.high_hopper_fuel === true || (Number.isFinite(fill) && fill >= .26);
      this.highSince = high ? this.highSince ?? now : null;
      const loaded = observation.trip_loaded || (this.highSince != null && now - this.highSince >= .45);
      this.steadyOpen = !loaded && (trenchOpen || this.steadyOpen);
      trenchOpen = this.steadyOpen;
    }
    const state = { ...observation, yaw_rad: yaw ?? estimated?.yaw_rad ?? null,
      yaw_source: estimated?.source ?? observation.yaw_source, trench_open: trenchOpen };
    this.live?.fuel.observe(state, this.guard.previous);
    return state;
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

  refillPose(input, time) {
    const scans = this.route.refill_scans;
    const poseAt = this.poseAt;
    if (input.phase !== 'endgame' || !scans || time === null) return poseAt;
    for (const { at, from, center, range, travel_cost, min_z = -1.95, max_z = 2.03 } of scans) {
      if (this.refillOffsets.has(from) || time < at || time >= from + .25) continue;
      const stripeX = poseAt(center).x;
      const visible = input.fuel.filter(([x, z]) => Math.abs(x - stripeX) <= 1.65 && z >= min_z && z <= max_z);
      if (visible.length < 13) continue;
      let bestOffset = 0, bestValue = -Infinity;
      for (const dx of [0, -range, -.5 * range, .5 * range, range]) {
        const fuel = visible.reduce((sum, [x]) => sum + Math.max(0, 1 - Math.abs(x - (stripeX + dx)) / .76), 0);
        const value = fuel - travel_cost * Math.abs(dx);
        if (value > bestValue) {
          bestValue = value;
          bestOffset = dx;
        }
      }
      this.refillOffsets.set(from, bestOffset);
    }
    return at => {
      const pose = poseAt(at);
      for (const { from, center, to } of scans) {
        const offset = this.refillOffsets.get(from);
        if (!offset || at < from || at > to) continue;
        const fraction = at < center ? (at - from) / (center - from) : (to - at) / (to - center);
        return { ...pose, x: pose.x + offset * Math.sin(Math.PI * .5 * fraction) };
      }
      return pose;
    };
  }

  command(robot, model, input) {
    const chosen = this.chooseControl(robot, model, input);
    let control = this.params.smooth_crossings ? this.steady(robot, input, chosen) : chosen;
    if (this.edges) control = this.edges.apply(robot, input, control, this.matchTime(input));
    // Last, so whichever part of the controller drove, the shooter stays spun up while a shot can't be wasted.
    return this.trigger ? this.trigger.apply(robot, input, control) : control;
  }

  /**
   * Every command, whichever part of the controller made it, passes the drive planner's crossing
   * checks last: back off and try again when pushing into a BUMP or TRENCH without moving, and line
   * up on a TRENCH lane before the opening. Live, the AUTO return pushed at a BUMP edge for 5 s and
   * route rejoins entered TRENCHES off centre, because nothing after the plan looked at progress.
   */
  steady(robot, input, control) {
    const executed = control?.executed;
    const { x, z } = robot.pos;
    if (!executed || !Number.isFinite(x) || !Number.isFinite(z)
        || control.reasons?.some(reason => reason === 'trench_funnel' || reason.startsWith('stall_')
          || reason === 'expert_trench_exit')) return control;
    const guard = this.guard, time = input.capture_s, speed = robot.cfg.drive.maxSpeed;
    const yaw = Number.isFinite(input.yaw_rad) ? robot.yaw : NaN;
    const stalled = guard.stalled(x, z, time, Math.hypot(executed.vx, executed.vz) > .36);
    const goal = { ...executed };
    const guided = guard.recoverStall(x, z, yaw, time, goal, stalled, speed) ?? guard.funnelIntoTrench(x, z, yaw, goal, speed);
    if (!guided) return control;
    Object.assign(goal, guided.goal);
    const ctl = keyboardCommand(robot, goal, input, { analog: true, keyboardTurnRate: gamepadTurnRate });
    ctl.reasons.unshift(guided.reason, ...control.reasons);
    ctl.solo_plan = control.solo_plan ?? null;
    guard.previous = ctl.executed;
    return gamepadControl(ctl, input, robot, this.speed);
  }

  chooseControl(robot, model, input) {
    if (this.adaptivePilot) return this.adaptivePilot.command(robot, model, input);
    let control = this.routeCommand(robot, model, input);
    if (this.decisions && this.startedOnRoute) {
      const plan = this.decisions.update(robot, input, this.live?.fuel.points ?? input.fuel, control,
        { t: this.matchTime(input), poseAt: this.poseAt });
      if (plan) {
        let ctl = keyboardCommand(robot, plan.command, input, { analog: true, keyboardTurnRate: gamepadTurnRate,
          keepHome: ['zone_sweep', 'full_volley', 'play_sweep', 'play_volley'].includes(plan.kind) });
        ctl.reasons.unshift(plan.kind);
        ctl.solo_plan = plan;
        if (this.live) ctl = this.live.shape(robot, input, ctl);
        this.guard.previous = ctl.executed;
        return gamepadControl(ctl, input, robot, this.speed);
      }
    }
    if (this.recirc && this.startedOnRoute) {
      const routeSpeed = Math.hypot(control.executed.vx, control.executed.vz);
      const trip = this.recirc.update(robot, input, this.live?.fuel.points ?? input.fuel, routeSpeed);
      if (trip) {
        const ctl = keyboardCommand(robot, trip.command, input, { analog: true, keyboardTurnRate: gamepadTurnRate });
        ctl.reasons.unshift(trip.kind);
        this.guard.previous = ctl.executed;
        return gamepadControl({ ...ctl, solo_plan: trip }, input, robot, this.speed);
      }
    }
    if (!this.live || !this.startedOnRoute) return control;
    const pickup = this.params.adaptive_handoff ? this.pickupOverride(robot, model, input, control) : null;
    if (pickup) return pickup;
    const plan = this.live.choose(robot, input, control, this.trenchStartSide);
    if (plan) {
      control = keyboardCommand(robot, plan.command, input,
        { analog: true, feed: plan.command.pass, keepHome: plan.command.shoot,
          keyboardTurnRate: gamepadTurnRate, routeClear: plan.reuseMotion });
      control.reasons.unshift(plan.kind);
      control.solo_plan = plan;
    }
    control = this.live.shape(robot, input, control);
    // The hopper estimate needs the actions actually sent by the replay controller too.
    this.guard.previous = control.executed;
    return gamepadControl(control, input, robot, this.speed);
  }

  pickupOverride(robot, model, input, control) {
    const { capture_s: now, observed_hopper_fill: fill, phase } = input;
    const clock = this.matchTime(input);
    const score = input.scores.blue;
    if (score != null && score !== this.lastConfirmedScore) {
      this.lastConfirmedScore = score;
      this.lastScoreChange = now;
    }
    const atHome = input.inside_blue_zone === true && input.hub_lights.blue === true;
    const dry = atHome && fill != null && fill < .15 && !input.high_hopper_fuel;
    this.emptyFinishAt = dry ? this.emptyFinishAt ?? now : null;
    if (this.emptyFinishAt == null || now - this.emptyFinishAt < .64) return null;
    const atFinish = phase === 'endgame' && this.adaptiveRefill?.mode === 'second'
      && clock >= this.adaptiveRefill.arrival + .60;
    const canRefill = phase !== 'auto' && clock != null && phaseEnds[phase] - clock > 8.2
      && now - this.lastScoreChange >= 1.8 && now >= this.nextPickupCheck
      && Math.hypot(control.executed.vx, control.executed.vz) <= 1.05;
    if (!atFinish && !canRefill) return null;
    this.nextPickupCheck = now + .72;
    const pilot = new AdaptiveCycles(robot.cfg.drive.maxSpeed, { weights: LEGACY_BRAIN });
    pilot.motion.fuel = this.live.fuel;
    const decision = pilot.command(robot, model, input);
    const plan = decision.solo_plan;
    const better = plan?.kind === 'depart_for_midfield_refill' && plan.expected_fuel >= 27
      && plan.predicted_fuel_scored >= (plan.alternate_fuel ?? 0) + 20;
    if (!atFinish && !better) return null;
    this.adaptivePilot = pilot;
    this.adaptivePhase = phase;
    return decision;
  }

  routeCommand(robot, model, input) {
    const t = this.matchTime(input);
    const { x, z } = robot.pos;
    if (t !== null && this.startedOnRoute === null) {
      const start = this.poseAt(0);
      const alternate = this.route.opposite_trench_opening;
      const fromLine = x - Field.allianceLineX(BLUE);
      // Vision may acquire the robot after its AUTO has already driven out of the TRENCH.
      const earlyReach = clamp((t + .30) * (alternate ? this.speed : robot.cfg.drive.maxSpeed), 1.15, 4.60);
      const laneInnerZ = trenchInnerZ - .16 - .72 * Math.max(0, x - blueTrenchEnd);
      const inTrenchLane = Math.abs(start.z) >= trenchInnerZ && fromLine >= -1.15 && fromLine <= earlyReach
        && Math.abs(z) >= laneInnerZ && Math.abs(z) <= HALF_W + .10;
      const sameTrench = inTrenchLane && z * start.z > 0;
      const adaptiveTrench = alternate && inTrenchLane && Math.abs(z) >= 1.65;
      this.startedOnRoute = input.phase === 'auto' && t <= 2.2
        && (Math.hypot(x - start.x, z - start.z) < .88 || sameTrench || !!adaptiveTrench);
      if (this.startedOnRoute && adaptiveTrench) {
        this.trenchStartSide = Math.sign(z);
        if (!sameTrench) {
          this.route = { ...this.route, pose_x_z_yaw: [...alternate, ...this.route.pose_x_z_yaw.slice(alternate.length)] };
        }
      }
    }
    const routePose = this.refillPose(input, t);
    const fuelView = this.live && input.phase === 'endgame' ? { ...input, fuel: this.live.fuel.points } : input;
    const expertPose = this.adaptiveRefill?.pose(fuelView, t, routePose) ?? routePose;
    let target = this.startedOnRoute && t !== null ? expertPose(t) : null;
    const gap = target ? Math.hypot(target.x - x, target.z - z) : Infinity;
    const blockedTrench = !input.trench_open && underTrench(x, z, .06);
    if (target && blockedTrench && input.phase === 'auto' && t <= .65
        && !input.carrying_fuel && !input.high_hopper_fuel && (input.observed_hopper_fill ?? 0) < .24) {
      const start = expertPose(0);
      if (this.trenchStartSide !== null || Math.hypot(x - start.x, z - start.z) < .48) {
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

    if (this.trenchStartSide !== null && input.phase === 'auto' && t <= 2.4 && x < blueTrenchEnd + .44
        && z * this.trenchStartSide >= trenchInnerZ - .16 && input.trench_open) {
      // Preserve the pre-match angle and center the chassis until its rear clears the trench.
      const laneZ = this.trenchStartSide * trenchCenterZ;
      const lateralError = laneZ - z;
      const command = { vx: this.speed * clamp(1 - 1.45 * Math.abs(lateralError), .34, .94),
        vz: clamp(4 * lateralError, -.84, .84), omega: 0, intake: false, shoot: false, pass: false, outtake: false };
      const control = keyboardCommand(robot, command, input, { analog: true, routeClear: true });
      control.reasons.push('expert_trench_exit');
      return gamepadControl({ ...control, solo_plan: { kind: 'expert_cycle', target, reference_time_s: t,
        route_error_m: gap, command } }, input, robot, this.speed);
    }
    if (this.live && this.trenchStartSide !== null && input.phase === 'auto' && t <= 1.55
        && x >= blueTrenchEnd + .44 && x <= -1.35 && z * this.trenchStartSide > 2.91) {
      const pickup = { x: -.25, z: this.trenchStartSide * 1.55 };
      if (fieldNavigation(input.trench_open).los(x, z, pickup.x, pickup.z)) {
        const dx = pickup.x - x, dz = pickup.z - z;
        const gain = this.speed / Math.hypot(dx, dz);
        const turn = Number.isFinite(input.yaw_rad) ? 3.8 * angleError(Math.atan2(-dz, dx), robot.yaw) : 0;
        const command = { vx: dx * gain, vz: dz * gain, omega: turn, intake: true, shoot: false, pass: false, outtake: false };
        const control = keyboardCommand(robot, command, input, { analog: true, keyboardTurnRate: gamepadTurnRate });
        control.reasons.push('expert_diagonal_after_trench');
        return gamepadControl({ ...control, solo_plan: { kind: 'expert_cycle', target: pickup, reference_time_s: t,
          route_error_m: gap, command } }, input, robot, this.speed);
      }
    }

    // Leading by FRSim's 0.17 s input lag as well lost 43 in live mode (2026-12-09): compensate the frame only.
    const delay = this.live ? clamp((input.frame_age_ms ?? 0) / 1000, 0, this.params.delay_comp_max_s) : 0;
    const shift = delay + this.params.route_lead_s;
    const followAt = shift !== 0 ? clamp(t + shift, 0, phaseEnds[input.phase]) : t;
    const behind = expertPose(followAt - .13), ahead = expertPose(followAt + .20);
    const active = input.hub_lights.blue === true, inside = input.inside_blue_zone === true;
    const shootTiming = this.guard.solo.scoreTiming(robot, input);
    // FUEL already in the feed path can leave after the score trigger is released.
    const nearAutoExit = input.phase === 'auto' && t >= 18
      && x + .35 * Math.max(0, input.velocity_mps?.[0] ?? 0) > Field.allianceLineX(BLUE) + .32;
    const pauseScoring = this.route.scoring_pauses_s?.some(([from, to]) => t >= from && t <= to);
    const shoot = inside && !nearAutoExit && !pauseScoring && (active || shootTiming !== null);
    const fill = input.observed_hopper_fill ?? input.hopper_fill ?? .28;
    const settle = this.route.settled_volley_s?.some(([from, to]) => t >= from && t <= to);
    const readyToSettle = this.adaptiveRefill?.settled(t, settle) ?? settle;
    if (readyToSettle && !pauseScoring && input.phase === 'endgame' && active && inside && x <= -5.08
        && fill > this.params.settle_min_fill) {
      const command = { vx: 0, vz: 0, omega: 0, shoot: true, intake: false, pass: false, outtake: false };
      const control = keyboardCommand(robot, command, input, { analog: true, keepHome: true,
        scoreTiming: shootTiming, keyboardTurnRate: gamepadTurnRate });
      control.reasons.unshift('settled_refill_volley');
      return gamepadControl({ ...control, solo_plan: { kind: 'settled_refill_volley',
        target: robot.pos, command } }, input, robot, this.speed);
    }
    const face = expertPose(followAt + .18).yaw;
    const turnRate = ['rear_rail', 'violet_rear_rail'].includes(input.yaw_source)
      ? input.omega_rad_s : this.guard.previous?.omega;
    const headingNow = robot.yaw + delay * clamp(turnRate ?? 0, -gamepadTurnRate, gamepadTurnRate);
    const omega = Number.isFinite(input.yaw_rad) ? clamp(7 * angleError(face, headingNow), -gamepadTurnRate, gamepadTurnRate) : 0;
    // Track the demonstrated speed, with feedback from the current pose and a
    // small contribution from the checkpoint when it agrees on direction. A live frame is
    // already old by the time it drives the gamepad. Compare both poses at the same time.
    const aim = shift !== 0 ? expertPose(followAt) : target;
    const [observedVx, observedVz] = input.velocity_mps ?? [0, 0];
    const gain = this.params.track_gain;
    let vx = (ahead.x - behind.x) / .33 + gain * (aim.x - x - delay * clamp(observedVx, -this.speed, this.speed));
    let vz = (ahead.z - behind.z) / .33 + gain * (aim.z - z - delay * clamp(observedVz, -this.speed, this.speed));
    if (vx * model.vx + vz * model.vz > 0 && gap < .65) {
      vx = .94 * vx + .06 * model.vx;
      vz = .94 * vz + .06 * model.vz;
    }
    const blockedAhead = !input.trench_open && underTrench(ahead.x, ahead.z, .07);
    const rejoin = gap > this.params.rejoin_gap_m || blockedAhead;
    if (rejoin) {
      const nav = fieldNavigation(input.trench_open);
      const remain = phaseEnds[input.phase] - t;
      let best = null;
      const held = this.live?.rejoin;
      if (held?.phase === input.phase && t < held.until && Math.hypot(x - held.at.x, z - held.at.z) > .50
          && nav.free(held.at.x, held.at.z)) {
        best = { at: held.at, cost: nav.distance(x, z, held.at.x, held.at.z) / (.86 * this.speed) };
      } else {
        for (const lead of [.65, 1.35, 2.2, 3.0]) {
          const at = expertPose(t + Math.min(Math.max(0, remain - .08), lead));
          if (!nav.free(at.x, at.z)) continue;
          const length = nav.distance(x, z, at.x, at.z);
          const cost = length / (.86 * this.speed) + .24 * lead;
          if (!best || cost < best.cost) best = { at, cost };
        }
        if (best && this.live) this.live.rejoin = { at: best.at, until: t + .70, phase: input.phase };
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
    } else if (this.live) {
      this.live.rejoin = null;
    }
    const limit = Math.max(1, Math.hypot(vx, vz) / this.speed);
    vx /= limit;
    vz /= limit;

    const trench = underTrench(x, z, .32);
    const feedWindow = this.route.feed_windows_s?.[input.phase];
    // A short feed beside the trench can deflect toward the HUB. Clear the arm and skirt first.
    const feedX = x + .42 * Math.min(0, vx, input.velocity_mps?.[0] ?? 0);
    const besideTrench = this.route.opposite_trench_opening && Math.abs(z) >= trenchInnerZ && feedX < blueTrenchEnd + 1.50;
    const feedTime = feedWindow && !besideTrench && t >= feedWindow[0] - .55 && t <= feedWindow[1] + .45;
    let safeDemonstration = true;
    if (this.route.guarded_feed_phases?.includes(input.phase)) {
      const [driveX, driveZ] = input.velocity_mps ?? [0, 0];
      const predictedX = x + .50 * Math.min(vx, driveX, 0);
      const predictedZ = z + .46 * (Math.abs(vz) > Math.abs(driveZ) ? vz : driveZ);
      safeDemonstration = predictedX > blueBumperEdge(input.yaw_rad) + .54 && z * predictedZ > 0
        && feedLane(x, z) && feedLane(predictedX, predictedZ) && Math.abs(omega) < 3.6;
    }
    const guardedWindow = this.route.guarded_feed_windows_s?.[input.phase];
    if (guardedWindow && t > guardedWindow[0] && t < guardedWindow[1]) {
      const [driveX, driveZ] = input.velocity_mps ?? [0, 0];
      const predictedX = x + .37 * Math.min(vx, driveX, 0);
      const predictedZ = z + .37 * (Math.abs(vz) > Math.abs(driveZ) ? vz : driveZ);
      safeDemonstration &&= Math.min(Math.abs(z), Math.abs(predictedZ)) >= guardedWindow[2]
        && z * predictedZ > 0 && predictedX > blueBumperEdge(input.yaw_rad) + .47;
    }
    const demonstratedPass = gap < 1.35 && !trench && input.inside_blue_zone === false && input.hub_lights.blue === false
      && input.hub_lights.red === true && feedTime && safeDemonstration;
    const intake = !trench;
    const plan = { kind: rejoin ? 'expert_rejoin' : 'expert_cycle', target, reference_time_s: t, route_error_m: gap,
      command: { vx, vz, omega, intake, shoot, pass: rejoin && !!feedTime && !demonstratedPass && input.inside_blue_zone === false,
        outtake: false } };
    const future = expertPose(t + .24);
    const px = x + .24 * vx, pz = z + .24 * vz;
    // A verified replay route can pass closer to the wall or tower than the
    // generic grid. Use that clearance only while tracking the same path.
    const planned = this.route.planned_spans_s?.some(([from, to]) => t >= from && t <= to);
    const routeClear = !planned && !rejoin && Math.hypot(px - future.x, pz - future.z) < 1.18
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

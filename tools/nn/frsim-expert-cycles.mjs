// Closed-loop driving along a scoring and FUEL-feeding route learned from a solo replay.
import { readFileSync } from 'node:fs';
import { BLUE, HALF_L, HALF_W, TRENCH } from '../../js/constants.js';
import { Field } from '../../js/field.js';
import { underTrench } from '../../js/nav.js';
import { blueBumperEdge, feedLane, fieldNavigation, gamepadControl, GAMEPAD_TURN_RATE as gamepadTurnRate, ShotTrigger,
  keyboardCommand } from './frsim-controls.mjs';
import { DrivePlanner } from './frsim-drive-planner.mjs';
import { AdaptiveRefill } from './frsim-adaptive-refill.mjs';
import { LiveCycles } from './frsim-live-cycles.mjs';
import { AdaptiveCycles, LEGACY_BRAIN } from './frsim-adaptive-cycles.mjs';
import { defaultParams, validateParams } from './frsim-params.mjs';
import { DECIDE_S, ROUTE_OPTIONS, routeObservation } from './frsim-option-policy.mjs';

const AI_HOLD_S = 4;

/** The seeing AI's learned decision weights (frsim-learn.py), for the pilots this controller hands control to. */
function learnedBrain(extra = {}) {
  const brain = JSON.parse(readFileSync(new URL('./frsim-brain.json', import.meta.url), 'utf8'));
  return { ...(brain.weights ?? brain), ...extra };
}
import { Recirculation } from './frsim-recirc.mjs';
import { FieldDecisions } from './frsim-decisions.mjs';
import { FuelWorld } from './frsim-fuel-world.mjs';
import { DRIVER_DECIDE_S, DriverPolicy, Unstick, actionFor, alongTower, alongTrench, clearAhead, driverCommand, driverObservation, passClear } from './frsim-driver.mjs';
import { WindowEdges } from './frsim-edges.mjs';

const episode = JSON.parse(readFileSync(new URL('./frsim-4414-expert-route.json', import.meta.url)));
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const angleError = (target, yaw) => Math.atan2(Math.sin(target - yaw), Math.cos(target - yaw));
const phaseEnds = { auto: 20, transition: 33, shift1: 58, shift2: 83, shift3: 108, shift4: 133, endgame: 163 };
const phaseStarts = { auto: 0, transition: 20, shift1: 33, shift2: 58, shift3: 83, shift4: 108, endgame: 133 };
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

/**
 * An opening with `delay` seconds more at home before its second AUTO trip: the pose it holds before driving out is
 * repeated, and the opening keeps its length (its last seconds, parked at home, are dropped).
 */
export function delayedTrip(opening, hz, delay) {
  const extra = Math.round((delay ?? 0) * hz);
  if (extra <= 0) return opening;
  // The trip starts at the first sample after 8 s that moves out from home.
  const start = opening.findIndex((pose, i) => i >= 8 * hz && i > 0 && pose[0] > opening[i - 1][0] + .10);
  if (start < 1 || start >= phaseEnds.auto * hz) return opening;
  const hold = Array.from({ length: extra }, () => opening[start - 1]);
  return [...opening.slice(0, start), ...hold, ...opening.slice(start)].slice(0, opening.length);
}

export class ExpertCycles {
  constructor({ speed = 14.1 * .3048, route = episode, params = defaultParams(), policy = null, driver = null, demo = null } = {}) {
    this.params = validateParams(params);
    this.speed = this.params.speed_mps ?? speed;
    // learned_driver: the live runner's switch for the saved driver (frsim-driver.py), played greedily.
    if (!driver && this.params.learned_driver) {
      driver = new DriverPolicy(JSON.parse(readFileSync(new URL('./frsim-driver-policy.json', import.meta.url), 'utf8')));
    }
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
    // ai_auto: the seeing AI plays AUTO from the first frame, on the route's FUEL map.
    this.autoPilot = null;
    if (this.params.ai_auto) {
      // Its own FUEL map: the route keeps observing too, and one map observed twice a frame would double count.
      this.autoPilot = new AdaptiveCycles(this.speed,
        { weights: learnedBrain(this.params.ai_auto_load_count ? { load_count: 1 } : {}) });
    }
    // --option-policy (frsim-ppo.py --base route): every DECIDE_S a learned policy keeps the route or lets the
    // seeing AI drive until the next decision. The AI observes every frame, so it can take over at any time.
    this.selector = policy;
    this.pilot = policy || this.params.ai_dark ? new AdaptiveCycles(this.speed, { weights: learnedBrain() }) : null;
    this.darkFrames = 0;
    // fuel_world: the FUEL world model (frsim-fuel-world.mjs): predicted from the rules, corrected by the camera.
    // auto_cycles plans on the world model too; only fuel_world hands its points to the other decisions.
    this.world = this.params.fuel_world || this.params.auto_cycles || driver || demo ? new FuelWorld() : null;
    // --driver-policy (frsim-driver.py): the learned driver plays the whole match in place of the route.
    // --record-demo: the route plays and each decision's observation is recorded for the driver to copy.
    this.driver = driver;
    this.demo = demo;
    this.driverAction = null;
    this.driverFine = null;       // the same choice between its steps, when it is played rather than sampled
    this.nextDriverDecision = -Infinity;
    this.unstick = new Unstick();
    this.routeShaped = null;
    this.intakeHistory = [];
    this.scoreHistory = [];
    this.pilotState = null;
    this.option = 'route';
    this.nextDecision = -Infinity;
    this.scoreLog = [];
    // route_retime: route time = match time + retimeShift, within the period the shift was set in.
    this.retimeShift = 0;
    this.retimePhase = null;
    this.nextRetime = -Infinity;
    this.routeFrame = null;
    this.retimes = 0;
  }

  /** The route's clock: the match clock, plus the shift a re-timing set in this period (route_retime). */
  routeTime(input, t = this.matchTime(input)) {
    if (t === null || !this.params.route_retime) return t;
    if (this.retimePhase !== input.phase) {
      this.retimeShift = 0;
      this.retimePhase = input.phase;
    }
    if (!this.retimeShift) return t;
    return clamp(t + this.retimeShift, phaseStarts[input.phase], phaseEnds[input.phase]);
  }

  /**
   * Move the route's clock to the route point the robot can reach soonest, within retime_window_s of the
   * route's clock and inside this period. Each second off the match clock costs retime_desync seconds.
   */
  retime(robot, input, t) {
    const tau = this.routeTime(input, t);
    const { x, z } = robot.pos;
    const nav = fieldNavigation(input.trench_open);
    const pace = .86 * this.speed, desync = this.params.retime_desync, window = this.params.retime_window_s;
    const from = Math.max(phaseStarts[input.phase], tau - window), to = Math.min(phaseEnds[input.phase] - .05, tau + window);
    const candidates = [];
    for (let at = from; at <= to; at += .1) {
      const pose = this.poseAt(at);
      if (!nav.free(pose.x, pose.z)) continue;
      candidates.push({ at, pose, cost: Math.hypot(pose.x - x, pose.z - z) / pace + desync * Math.abs(at - t) });
    }
    candidates.sort((a, b) => a.cost - b.cost);
    let best = null;
    for (const candidate of candidates.slice(0, 6)) {
      const cost = nav.distance(x, z, candidate.pose.x, candidate.pose.z) / pace + desync * Math.abs(candidate.at - t);
      if (!best || cost < best.cost) best = { ...candidate, cost };
    }
    if (!best) return null;
    this.retimeShift = best.at - t;
    this.retimePhase = input.phase;
    this.retimes += 1;
    return best;
  }

  observe(input) {
    const autoLeft = input.phase === 'auto' && Number.isFinite(input.clock_s) ? input.clock_s : null;
    const autoOver = autoLeft !== null && 20 - autoLeft >= this.params.ai_auto_until_s;
    if (this.autoPilot && input.phase === 'auto' && !this.adaptivePilot && !this.autoDone && !autoOver) {
      this.adaptivePilot = this.autoPilot;
      this.adaptivePhase = 'auto';
    }
    if (this.adaptivePhase !== input.phase || (this.adaptivePilot && this.adaptivePilot === this.autoPilot && autoOver)) {
      // The route takes over from wherever the AI left the robot.
      if (this.adaptivePilot && this.adaptivePilot === this.autoPilot) {
        this.startedOnRoute ??= true;
        this.autoDone = true;
      }
      this.adaptivePilot = null;
    }
    if (this.adaptivePilot && this.adaptivePilot === this.autoPilot) {
      // Keep the route's hopper, TRENCH and FUEL estimates current so it can take over at any frame.
      this.routeState = this.routeObserve(input);
      return this.adaptivePilot.observe(input);
    }
    if (this.adaptivePilot) return this.adaptivePilot.observe(input);
    return this.routeObserve(input);
  }

  routeObserve(input) {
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
    if (this.world) {
      this.world.observe(state, this.guard.previous);
      const used = this.params.fuel_world
        && (!this.params.world_dark_only || input.phase === 'shift1' || input.phase === 'shift3');
      this.worldPoints = used ? this.world.points() : null;
      if (this.live) this.live.worldPoints = this.worldPoints;
    }
    if (this.pilot) this.pilotState = this.pilot.observe(input);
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

  /** ai_dark: whether the seeing AI drives now, from ai_dark_from_s into a dark shift to ai_dark_until_s before it ends. */
  darkWindow(input) {
    if (!this.params.ai_dark || (input.phase !== 'shift1' && input.phase !== 'shift3')) return false;
    const t = this.matchTime(input);
    return t !== null && t >= phaseStarts[input.phase] + this.params.ai_dark_from_s
      && t < phaseEnds[input.phase] - this.params.ai_dark_until_s;
  }

  command(robot, model, input) {
    if (!this.adaptivePilot && this.pilotState && this.darkWindow(input)) {
      const control = this.pilot.command(robot, model, this.pilotState);
      control.reasons = ['ai_dark', ...(control.reasons ?? [])];
      this.guard.previous = control.executed;
      this.darkFrames += 1;
      return control;
    }
    if (this.selector && !this.adaptivePilot && this.chooseOption(robot, input) === 'ai' && this.pilotState) {
      // The route still decides how the robot started: if it only looked after an AI stretch at the start of
      // AUTO, it found the robot off its start and gave up on itself for the match (expert_start_mismatch).
      this.detectStart(robot, input, this.matchTime(input));
      const control = this.pilot.command(robot, model, this.pilotState);
      this.guard.previous = control.executed;
      return control;
    }
    const chosen = this.chooseControl(robot, model, input);
    let control = this.params.smooth_crossings ? this.steady(robot, input, chosen) : chosen;
    if (this.edges) control = this.edges.apply(robot, input, control, this.matchTime(input));
    // Last, so whichever part of the controller drove, the shooter stays spun up while a shot can't be wasted.
    const out = this.trigger ? this.trigger.apply(robot, input, control) : control;
    if (this.pilot && out?.executed) this.pilot.previous = out.executed;
    return out;
  }

  /** The policy's choice for the next DECIDE_S: 'route' or 'ai'. Records each decision for frsim-ppo.py. */
  chooseOption(robot, input) {
    const now = input.capture_s;
    if (input.scores.blue != null && this.scoreLog.at(-1)?.[1] !== input.scores.blue) this.scoreLog.push([now, input.scores.blue]);
    while (this.scoreLog.length > 2 && this.scoreLog[1][0] <= now - 10) this.scoreLog.shift();
    if (now < this.nextDecision) return this.option;
    this.nextDecision = now + DECIDE_S;
    const t = this.matchTime(input);
    const tau = this.routeTime(input, t);
    const target = tau !== null ? this.poseAt(tau) : null;
    const fuel = this.live?.fuel.points ?? input.fuel ?? [];
    const line = Field.allianceLineX(BLUE);
    const recent = this.scoreLog.filter(([at]) => at <= now - 3).pop();
    const fill = input.observed_hopper_fill;
    const obs = routeObservation({
      phase: input.phase, active: input.hub_lights?.blue === true, inside: input.inside_blue_zone === true,
      left: t !== null && Object.hasOwn(phaseEnds, input.phase) ? phaseEnds[input.phase] - t : 0, clock: t,
      x: robot.pos.x, z: robot.pos.z, yaw: Number.isFinite(input.yaw_rad) ? robot.yaw : 0,
      fill: fill ?? 0, empty: fill != null && fill < .15 && !input.high_hopper_fuel,
      homeFuel: fuel.filter(([x]) => x < line).length, fieldFuel: fuel.filter(([x]) => x >= line && x <= -line).length,
      wallFuel: fuel.filter(([x]) => x < -HALF_L + 1.05).length,
      gap: target ? Math.hypot(target.x - robot.pos.x, target.z - robot.pos.z) : 0,
      targetX: target?.x ?? 0, targetZ: target?.z ?? 0,
      rate: recent && input.scores.blue != null ? (input.scores.blue - recent[1]) / 3 : 0,
      sinceScore: this.scoreLog.length ? now - this.scoreLog.at(-1)[0] : 10, previous: this.option,
    });
    const valid = [true, Boolean(this.pilotState)];
    const { action, logp, value } = this.selector.choose(obs, valid);
    this.selector.steps.push({ t: +now.toFixed(3), obs: obs.map(v => +v.toFixed(4)), valid: valid.map(Number), action,
      logp: +logp.toFixed(5), value: +value.toFixed(4), score: input.scores.blue ?? null });
    this.option = ROUTE_OPTIONS[action];
    // Handing over for half a second only disrupts both; the AI pays when it holds a stretch (a load, a trip).
    if (this.option === 'ai') this.nextDecision = now + AI_HOLD_S;
    return this.option;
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

  /** The learned driver's observation (frsim-driver.mjs): only what the live robot has, with the FUEL world model. */
  /** What the driver sees. as: { phase, t } to show it in place of the real ones (LateShift). */
  driverObs(robot, input, as = null) {
    const now = input.capture_s;
    this.intakeHistory.push([now, this.world.counts.intaken]);
    while (this.intakeHistory.length > 1 && this.intakeHistory[0][0] < now - 2) this.intakeHistory.shift();
    if (input.scores?.blue != null) this.scoreHistory.push([now, input.scores.blue]);
    while (this.scoreHistory.length > 1 && this.scoreHistory[0][0] < now - 3) this.scoreHistory.shift();
    const [vx, vz] = input.velocity_mps ?? [0, 0];
    return driverObservation({
      phase: as?.phase ?? input.phase, t: as?.t ?? this.matchTime(input), lights: as ? { blue: true, red: false } : input.hub_lights,
      x: robot.pos.x, z: robot.pos.z, yaw: Number.isFinite(input.yaw_rad) ? robot.yaw : 0, vx, vz,
      inside: input.inside_blue_zone === true, trenchOpen: input.trench_open === true,
      // high: never, as in all of the driver's training; live, it came on in 10-41% of frames and meant nothing to it.
      fill: input.observed_hopper_fill ?? input.hopper_fill, high: false,
      intakeRecent: this.world.counts.intaken - this.intakeHistory[0][1],
      scoreRecent: this.scoreHistory.length ? this.scoreHistory.at(-1)[1] - this.scoreHistory[0][1] : 0,
      world: this.world,
    });
  }

  /** A held driver choice as this frame's sticks, through the same clearance, intake and shot rules as the route. */
  driverSticks(robot, input, action) {
    const away = this.unstick.update(robot.pos, input.capture_s, action,
      { yaw: robot.yaw, lit: input.hub_lights?.blue === true, score: input.scores?.blue });
    if (away) action = [...away, 0];      // (firing while it stands would hold its heading)
    const fine = away ? null : this.driverFine;
    const command = alongTower(robot, input, alongTrench(robot, input,
      driverCommand(robot, input, action, this.speed, this.guard.previous?.omega, fine)));
    let ctl = keyboardCommand(robot, command, input, { analog: true, keyboardTurnRate: gamepadTurnRate,
      scoreTiming: this.guard.solo.scoreTiming(robot, input), routeClear: Boolean(away) || clearAhead(robot, input, command) });
    // Time enough to fill up again before the light: a load aboard is room it can't collect into (dark_pass_fill).
    const left = phaseEnds[input.phase] - this.matchTime(input), full = this.params.dark_pass_fill;
    const unload = full > 0 && left > 8 && (input.observed_hopper_fill ?? input.hopper_fill ?? 0) >= full;
    if ((action[3] === 1 || unload) && passClear(robot, input, ctl.executed)) {
      ctl.keys.push('space');
      ctl.executed.pass = true;
    }
    ctl.reasons.unshift('driver', ...(away ? ['driver_unstick'] : []));
    ctl.solo_plan = { kind: 'driver', target: { x: robot.pos.x + command.vx, z: robot.pos.z + command.vz }, action };
    if (this.live) ctl = this.live.shape(robot, input, ctl);
    // While it shoots at home the sticks glide to each new choice, as a thumb does (glide_s).
    if (this.params.glide_s > 0 && !away && ctl.executed.shoot && input.inside_blue_zone === true) {
      ctl.executed = { ...ctl.executed, glide_s: this.params.glide_s };
    }
    this.guard.previous = ctl.executed;
    return gamepadControl(ctl, input, robot, this.speed, { exact: true });
  }

  /**
   * The driver's first move of AUTO or of the transition, held through the 3 s before it as the players hold theirs: all
   * of them are moving 0.07 s into AUTO. Ours waited for the HUD to say it had begun and moved 0.3-0.7 s in, and again
   * 0.4-1.2 s into TELEOP, often with a full hopper (three replays of 2026-12-17). input is the frame with the coming
   * period's phase, clock and lights. The robot can't move yet, so nothing here is remembered.
   */
  holdStart(robot, input) {
    const { x, z } = robot.pos, auto = input.phase === 'auto';
    input = { ...input, frame_age_ms: 0, trench_open: auto || this.steadyOpen === true };
    const obs = driverObservation({ phase: input.phase, t: auto ? 0 : 23, lights: input.hub_lights, x, z,
      yaw: Number.isFinite(input.yaw_rad) ? robot.yaw : 0, vx: 0, vz: 0, inside: input.inside_blue_zone === true,
      trenchOpen: input.trench_open, fill: input.hopper_fill, high: false, intakeRecent: 0, scoreRecent: 0, world: this.world });
    const { action, fine } = this.driver.choose(obs, null, { greedy: true });
    if (auto) this.steadyOpen = true;     // it starts with its hopper down, under the TRENCH
    const command = alongTrench(robot, input, { ...driverCommand(robot, input, action, this.speed, 0, fine), omega: 0 });
    if (auto) command.shoot = false;
    const ctl = keyboardCommand(robot, command, input, { analog: true, keyboardTurnRate: gamepadTurnRate,
      routeClear: clearAhead(robot, input, command) });
    ctl.reasons.unshift('driver', 'held_start');
    ctl.solo_plan = { kind: 'driver', target: { x: x + command.vx, z: z + command.vz }, action };
    return gamepadControl(ctl, input, robot, this.speed, { exact: true });
  }

  /**
   * The learned driver and its lessons. While recording (--record-demo), or for --driver-policy route, the route
   * answers every frame, whoever drives: its command is the answer the driver is to learn for that state.
   */
  learnedControl(robot, model, input) {
    const now = input.capture_s, t = this.matchTime(input);
    let route = null, answer = null;
    if (this.demo || this.driver.fromRoute) {
      // The route's answer must not move the live shaping's memory on: only the command that is sent does.
      const live = this.live, kept = live && { lastFrame: live.lastFrame, lastTurn: live.lastTurn, intakeOn: live.intakeOn,
        releaseUntil: live.releaseUntil };
      const previous = this.guard.previous;
      route = this.routeControl(robot, model, input);
      answer = actionFor(route, robot.yaw, this.speed);
      this.routeShaped = live && { lastFrame: live.lastFrame, lastTurn: live.lastTurn, intakeOn: live.intakeOn, releaseUntil: live.releaseUntil };
      if (live) Object.assign(live, kept);
      this.guard.previous = previous;
    }
    const knock = this.demo?.knockAt(t, now) ?? null;
    const drives = !knock && this.driver && (!this.demo || this.demo.driverDrives(t, now));
    const decide = now >= this.nextDriverDecision - .04 || (drives && !this.driverAction);
    if (decide) {
      this.nextDriverDecision = now + DRIVER_DECIDE_S;
      const obs = this.driverObs(robot, input);
      const step = { t: +now.toFixed(3), match_t: t, obs: obs.map(v => +v.toFixed(4)), score: input.scores?.blue ?? null };
      if (this.driver) {
        const { action, logp, value, fine = null } = this.driver.choose(obs, answer);
        // Exploring, some turns go to a pile instead (frsim-practice.mjs SeekTurns); whether to fire stays the driver's.
        const seek = this.driver.seek?.choose(this.world, { x: robot.pos.x, z: robot.pos.z, fill: input.bounded_fill
          ?? input.observed_hopper_fill ?? 0, t, now, seen: as => this.driverObs(robot, input, as) }, this.speed) ?? null;
        this.driverAction = seek ? [...seek, action[3]] : action;
        this.driverFine = seek ? null : fine;
        if (!this.demo) this.driver.steps.push({ ...step, action: this.driverAction, logp: +logp.toFixed(5),
          value: +value.toFixed(4), ...(seek ? { by: 'seek' } : {}) });
      }
      if (this.demo && t !== null) this.demo.decisions.push({ ...step, action: answer, by: knock ? 'knock' : drives ? 'driver' : 'route' });
    }
    if (knock) {
      const ctl = keyboardCommand(robot, { vx: knock.vx, vz: knock.vz, omega: 0, intake: true, shoot: false, pass: false,
        outtake: false }, input, { analog: true, keyboardTurnRate: gamepadTurnRate });
      ctl.reasons.unshift('demo_knock');
      this.guard.previous = ctl.executed;
      return gamepadControl(ctl, input, robot, this.speed);
    }
    if (drives) return this.driverSticks(robot, input, this.driverAction);
    if (this.live) Object.assign(this.live, this.routeShaped);
    this.guard.previous = route.executed;
    return route;
  }

  chooseControl(robot, model, input) {
    return this.driver || this.demo ? this.learnedControl(robot, model, input) : this.routeControl(robot, model, input);
  }

  routeControl(robot, model, input) {
    if (this.adaptivePilot) {
      // ai_auto: the route still decides how it started, so it takes over on the right opening.
      if (this.adaptivePilot === this.autoPilot && this.routeState) this.detectStart(robot, this.routeState, this.matchTime(this.routeState));
      const control = this.adaptivePilot.command(robot, model, input);
      // The route's load estimate needs the actions actually sent while a pilot drives.
      if (this.adaptivePilot === this.autoPilot && control?.executed) this.guard.previous = control.executed;
      return control;
    }
    let control = this.routeCommand(robot, model, input);
    if (this.decisions && this.startedOnRoute) {
      const plan = this.decisions.update(robot, input, this.worldPoints ?? this.live?.fuel.points ?? input.fuel, control,
        { t: this.matchTime(input), poseAt: this.poseAt, world: this.world });
      if (plan) {
        const harvest = plan.kind === 'dark_harvest';
        let ctl = keyboardCommand(robot, plan.command, input, { analog: true, keyboardTurnRate: gamepadTurnRate,
          keepHome: ['zone_sweep', 'full_volley', 'play_sweep', 'play_volley', 'auto_cycle_volley'].includes(plan.kind),
          feed: harvest && plan.command.pass, centerPass: harvest && this.params.center_pass });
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
          keyboardTurnRate: gamepadTurnRate, routeClear: plan.reuseMotion, centerPass: this.params.center_pass });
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

  /**
   * In the first seconds of AUTO, decide whether the robot started on the route, and from which TRENCH: a start
   * in the opposite TRENCH switches to the route's alternate opening (and its own end of AUTO).
   */
  detectStart(robot, input, t) {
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
          const opening = delayedTrip(alternate, this.route.samples_per_second, this.params.alt_trip_delay_s);
          this.route = { ...this.route, pose_x_z_yaw: [...opening, ...this.route.pose_x_z_yaw.slice(opening.length)] };
        }
      }
    }
  }

  routeCommand(robot, model, input) {
    const t = this.matchTime(input);
    const { x, z } = robot.pos;
    this.detectStart(robot, input, t);
    const routePose = this.refillPose(input, t);
    const fuelView = this.live && input.phase === 'endgame' ? { ...input, fuel: this.worldPoints ?? this.live.fuel.points } : input;
    const expertPose = this.adaptiveRefill?.pose(fuelView, t, routePose) ?? routePose;
    let tau = this.routeTime(input, t);
    let target = this.startedOnRoute && t !== null ? expertPose(tau) : null;
    let gap = target ? Math.hypot(target.x - x, target.z - z) : Infinity;
    // route_retime: when the route takes back over, or the robot is far off it, follow on from its nearest point.
    const now = input.capture_s;
    const away = this.routeFrame !== null && now - this.routeFrame > .90;
    this.routeFrame = now;
    let retimed = false;
    if (this.params.route_retime && target && input.phase !== 'endgame' && now >= this.nextRetime
        && (away || gap > this.params.rejoin_gap_m)) {
      this.nextRetime = now + .50;
      if (this.retime(robot, input, t)) {
        retimed = true;
        tau = this.routeTime(input, t);
        target = expertPose(tau);
        gap = Math.hypot(target.x - x, target.z - z);
      }
    }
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
    const followAt = shift !== 0 ? clamp(tau + shift, 0, phaseEnds[input.phase]) : tau;
    const behind = expertPose(followAt - .13), ahead = expertPose(followAt + .20);
    const active = input.hub_lights.blue === true, inside = input.inside_blue_zone === true;
    const shootTiming = this.guard.solo.scoreTiming(robot, input);
    // FUEL already in the feed path can leave after the score trigger is released.
    const nearAutoExit = input.phase === 'auto' && t >= 18
      && x + .35 * Math.max(0, input.velocity_mps?.[0] ?? 0) > Field.allianceLineX(BLUE) + .32;
    const pauseScoring = this.route.scoring_pauses_s?.some(([from, to]) => tau >= from && tau <= to);
    const shoot = inside && !nearAutoExit && !pauseScoring && (active || shootTiming !== null);
    const fill = input.observed_hopper_fill ?? input.hopper_fill ?? .28;
    const settle = this.route.settled_volley_s?.some(([from, to]) => tau >= from && tau <= to);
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
          const at = expertPose(tau + Math.min(Math.max(0, phaseEnds[input.phase] - tau - .08), lead));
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
    const feedTime = feedWindow && !besideTrench && tau >= feedWindow[0] - .55 && tau <= feedWindow[1] + .45;
    let safeDemonstration = true;
    if (this.route.guarded_feed_phases?.includes(input.phase)) {
      const [driveX, driveZ] = input.velocity_mps ?? [0, 0];
      const predictedX = x + .50 * Math.min(vx, driveX, 0);
      const predictedZ = z + .46 * (Math.abs(vz) > Math.abs(driveZ) ? vz : driveZ);
      safeDemonstration = predictedX > blueBumperEdge(input.yaw_rad) + .54 && z * predictedZ > 0
        && feedLane(x, z) && feedLane(predictedX, predictedZ) && Math.abs(omega) < 3.6;
    }
    const guardedWindow = this.route.guarded_feed_windows_s?.[input.phase];
    if (guardedWindow && tau > guardedWindow[0] && tau < guardedWindow[1]) {
      const [driveX, driveZ] = input.velocity_mps ?? [0, 0];
      const predictedX = x + .37 * Math.min(vx, driveX, 0);
      const predictedZ = z + .37 * (Math.abs(vz) > Math.abs(driveZ) ? vz : driveZ);
      safeDemonstration &&= Math.min(Math.abs(z), Math.abs(predictedZ)) >= guardedWindow[2]
        && z * predictedZ > 0 && predictedX > blueBumperEdge(input.yaw_rad) + .47;
    }
    // dark_pass: out in a dark shift, pass whenever the lob is safe, not only inside the recorded match's feed
    // windows; stop pass_pack_s before the light so the hopper fills for it. The game holds a pass that would
    // not land, so a held trigger costs nothing.
    const toLight = (input.phase === 'shift1' || input.phase === 'shift3') && t !== null ? phaseEnds[input.phase] - t : null;
    let darkPass = false;
    const passFill = input.bounded_fill ?? input.observed_hopper_fill;
    const keepsLoad = !(Number.isFinite(passFill) && passFill < this.params.pass_min_fill);
    if (this.params.dark_pass && toLight !== null && toLight > this.params.pass_pack_s && !trench && keepsLoad
        && input.inside_blue_zone === false && input.hub_lights.blue === false && input.hub_lights.red === true) {
      const [driveX, driveZ] = input.velocity_mps ?? [0, 0];
      const predictedX = x + .42 * Math.min(vx, driveX, 0);
      const predictedZ = z + .42 * (Math.abs(vz) > Math.abs(driveZ) ? vz : driveZ);
      const center = this.params.center_pass;
      darkPass = predictedX > blueBumperEdge(input.yaw_rad) + .50 && z * predictedZ > 0
        && feedLane(x, z, center) && feedLane(predictedX, predictedZ, center) && Math.abs(omega) < 3.6;
    }
    const demonstratedPass = (gap < 1.35 && !trench && input.inside_blue_zone === false && input.hub_lights.blue === false
      && input.hub_lights.red === true && feedTime && safeDemonstration) || darkPass;
    const intake = !trench;
    const plan = { kind: rejoin ? 'expert_rejoin' : 'expert_cycle', target, reference_time_s: tau, route_error_m: gap,
      ...(this.params.route_retime ? { route_shift_s: +this.retimeShift.toFixed(2), retimes: this.retimes } : {}),
      command: { vx, vz, omega, intake, shoot, pass: rejoin && !!feedTime && !demonstratedPass && input.inside_blue_zone === false,
        outtake: false } };
    const future = expertPose(tau + .24);
    const px = x + .24 * vx, pz = z + .24 * vz;
    // A verified replay route can pass closer to the wall or tower than the
    // generic grid. Use that clearance only while tracking the same path.
    const planned = this.route.planned_spans_s?.some(([from, to]) => tau >= from && tau <= to);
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
    if (retimed) ctl.reasons.push('expert_retime');
    return gamepadControl({ ...ctl, solo_plan: plan }, input, robot, this.speed);
  }
}

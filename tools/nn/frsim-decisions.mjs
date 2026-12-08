// Live decisions on top of the 4414 expert route.
//
// The route replays where the expert's robot was at each moment of its match. That is a strong
// backbone (when to leave, which lanes to use, when to come home), but it is blind to this
// match's FUEL: during lit windows it sweeps the parts of the alliance zone where the expert's
// FUEL happened to be, and it comes home on the expert's schedule however full the hopper is.
//
// Each decision here overrides the route only while it clearly beats it, then hands back:
//   zone sweep   In a lit window inside the zone, drive through the densest FUEL the camera
//                sees (or remembers) instead of the replayed path, intaking and shooting.
//   full return  Outside the zone in a lit window with a full hopper, come home over the
//                nearer BUMP now, empty the hopper, then rejoin the route.
//   field play   Decision-led lit windows. Every 0.3 s the robot compares what the camera sees
//                with what the route is about to do, and takes over only when it clearly does
//                better: sweep a reachable pile holding more FUEL than the route will pass,
//                make a short trip over the line to the HUB outflow when the hopper is empty and
//                the route has nothing ahead, bring a full hopper home from a trip, and empty
//                the hopper before the route sets off. The route's long trips to the middle of
//                the field (50-75 FUEL each) and its wall sweeps through its own stockpile are
//                hard to beat, so it keeps those. AUTO, the transition and dark shifts stay on it.
// All are off by default, so the champion is unchanged until a challenger proves them live.
import { BLUE } from '../../js/constants.js';
import { Field } from '../../js/field.js';
import { underTrench } from '../../js/nav.js';
import { fieldNavigation } from './frsim-controls.mjs';
import { homeSpot } from './frsim-recirc.mjs';
import { intakeReaches, scoringWindow, sweepCandidates } from './frsim-solo-planner.mjs';

const line = Field.allianceLineX(BLUE);
const hubX = Field.hubCenter(BLUE).x;
const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
const angleError = (a, b) => Math.atan2(Math.sin(a - b), Math.cos(a - b));
const distance = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
const idle = { vx: 0, vz: 0, omega: 0, intake: false, shoot: false, pass: false, outtake: false };
const zonePhases = new Set(['transition', 'shift2', 'shift4', 'endgame']);
// Field play follows the HUB lights, so it also covers a match where blue is lit in shifts 1 and 3.
// The transition stays on the route: its timing sets up the route's whole first dark shift.
const playPhases = new Set(['shift1', 'shift2', 'shift3', 'shift4', 'endgame']);
const EMPTY_RATE = .15;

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

/** Seconds left in the current lit scoring window, or null while the HUB is dark. */
export function litSecondsLeft(input) {
  const window = scoringWindow(input);
  return window && window.open === 0 && input.hub_lights?.blue === true
    ? window.close - (input.clock_age_s ?? 0) : null;
}

/**
 * Decision-led play for lit windows. One task at a time:
 *   sweep   drive through a pile inside the zone, intaking and shooting
 *   trip    leave the zone for a pile past the line (mostly HUB outflow) with an empty hopper
 *   return  bring the load home over the nearer BUMP
 *   volley  stand inside the zone and empty the hopper when nothing nearby is worth a sweep
 * It returns null, and the route drives, while the route is on one of its collection trips and
 * whenever nothing in view is worth doing.
 */
export class FieldPlay {
  constructor(params, speed) {
    this.params = params;
    this.speed = speed;
    this.task = null;
    this.nextLook = -Infinity;
    this.emptySince = null;
    this.fill = null;
    this.fillAt = -Infinity;
    // Spots swept recently. A sweep that found less than the camera promised must not pull the
    // robot straight back: that is how it ends up shuttling between two empty corners.
    this.swept = [];
    this.counts = { sweep: 0, trip: 0, return: 0, volley: 0, handback: 0 };
  }

  readFill(input, now) {
    const raw = input.observed_hopper_fill ?? input.hopper_fill;
    const age = now - this.fillAt;
    // Shooting empties at most ~0.15 of the hopper per second. A reading that falls faster than
    // that is a hidden hopper, not an empty one: trust the last reading, drained at that rate.
    const drained = this.fill == null ? null : Math.max(0, this.fill - EMPTY_RATE * age);
    if (Number.isFinite(raw)) {
      if (drained == null || age > 3 || raw >= drained - .05) {
        this.fill = raw;
        this.fillAt = now;
        return raw;
      }
      return drained;
    }
    // The reading also drops out for a frame or two at a time.
    return age <= 1.5 ? drained : null;
  }

  update(robot, input, fuel, left, route = null, timeline = null) {
    const p = this.params;
    const now = input.capture_s;
    if (!p.field_play || left == null || !playPhases.has(input.phase)) return this.drop();
    // Shift 4 runs straight into the lit End Game; every other lit window is followed by a dark one,
    // and the route needs the robot back in time to start its collection run.
    const darkNext = input.phase !== 'shift4' && input.phase !== 'endgame';
    if (darkNext && left < p.play_handback_s) {
      if (this.task) this.counts.handback++;
      return this.drop();
    }
    const fill = this.readFill(input, now);
    const known = Number.isFinite(fill);
    const empty = known && fill < .10;
    this.emptySince = empty ? this.emptySince ?? now : null;
    this.swept = this.swept.filter(spot => now - spot.at < 8);
    const outlook = routeOutlook(timeline, fuel, p.play_horizon_s);
    const target = route?.solo_plan?.target;
    const state = {
      now, left, fill, inside: input.inside_blue_zone === true && robot.pos.x < line - .25,
      // An unread hopper is treated as loaded: shooting an empty hopper costs nothing.
      loaded: known ? fill >= p.play_trip_fill : true,
      full: known && fill >= p.play_full_fill,
      // How long the route stays home from here, and whether it is out on a trip right now.
      leaveIn: outlook?.leaveIn ?? Infinity,
      routeOut: target != null && target.x > line - .20,
      // FUEL the route will drive through in the next few seconds anyway.
      ahead: outlook?.fuel ?? 0,
    };
    if (this.task && this.finished(this.task, robot, input, state)) {
      if (this.task.kind === 'sweep' || this.task.kind === 'trip') {
        this.swept.push({ x: this.task.target.x, z: this.task.target.z, at: now });
      }
      this.task = this.task.next ?? null;
      this.nextLook = now;
    }
    if (!this.task && now >= this.nextLook) {
      this.nextLook = now + .30;
      this.task = this.choose(robot, input, fuel, state);
      if (this.task) this.counts[this.task.kind]++;
    }
    return this.task ? this.drive(this.task, robot, input, state) : null;
  }

  drop() {
    this.task = null;
    return null;
  }

  finished(task, robot, input, state) {
    const { now, left, inside, full } = state;
    if (task.kind === 'return') return inside && robot.pos.x < line - .55;
    if (task.kind === 'volley') {
      return (this.emptySince != null && now - this.emptySince >= .5) || now > task.until;
    }
    const arrived = distance(robot.pos, task.target) < .35;
    if (task.kind === 'sweep') return arrived || now > task.until;
    // A trip turns into a return when the hopper is full, time is short, or the pile is swept.
    const back = distance(robot.pos, homeSpot(robot)) / (.75 * this.speed);
    if (full || arrived || now > task.until || left <= back + 1.2) {
      task.next = { kind: 'return', target: homeSpot(robot), reason: full ? 'full' : arrived ? 'swept' : 'time' };
      this.counts.return++;
      return true;
    }
    return false;
  }

  choose(robot, input, fuel, state) {
    const p = this.params;
    const { now, inside, loaded, full, leaveIn, routeOut, ahead, fill } = state;
    if (!inside) {
      // Out on the route's trip: keep collecting until the hopper is full, then bring it home now.
      if (routeOut && !full) return null;
      return { kind: 'return', target: homeSpot(robot), reason: full ? 'full' : 'outside' };
    }
    // The route is about to set off on a collection trip: empty the hopper first, then let it go.
    if (leaveIn < 1.0) return loaded ? { kind: 'volley', target: { ...robot.pos }, until: now + 1.5 } : null;
    // The route lingers at home. Anything chosen here must beat it and be over before it leaves.
    // A sweep needs room in the hopper; a loaded robot does better emptying it on the route.
    const roomy = Number.isFinite(fill) && fill < .55;
    const sweep = roomy ? this.bestSweep(robot, input, fuel, leaveIn) : null;
    if (sweep && sweep.target.fuel >= ahead + p.play_margin) return sweep;
    if (!loaded && ahead < 3) return this.bestTrip(robot, input, fuel, state);
    return null;
  }

  fresh(candidate) {
    return !this.swept.some(spot => Math.hypot(spot.x - candidate.x, spot.z - candidate.z) < 1.0);
  }

  bestSweep(robot, input, fuel, leaveIn = Infinity) {
    const p = this.params;
    const nav = fieldNavigation(input.trench_open === true);
    let best = null;
    // Straight sweeps only: the FUEL is counted along the straight line, so a detour would miss it.
    for (const candidate of sweepCandidates(robot, { ...input, fuel }, nav, true, -7.70, line - .30, true,
      { maxRun: p.play_reach_m, backoff: true, reachable: intakeReaches })) {
      if (candidate.fuel < p.play_min_fuel || !this.fresh(candidate)) continue;
      const seconds = distance(robot.pos, candidate) / (.6 * p.play_sweep_speed) + .6;
      if (seconds + .5 > leaveIn) continue;
      const value = candidate.fuel / seconds;
      if (!best || value > best.value) {
        best = { kind: 'sweep', target: candidate, value, until: input.capture_s + clamp(seconds, .9, 4.5) };
      }
    }
    return best;
  }

  bestTrip(robot, input, fuel, { left, leaveIn }) {
    const p = this.params;
    let best = null;
    // Past the line, but short of the far side of our HUB, where the outflow lands.
    for (const candidate of sweepCandidates(robot, { ...input, fuel }, fieldNavigation(true), false, line + .25,
      hubX + p.play_reach_m, false, { maxRun: p.play_reach_m, reachable: intakeReaches })) {
      if (candidate.fuel < p.play_trip_min_fuel || !this.fresh(candidate)) continue;
      const outbound = distance(robot.pos, candidate) / (.80 * this.speed);
      const back = distance(candidate, homeSpot({ pos: candidate })) / (.75 * this.speed);
      // Out, back over the BUMP, and still time to shoot most of the load, all before the route leaves.
      if (outbound + back + 1.8 > Math.min(left, leaveIn)) continue;
      const value = candidate.fuel / (outbound + back + 1.1);
      if (!best || value > best.value) {
        best = { kind: 'trip', target: candidate, value, until: input.capture_s + outbound + 1.2 };
      }
    }
    return best;
  }

  drive(task, robot, input, { left, inside }) {
    const p = this.params;
    const plan = { kind: `play_${task.kind}`, target: task.target, seconds_left: left,
      expected_fuel: task.target.fuel ?? null, reason: task.reason ?? null };
    if (task.kind === 'volley') return { ...plan, command: { ...idle, intake: true, shoot: true } };
    if (task.kind === 'return') {
      // A loaded hopper can stand above the TRENCH arm, so the way home goes over a BUMP.
      return { ...plan, command: { ...idle, ...steer(robot, task.target, .92 * this.speed, input, fieldNavigation(false)),
        omega: face(robot, input, Math.PI), intake: true, shoot: inside } };
    }
    const near = distance(robot.pos, task.target.pickup ?? task.target) < (task.kind === 'trip' ? 1.1 : .9);
    const speed = task.kind === 'trip' ? (near ? 1.9 : .86 * this.speed)
      : near ? Math.min(p.play_sweep_speed, 1.6) : p.play_sweep_speed;
    const nav = fieldNavigation(task.kind === 'trip' || input.trench_open === true);
    return { ...plan, command: { ...idle, ...steer(robot, task.target, speed, input, nav),
      omega: face(robot, input, task.target.face), intake: true, shoot: inside } };
  }
}

/**
 * What the route is about to do: FUEL within intake reach of its next `horizon` seconds of poses,
 * and how long until it leaves the alliance zone.
 */
export function routeOutlook(route, fuel, horizon, reach = .55) {
  if (!route?.poseAt || !Number.isFinite(route.t)) return null;
  const taken = new Set();
  let leaveIn = Infinity;
  for (let dt = 0; dt <= Math.max(horizon, 8); dt += .25) {
    const pose = route.poseAt(route.t + dt);
    if (pose.x > line - .20) {
      leaveIn = dt;
      break;
    }
    if (dt > horizon) continue;
    fuel.forEach(([fx, fz], i) => {
      if (!taken.has(i) && Math.hypot(fx - pose.x, fz - pose.z) <= reach) taken.add(i);
    });
  }
  return { fuel: taken.size, leaveIn };
}

/** FUEL in a corridor ahead of a motion: what the route is about to collect anyway. */
export function fuelAlong(pos, fuel, vx, vz, range, width = .53) {
  const speed = Math.hypot(vx, vz);
  if (speed < .18) return 0;
  const ux = vx / speed, uz = vz / speed;
  let count = 0;
  for (const [x, z] of fuel) {
    const dx = x - pos.x, dz = z - pos.z;
    const along = dx * ux + dz * uz;
    if (along > .20 && along <= range && Math.abs(dx * uz - dz * ux) <= width) count++;
  }
  return count;
}

export class FieldDecisions {
  constructor(params, speed) {
    this.params = params;
    this.speed = speed;
    this.sweep = null;
    this.nextLook = -Infinity;
    this.home = null;
    this.cooldownUntil = -Infinity;
    this.counts = { zone_sweeps: 0, full_returns: 0 };
    this.play = params.field_play ? new FieldPlay(params, speed) : null;
  }

  enabled() {
    return this.params.zone_sweep || this.params.full_return || this.params.field_play;
  }

  /**
   * route: the route's own control for this frame (its solo_plan target and executed command).
   * timeline: { t, poseAt } so a decision can look at where the route goes next.
   */
  update(robot, input, fuel, route, timeline = null) {
    const fill = input.observed_hopper_fill ?? input.hopper_fill;
    const left = litSecondsLeft(input);
    return this.play?.update(robot, input, fuel, left, route, timeline)
      ?? this.fullReturn(robot, input, fill, left, route)
      ?? this.zoneSweep(robot, input, fuel, left, route, timeline);
  }

  zoneSweep(robot, input, fuel, left, route, timeline) {
    const p = this.params;
    const now = input.capture_s;
    const inside = input.inside_blue_zone === true && robot.pos.x < line - .25;
    const target = route?.solo_plan?.target;
    const routeHome = target != null && target.x < line - .20;
    if (!p.zone_sweep || left == null || left < 1.0 || !inside || !zonePhases.has(input.phase)
        || (!routeHome && !p.zone_hold)) {
      this.sweep = null;
      return null;
    }
    if (this.sweep && (now > this.sweep.until || distance(robot.pos, this.sweep) < .35)) {
      this.sweep = null;
      // Look again at once: chaining sweeps is how the zone gets cleaned up.
      this.nextLook = now;
    }
    if (!this.sweep && now >= this.nextLook) {
      this.nextLook = now + .30;
      const nav = fieldNavigation(input.trench_open === true);
      const options = { maxRun: p.zone_reach_m, backoff: true };
      const best = sweepCandidates(robot, { ...input, fuel }, nav, true, -7.70, line - .30, false, options)[0];
      const outlook = routeOutlook(timeline, fuel, p.zone_horizon_s);
      const executed = route?.executed ?? idle;
      const ahead = outlook?.fuel ?? fuelAlong(robot.pos, fuel, executed.vx, executed.vz, p.zone_reach_m);
      const run = best ? distance(robot.pos, best) : Infinity;
      const duration = run / (.6 * p.zone_speed) + .5;
      // Leaving the route for the zone only pays when the route is not about to collect as much,
      // and when the sweep ends early enough to be back on the route before it leaves the zone.
      const needed = Math.max(p.zone_min_fuel, ahead + p.zone_margin);
      const fits = p.zone_hold || (outlook?.leaveIn ?? Infinity) >= duration + 1.5;
      if (best && best.fuel >= needed && fits) {
        this.sweep = { ...best, until: now + clamp(duration, .9, 3.4), ahead };
        this.counts.zone_sweeps++;
      }
    }
    const sweep = this.sweep;
    if (!sweep) return null;
    const near = distance(robot.pos, sweep.pickup ?? sweep) < .9;
    const speed = near ? Math.min(p.zone_speed, 1.6) : p.zone_speed;
    // Keep shooting like the route does: the hopper reading is often hidden, and a lit HUB inside
    // the zone is exactly when the load should be going out.
    return { kind: 'zone_sweep', target: sweep, expected_fuel: sweep.fuel, route_fuel_ahead: sweep.ahead,
      command: { ...idle, ...steer(robot, sweep, speed, input, fieldNavigation(input.trench_open === true)),
        omega: face(robot, input, sweep.face), intake: true, shoot: true } };
  }

  fullReturn(robot, input, fill, left, route) {
    const p = this.params;
    const now = input.capture_s;
    if (!p.full_return) return null;
    const { x, z } = robot.pos;
    // Live, the HUD's high-hopper flag reads true at 14-43% full, so the fill reading decides.
    const full = Number.isFinite(fill) ? fill >= p.full_fill : input.high_hopper_fuel === true;
    if (this.home) {
      const trip = this.home;
      if (left == null || now > trip.until) return this.endReturn(now);
      const home = input.inside_blue_zone === true && x < line - .55;
      if (trip.mode === 'return' && home) {
        trip.mode = 'volley';
        trip.volleyFrom = now;
        trip.emptySince = null;
      }
      if (trip.mode === 'volley') {
        const empty = Number.isFinite(fill) && fill < .12 && input.high_hopper_fuel !== true;
        trip.emptySince = empty ? trip.emptySince ?? now : null;
        if ((trip.emptySince != null && now - trip.emptySince >= .5) || now - trip.volleyFrom > 4.5) {
          return this.endReturn(now);
        }
        return { kind: 'full_volley', target: robot.pos, command: { ...idle, shoot: true } };
      }
      return { kind: 'full_return', target: trip.spot, seconds_left: left,
        command: { ...idle, ...steer(robot, trip.spot, .92 * this.speed, input, fieldNavigation(false)),
          omega: face(robot, input, Math.PI), intake: true, shoot: true } };
    }
    const target = route?.solo_plan?.target;
    // Only when the route still has the robot out collecting; a route already heading home keeps its lane.
    const routeOut = target != null && target.x > line + .10;
    if (!full || left == null || now < this.cooldownUntil || input.inside_blue_zone !== false
        || x < line + .30 || !routeOut || underTrench(x, z, .30)) return null;
    const spot = homeSpot(robot);
    const eta = distance(robot.pos, spot) / (.75 * this.speed);
    if (eta + .8 > left) return null;
    this.home = { mode: 'return', spot, until: now + eta + 6.0 };
    this.counts.full_returns++;
    return this.fullReturn(robot, input, fill, left, route);
  }

  endReturn(now) {
    this.home = null;
    this.cooldownUntil = now + 2.0;
    return null;
  }
}

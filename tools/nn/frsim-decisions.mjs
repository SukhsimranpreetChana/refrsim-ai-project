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
// Both are off by default, so the champion is unchanged until a challenger proves them live.
import { BLUE } from '../../js/constants.js';
import { Field } from '../../js/field.js';
import { underTrench } from '../../js/nav.js';
import { fieldNavigation } from './frsim-controls.mjs';
import { homeSpot } from './frsim-recirc.mjs';
import { scoringWindow, sweepCandidates } from './frsim-solo-planner.mjs';

const line = Field.allianceLineX(BLUE);
const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
const angleError = (a, b) => Math.atan2(Math.sin(a - b), Math.cos(a - b));
const distance = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
const idle = { vx: 0, vz: 0, omega: 0, intake: false, shoot: false, pass: false, outtake: false };
const zonePhases = new Set(['transition', 'shift2', 'shift4', 'endgame']);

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
  }

  enabled() {
    return this.params.zone_sweep || this.params.full_return;
  }

  /**
   * route: the route's own control for this frame (its solo_plan target and executed command).
   * timeline: { t, poseAt } so a decision can look at where the route goes next.
   */
  update(robot, input, fuel, route, timeline = null) {
    const fill = input.observed_hopper_fill ?? input.hopper_fill;
    const window = scoringWindow(input);
    const left = window && window.open === 0 && input.hub_lights?.blue === true
      ? window.close - (input.clock_age_s ?? 0) : null;
    return this.fullReturn(robot, input, fill, left, route)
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
    const full = input.high_hopper_fuel === true || (Number.isFinite(fill) && fill >= p.full_fill);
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

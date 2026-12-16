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
//                travel to the best pile past the line (out to play_trip_far_x) when the hopper
//                is empty, the route has nothing ahead and there is time to bring it home and
//                shoot it, bring a full hopper home from a trip, and empty
//                the hopper before the route sets off. The route's long trips to the middle of
//                the field (50-75 FUEL each) and its wall sweeps through its own stockpile are
//                hard to beat, so it keeps those. AUTO, the transition and dark shifts stay on it.
// All are off by default, so the champion is unchanged until a challenger proves them live.
import { BLUE, BUMP, HALF_L, HALF_W } from '../../js/constants.js';
import { Field } from '../../js/field.js';
import { underTrench } from '../../js/nav.js';
import { fieldNavigation } from './frsim-controls.mjs';
import { PERIOD_ENDS } from './frsim-edges.mjs';
import { homeSpot } from './frsim-recirc.mjs';
import { intakeReaches, scoringWindow, sweepCandidates } from './frsim-solo-planner.mjs';

const line = Field.allianceLineX(BLUE);
const hub = Field.hubCenter(BLUE);
const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
const angleError = (a, b) => Math.atan2(Math.sin(a - b), Math.cos(a - b));
const distance = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
const idle = { vx: 0, vz: 0, omega: 0, intake: false, shoot: false, pass: false, outtake: false };
const zonePhases = new Set(['transition', 'shift2', 'shift4', 'endgame']);
// AUTO's first trip: the route is home by 5 s and leaves again at 13-14 s.
const OPENING_TRIP_S = 8;
const OPENING_CUT_FILL = .30;
// Field play follows the HUB lights, so it also covers a match where blue is lit in shifts 1 and 3.
// The transition stays on the route: its timing sets up the route's whole first dark shift.
const playPhases = new Set(['shift1', 'shift2', 'shift3', 'shift4', 'endgame']);
const EMPTY_RATE = .15;
// How far back the field-play hopper reading looks to reject one-frame spikes (about 3 frames at 6 fps).
const FILL_WINDOW_S = .55;
// A trip passes through its pile at intake speed; 4414's shooter empties about 12 FUEL a second.
const TRIP_SWEEP_SPEED = 1.9;
// Speeding up, slowing down and crossing a BUMP each way: in the simulator a 4 m trip leg took 2.2 s, not 1.3 s.
const TRIP_CROSSING_S = .45;
// In the last seconds of AUTO there is no time to go out and back before the post-AUTO pause.
const AUTO_HOLD_S = 4.0;
const AUTO_PAUSE_S = 3.2;
const SHOT_RATE = 12;
// FRSim's 4414 holds up to ~119 FUEL live (the project config says 88). In 12 live replays a TELEOP trip
// gained a median 6-7 FUEL per second of intake, and its hopper reading read a median 27/115 when full,
// so with play_chain a trip's load is the larger of the reading and intake time at that rate.
const LIVE_HOPPER_FUEL = 110;
const TRIP_INTAKE_RATE = 6.5;
// Longer passes weighed through big piles, added to play_trip_sweep_m.
const CHAIN_EXTRA_PASS_M = [.9, 1.8];
// home_by_light looks at the way home over the last seconds of a dark shift only.
const LIGHT_LOOK_S = 9;

/** Seconds until the blue HUB lights, from the match time, while it is dark in a shift; otherwise null. */
export function secondsToLight(input, t) {
  if (input.hub_lights?.blue !== false || !Number.isFinite(t) || !/^shift[1-4]$/.test(input.phase ?? '')) return null;
  return PERIOD_ENDS[input.phase] - t;
}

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
    const raw = input.bounded_fill ?? input.observed_hopper_fill ?? input.hopper_fill;
    const age = now - this.fillAt;
    // Shooting empties at most ~0.15 of the hopper per second. A reading that falls faster than
    // that is a hidden hopper, not an empty one: trust the last reading, drained at that rate.
    const drained = this.fill == null ? null : Math.max(0, this.fill - EMPTY_RATE * age);
    if (Number.isFinite(raw)) {
      const hidden = drained != null && age <= 3 && raw < drained - .05;
      if (hidden) return drained;
      // Live, about one frame in eleven jumps by 0.3 or more and back. A single high frame on an
      // empty hopper used to read as full for seconds and send the robot home with nothing.
      // The lower median of the last FILL_WINDOW_S only rises once two frames agree.
      this.reads = (this.reads ?? []).filter(([at]) => now - at <= FILL_WINDOW_S);
      this.reads.push([now, raw]);
      const sorted = this.reads.map(([, value]) => value).sort((a, b) => a - b);
      const steady = sorted[Math.floor((sorted.length - 1) / 2)];
      if (drained == null || age > 3 || steady >= drained - .05) {
        this.fill = steady;
        this.fillAt = now;
        return steady;
      }
      return drained;
    }
    // The reading also drops out for a frame or two at a time.
    return age <= 1.5 ? drained : null;
  }

  update(robot, input, fuel, left, route = null, timeline = null) {
    const p = this.params;
    const now = input.capture_s;
    // play_endgame runs field play in the End Game only, so an emptied robot makes one more trip.
    const on = p.field_play || (p.play_endgame && input.phase === 'endgame');
    if (!on || left == null) return this.drop();
    if (input.phase === 'auto') return p.play_auto ? this.autoDeadline(robot, input, left, route, timeline) : this.drop();
    if (!playPhases.has(input.phase)) return this.drop();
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
      fuel,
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

  /**
   * AUTO ends with a ~3 s pause in which no robot moves. A robot still past the line then starts
   * the transition 4-7 s from its first shot: live it was often frozen on a BUMP with a full load.
   * Turn for home while the AUTO time left still covers the trip back, and once home in the last
   * seconds, stay and shoot instead of following the route back out.
   */
  autoDeadline(robot, input, left, route, timeline) {
    const { x, z } = robot.pos;
    const inside = input.inside_blue_zone === true && x < line - .25;
    const state = { left, inside };
    if (this.task?.kind === 'return') {
      const arrived = distance(robot.pos, this.task.target) < .45 || (inside && left <= AUTO_HOLD_S);
      if (!(inside && x < line - .55 && arrived)) return this.drive(this.task, robot, input, state);
      this.task = null;
      this.autoReturned = true;
    }
    const routeOut = (route?.solo_plan?.target?.x ?? -Infinity) > line - .20;
    if (inside) {
      // Home for the end of AUTO: shoot from here rather than follow the route around the zone.
      if (left > AUTO_HOLD_S || (!routeOut && !this.autoReturned)) return null;
      this.task ??= { kind: 'volley', target: { ...robot.pos }, until: Infinity, reason: 'auto_deadline' };
      return this.drive(this.task, robot, input, state);
    }
    if (this.task?.kind === 'volley') this.task = null;
    if (x < line) return null;
    // Come home to where the route starts the transition, so it shoots there instead of crossing the zone.
    const after = Number.isFinite(timeline?.t) ? timeline.poseAt(timeline.t + left + AUTO_PAUSE_S) : null;
    const spot = after && after.x < line - .55 ? { x: after.x, z: after.z } : homeSpot(robot);
    const back = fieldNavigation(false).distance(x, z, spot.x, spot.z) / (.75 * this.speed) + TRIP_CROSSING_S;
    if (!Number.isFinite(back) || left > back + this.params.play_auto_margin_s) return null;
    this.task = { kind: 'return', target: spot, reason: 'auto_deadline' };
    this.counts.return++;
    return this.drive(this.task, robot, input, state);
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
    const p = this.params;
    const tripFull = full || (p.play_chain && (input.trip_intake_s ?? 0) >= p.play_chain_intake_s);
    if (p.play_chain && !tripFull && (arrived || now > task.until) && left > back + 2.5) {
      // Room and time left: another pass, through what is left of this pile or the next one.
      this.swept.push({ x: task.target.x, z: task.target.z, at: now });
      const next = this.bestTrip(robot, input, state.fuel ?? [], state);
      if (next) {
        task.next = { ...next, passes: (task.passes ?? 1) + 1 };
        this.counts.chain = (this.counts.chain ?? 0) + 1;
        return true;
      }
    }
    if (tripFull || arrived || now > task.until || left <= back + 1.2) {
      task.next = { kind: 'return', target: homeSpot(robot), reason: tripFull ? 'full' : arrived ? 'swept' : 'time' };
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

  bestTrip(robot, input, fuel, { left, leaveIn, fill }) {
    const p = this.params;
    let capacity = robot.cfg?.storage?.capacity ?? 88;
    let room = Number.isFinite(fill) ? Math.max(8, (1 - fill) * capacity) : capacity;
    const lengths = [p.play_trip_sweep_m];
    if (p.play_chain) {
      capacity = Math.max(capacity, LIVE_HOPPER_FUEL);
      const load = Math.max(Number.isFinite(fill) ? fill * capacity : 0, (input.trip_intake_s ?? 0) * TRIP_INTAKE_RATE);
      room = capacity - load;
      if (room < p.play_trip_min_fuel) return null;
      lengths.push(...CHAIN_EXTRA_PASS_M.map(extra => p.play_trip_sweep_m + extra));
    }
    let best = null;
    // Any pile from just past the line out to play_trip_far_x. Live, the robot ignored 30-50 FUEL
    // piles 5-7 m away (trips only looked within 4 m) and sat empty for 21 s of each End Game.
    const passes = lengths.flatMap(length => pileTrips(robot, fuel, line + .25, p.play_trip_far_x, length)
      .map(pile => ({ pile, length })));
    for (const { pile, length } of passes) {
      if (pile.fuel < p.play_trip_min_fuel || !this.fresh(pile)) continue;
      const collected = Math.min(pile.fuel, room);
      const outbound = pile.path / (.80 * this.speed) + TRIP_CROSSING_S;
      const sweep = length / TRIP_SWEEP_SPEED;
      const back = pile.home / (.75 * this.speed) + TRIP_CROSSING_S;
      // Out, through the pile, back over the BUMP, and still time to shoot, all before the window closes.
      if (outbound + sweep + back + 1.2 > Math.min(left, leaveIn)) continue;
      const value = collected / (outbound + sweep + back + Math.min(collected / SHOT_RATE, 3));
      if (!best || value > best.value) {
        best = { kind: 'trip', target: pile, value, until: input.capture_s + outbound + sweep + 1.0 };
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
    if (task.kind === 'trip') {
      // Reach the near edge of the pile first, then pass straight through it at intake speed.
      const pickup = task.target.pickup;
      if (pickup && !task.sweeping && distance(robot.pos, pickup) < .45) task.sweeping = true;
      const goal = pickup && !task.sweeping ? pickup : task.target;
      const speed = task.sweeping ? TRIP_SWEEP_SPEED : .86 * this.speed;
      return { ...plan, kind: task.sweeping ? 'play_trip_sweep' : 'play_trip',
        command: { ...idle, ...steer(robot, goal, speed, input, fieldNavigation(true)),
          omega: face(robot, input, task.target.face), intake: true, shoot: inside } };
    }
    const near = distance(robot.pos, task.target.pickup ?? task.target) < .9;
    const speed = near ? Math.min(p.play_sweep_speed, 1.6) : p.play_sweep_speed;
    const nav = fieldNavigation(input.trench_open === true);
    return { ...plan, command: { ...idle, ...steer(robot, task.target, speed, input, nav),
      omega: face(robot, input, task.target.face), intake: true, shoot: inside } };
  }
}

/**
 * Piles worth a trip between minX and maxX. Each is a pass of sweepLength meters through the
 * pile's centre, lined up with the way the robot arrives, with the FUEL the intake would reach on
 * that pass and the path lengths out (from the robot) and home (from the end of the pass).
 */
export function pileTrips(robot, fuel, minX, maxX, sweepLength) {
  const nav = fieldNavigation(true), home = fieldNavigation(false);
  const cells = new Map();
  for (const [bx, bz] of fuel) {
    if (bx < minX || bx > maxX) continue;
    const key = `${Math.floor(bx / .72)},${Math.floor(bz / .72)}`;
    const cell = cells.get(key) ?? { x: 0, z: 0, count: 0 };
    cell.x += bx;
    cell.z += bz;
    cell.count++;
    cells.set(key, cell);
  }
  const centres = [...cells.values()].filter(cell => cell.count >= 3)
    .map(cell => ({ x: cell.x / cell.count, z: cell.z / cell.count }))
    .map(c => ({ ...c, near: fuel.filter(([bx, bz]) => Math.hypot(bx - c.x, bz - c.z) <= 1.0).length }))
    .sort((a, b) => b.near - a.near);
  const piles = [];
  for (const centre of centres) {
    // Neighbouring cells of one pile give one trip, not several.
    if (piles.length >= 6 || piles.some(pile => distance(pile.centre, centre) < 1.2)) continue;
    const d = distance(robot.pos, centre);
    if (d < .8) continue;
    const ux = (centre.x - robot.pos.x) / d, uz = (centre.z - robot.pos.z) / d;
    const half = sweepLength / 2;
    const pickup = { x: centre.x - half * ux, z: clamp(centre.z - half * uz, -3.49, 3.49) };
    const end = { x: clamp(centre.x + half * ux, minX, maxX + .5), z: clamp(centre.z + half * uz, -3.49, 3.49) };
    if (!nav.free(pickup.x, pickup.z) || !nav.free(end.x, end.z)) continue;
    let count = 0;
    for (const [bx, bz] of fuel) {
      const along = (bx - pickup.x) * ux + (bz - pickup.z) * uz;
      const cross = (bz - pickup.z) * ux - (bx - pickup.x) * uz;
      if (along >= -.2 && along <= sweepLength + .2 && Math.abs(cross) <= .53 && intakeReaches(bx, bz, ux, uz)) count++;
    }
    const path = nav.distance(robot.pos.x, robot.pos.z, pickup.x, pickup.z);
    const spot = homeSpot({ pos: end });
    const back = home.distance(end.x, end.z, spot.x, spot.z);
    if (!Number.isFinite(path) || !Number.isFinite(back)) continue;
    piles.push({ ...end, centre, pickup, face: Math.atan2(-uz, ux), fuel: count, path, home: back });
  }
  return piles;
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

// dark_harvest: the FUEL our HUB returns comes to rest 1-3 m past it, in the neutral zone, and builds into piles
// of 50-80 during every lit shift. The expert's replay spends each dark shift right there: it rakes those piles and
// passes for about 17 of the 25 s (14 FUEL a second, 4414's whole rate), and stocks our zone with 300+ FUEL. The
// route passes only inside the recorded match's feed windows and from beside the walls, about 8 s a shift.
const HARVEST_STARTS = { shift1: 33, shift3: 83 };
const HARVEST_CELL = .5;
const HUB_HALF = .5969;

/**
 * Every 0.3 s, when it has no task: the densest reachable pile past our HUB (1.5 m squares of the FUEL map),
 * worth the most FUEL per second of driving. A task drives to the home side of the pile, then through it toward
 * midfield. The robot faces midfield the whole time: 4414's turret is at the back, so it passes home while the
 * intake rakes. It stops passing harvest_pack_s before the light, so it comes home full; home_by_light then
 * brings it home.
 */
export class DarkHarvest {
  constructor(params, speed) {
    this.params = params;
    this.speed = speed;
    this.task = null;
    this.nextLook = -Infinity;
    this.swept = [];
    this.moved = null;
    this.counts = { tasks: 0, frames: 0, idle: 0, stalls: 0 };
  }

  drop() {
    this.task = null;
    return null;
  }

  update(robot, input, fuel, t, world = null) {
    this.world = world;
    const p = this.params;
    if (!p.dark_harvest || !Object.hasOwn(HARVEST_STARTS, input.phase) || input.hub_lights?.blue !== false
        || !Number.isFinite(t)) return this.drop();
    const toLight = PERIOD_ENDS[input.phase] - t;
    if (t - HARVEST_STARTS[input.phase] < p.harvest_from_s) return this.drop();
    const { x, z } = robot.pos;
    if (!Number.isFinite(x) || !Number.isFinite(z)) return this.drop();
    // From home the route takes the robot out, unless harvest_from_home sends it over the nearer BUMP.
    if (x < line + .35 && !p.harvest_from_home && !this.task) return this.drop();
    const now = input.capture_s;
    this.swept = this.swept.filter(spot => now - spot.at < p.harvest_forget_s);
    if (this.task && this.finished(this.task, robot, now)) {
      this.swept.push({ x: this.task.centre.x, z: this.task.centre.z, at: now });
      this.task = null;
      this.nextLook = now;
    }
    if (!this.task && now >= this.nextLook) {
      this.nextLook = now + .30;
      this.task = this.choose(robot, fuel ?? [], now);
      if (this.task) this.counts.tasks++;
      else this.counts.idle++;
    }
    const task = this.task;
    if (!task) return null;
    this.counts.frames++;
    if (task.phase === 'approach' && distance(robot.pos, task.start) < .40) task.phase = 'rake';
    const target = task.phase === 'approach' ? task.start : task.end;
    const speed = task.phase === 'approach' ? p.harvest_speed : Math.min(p.harvest_speed, p.harvest_rake_speed);
    const nav = fieldNavigation(input.trench_open === true);
    const drive = steer(robot, target, speed, input, nav);
    // harvest_face_travel: intake first wherever it drives (the turret passes whenever it can still see home);
    // otherwise face midfield so the turret always can, and only the rake runs intake first.
    const travelFirst = p.harvest_face_travel || this.world;
    const yaw = travelFirst && Math.hypot(drive.vx, drive.vz) > .2 ? Math.atan2(-drive.vz, drive.vx) : 0;
    return { kind: 'dark_harvest', target, harvest_phase: task.phase, pile_fuel: task.fuel, seconds_to_light: +toLight.toFixed(2),
      command: { ...idle, ...drive, omega: face(robot, input, yaw), intake: true, pass: toLight > p.harvest_pack_s } };
  }

  /** A task is over once the robot is through its pile, out of time, or not moving. */
  finished(task, robot, now) {
    if (now > task.until) return true;
    if (task.phase === 'rake') {
      const [ux, uz] = task.direction ?? [1, 0];
      if ((robot.pos.x - task.end.x) * ux + (robot.pos.z - task.end.z) * uz >= -.12) return true;
    }
    const moved = this.moved;
    if (!moved || distance(moved, robot.pos) > .20) {
      this.moved = { x: robot.pos.x, z: robot.pos.z, at: now };
    } else if (now - moved.at > 1.1) {
      this.moved = null;
      this.counts.stalls++;
      return true;
    }
    return false;
  }

  /**
   * With the FUEL world model: straight sweeps of harvest_sweep_m through the densest 0.5 m squares, in 8
   * directions, worth the FUEL within the intake's reach of the line per second of driving there and through it.
   * The robot drives them intake first; one that heads away from home lets the rear turret pass as it goes.
   */
  chooseSweep(robot, now) {
    const p = this.params, world = this.world;
    const minX = line + .60, maxX = p.harvest_max_x, edgeZ = HALF_W - .45;
    const centres = [...world.blocks(.5)].filter(([key, amount]) => {
      if (amount < 1) return false;
      const [i, j] = key.split(',').map(Number);
      const x = -HALF_L + (i + .5) * .5, z = -HALF_W + (j + .5) * .5;
      return x >= minX && x <= maxX && Math.abs(z) <= edgeZ;
    }).sort((a, b) => b[1] - a[1]).slice(0, 12);
    const length = p.harvest_sweep_m;
    let best = null;
    for (const [key] of centres) {
      const [i, j] = key.split(',').map(Number);
      const centre = { x: -HALF_L + (i + .5) * .5, z: -HALF_W + (j + .5) * .5 };
      for (let k = 0; k < 8; k++) {
        const angle = k * Math.PI / 4, ux = Math.cos(angle), uz = Math.sin(angle);
        const start = { x: centre.x - ux * length / 2, z: centre.z - uz * length / 2 };
        const end = { x: centre.x + ux * length / 2, z: centre.z + uz * length / 2 };
        if (Math.abs(start.z) > edgeZ || Math.abs(end.z) > edgeZ || start.x < minX - .3 || end.x < minX - .3) continue;
        if ([start, centre, end].some(q => Math.abs(q.x - hub.x) < HUB_HALF + .55 && Math.abs(q.z) < HUB_HALF + .55)) continue;
        const fuel = world.alongLine(start, end, .38);
        if (fuel < p.harvest_min_fuel) continue;
        const travel = distance(robot.pos, start) / (.8 * p.harvest_speed);
        const sweep = length / p.harvest_rake_speed;
        const passes = ux > -.3 ? 1 + p.harvest_pass_bonus : 1;
        const recent = this.swept.some(spot => distance(spot, centre) < .7);
        const value = (recent ? .35 : 1) * passes * fuel / (travel + sweep + .4);
        if (!best || value > best.value) {
          best = { value, fuel: Math.round(fuel), centre, start, end, phase: 'approach', direction: [ux, uz],
            until: now + travel * 1.6 + sweep + 1.5 };
        }
      }
    }
    return best;
  }

  choose(robot, fuel, now) {
    const p = this.params;
    if (this.world) return this.chooseSweep(robot, now);
    const minX = line + .60, maxX = p.harvest_max_x, edgeZ = HALF_W - .35;
    const cells = new Map();
    for (const point of fuel) {
      const [fx, fz] = point;
      if (!(fx >= minX && fx <= maxX && Math.abs(fz) <= edgeZ)) continue;
      if (Math.abs(fx - hub.x) < HUB_HALF + .10 && Math.abs(fz) < HUB_HALF + .10) continue;
      const key = `${Math.floor(fx / HARVEST_CELL)},${Math.floor(fz / HARVEST_CELL)}`;
      cells.set(key, (cells.get(key) ?? 0) + 1);
    }
    let best = null;
    for (const key of cells.keys()) {
      const [i, j] = key.split(',').map(Number);
      let count = 0;
      for (let di = -1; di <= 1; di++) for (let dj = -1; dj <= 1; dj++) count += cells.get(`${i + di},${j + dj}`) ?? 0;
      if (count < p.harvest_min_fuel) continue;
      const centre = { x: (i + .5) * HARVEST_CELL, z: (j + .5) * HARVEST_CELL };
      // Rake toward midfield, starting on the home side of the pile and clear of the HUB.
      const behindHub = Math.abs(centre.z) < HUB_HALF + .45;
      const back = p.harvest_face_travel ? 0 : p.harvest_approach_m;
      const startX = Math.max(centre.x - back, behindHub ? hub.x + HUB_HALF + .55 : line + .75);
      const start = { x: startX, z: centre.z };
      const end = { x: Math.min(maxX + .5, centre.x + .75), z: centre.z };
      const travel = distance(robot.pos, start) / (.8 * p.harvest_speed);
      const rake = (end.x - start.x) / p.harvest_rake_speed;
      const recent = this.swept.some(spot => distance(spot, centre) < .9);
      const value = (recent ? .35 : 1) * count / (travel + rake + .5);
      if (!best || value > best.value) {
        best = { value, fuel: count, centre, start, end, phase: 'approach', until: now + travel * 1.6 + rake + 1.5 };
      }
    }
    return best;
  }
}

// auto_cycles: from the second AUTO trip to the end of the transition. Every FUEL our HUB scores comes back out
// 1-4 m past it, so by 13 s about 140 FUEL lie within 3 m in front of our HUB. The route's second trip goes on to the
// middle of the field, comes home after AUTO with 60-115 aboard and shoots it in the transition, with no time left
// for another trip: in the simulator the robot spends 8 s of AUTO and the transition outside the zone loaded and 3 s
// at home empty, and shoots for 13 of the 28 s it could. Here each trip sweeps the densest piles in front of our HUB
// (FUEL world model), comes home once its load is all it can still shoot before cycles_until_s (or cycles_load), shoots
// it, and goes again while a trip can still score cycles_min_fuel.
const CYCLE_GAP = [20, 23];              // robots are disabled between AUTO and the transition (TIMING.autoGap)
const CYCLE_HOPPER = 110;                // the hopper reading's 1.0, live
const TRENCH_LOAD = 58;                  // past its retracted 58, 4414's hopper extends and no longer fits the TRENCH
const CYCLE_LEAD_M = .8;                 // a sweep is driven into from this far behind its start, already facing along it
// The transition's last FUEL still scores for about 2 s after the HUB goes dark, so the cycles run into shift 1.
const cyclePhases = new Set(['auto', 'transition', 'shift1']);
const STRUCTURE_HALF_X = BUMP.depth / 2 + .40;
const STRUCTURE_HALF_Z = HUB_HALF + BUMP.width + .10;

/** Seconds of shooting between from and until, leaving out the post-AUTO gap. */
export function fireSeconds(from, until) {
  const span = Math.max(0, until - from);
  const gap = Math.max(0, Math.min(until, CYCLE_GAP[1]) - Math.max(from, CYCLE_GAP[0]));
  return Math.max(0, span - gap);
}

/** Match time after `seconds` of driving from t: no driving happens in the post-AUTO gap. */
export function arrivalTime(t, seconds) {
  if (t >= CYCLE_GAP[1] || t + seconds <= CYCLE_GAP[0]) return t + seconds;
  if (t < CYCLE_GAP[0]) return t + seconds + (CYCLE_GAP[1] - CYCLE_GAP[0]);
  return CYCLE_GAP[1] + seconds;
}

export class AutoCycles {
  constructor(params, speed) {
    this.params = params;
    this.speed = speed;
    this.state = null;
    this.task = null;
    this.moved = null;
    this.swept = [];
    this.load = 0;
    this.counts = { trips: 0, sweeps: 0, volleys: 0, frames: 0, stalls: 0, holds: 0 };
  }

  release() {
    this.state = null;
    this.task = null;
    return null;
  }

  /**
   * The load: what was aboard when the trip began plus what the world model saw the intake take since. The hopper
   * reading jumps to full for a frame at a time (live and in live mode), so it only sets the starting load.
   */
  tripLoad(world) {
    return this.load0 + world.counts.intaken - this.intaken0;
  }

  update(robot, input, t, world, route = null) {
    const p = this.params;
    if (!p.auto_cycles || !world || !Number.isFinite(t) || !cyclePhases.has(input.phase)
        || t < p.cycles_from_s || t >= p.cycles_until_s) return this.release();
    const { x, z } = robot.pos;
    if (!Number.isFinite(x) || !Number.isFinite(z)) return null;
    const fill = input.bounded_fill ?? input.observed_hopper_fill ?? input.hopper_fill;
    const reading = Number.isFinite(fill) ? fill * CYCLE_HOPPER : null;
    const inside = input.inside_blue_zone === true && x < line - .55;
    if (!this.state) {
      // The route's opening and first volley are hard to beat: take over once it sets off on its second trip.
      const target = route?.solo_plan?.target;
      if (!(target != null && target.x > line + .10) && x < line + .30) return null;
      if (!this.startTrip(robot, world, reading, t, input.capture_s)) return null;
    }
    this.counts.frames++;
    if (this.state === 'trip') return this.trip(robot, input, t, world, reading);
    if (this.state === 'return') {
      if (inside) {
        this.state = 'volley';
        this.volley = { load: this.tripLoad(world, reading), from: t, emptySince: null };
        this.counts.volleys++;
        return this.shoot(robot, input, t, world, reading);
      }
      return this.goHome(robot, input, world, reading);
    }
    return this.shoot(robot, input, t, world, reading);
  }

  startTrip(robot, world, reading, t, now) {
    this.load0 = clamp(reading ?? 0, 0, 60);
    this.intaken0 = world.counts.intaken;
    this.task = this.chooseSweep(robot, world, t, this.load0, now);
    if (!this.task || this.task.gain < this.params.cycles_min_fuel) {
      this.task = null;
      return false;
    }
    this.state = 'trip';
    this.counts.trips++;
    this.counts.sweeps++;
    return true;
  }

  /** What could still be shot if the robot set off home now. */
  shootable(robot, t, nav) {
    const spot = homeSpot(robot);
    const eta = nav.distance(robot.pos.x, robot.pos.z, spot.x, spot.z) / (.75 * this.speed) + TRIP_CROSSING_S;
    const arrive = arrivalTime(t, Number.isFinite(eta) ? eta : 3);
    return this.params.cycles_shot_rate * fireSeconds(arrive, this.params.cycles_until_s);
  }

  trip(robot, input, t, world, reading) {
    const p = this.params;
    const load = this.tripLoad(world, reading);
    const nav = fieldNavigation(input.trench_open !== false && load < TRENCH_LOAD);
    const now = input.capture_s;
    const enough = load >= Math.min(p.cycles_load, this.shootable(robot, t, fieldNavigation(false)) - 2);
    if (enough) return this.turnHome(robot, input, world, reading);
    let task = this.task;
    if (task && this.finished(task, robot, now)) {
      this.swept.push({ x: task.centre.x, z: task.centre.z, at: t });
      task = this.task = this.chooseSweep(robot, world, t, load, now);
      if (!task || task.gain < p.cycles_min_fuel / 2) return this.turnHome(robot, input, world, reading);
      this.counts.sweeps++;
    }
    if (task.phase === 'approach' && distance(robot.pos, task.lead) < .35) task.phase = 'rake';
    const target = task.phase === 'approach' ? task.lead : task.end;
    const speed = task.phase === 'approach' ? .92 * this.speed : p.cycles_rake_speed;
    const drive = steer(robot, target, speed, input, nav);
    // Facing along the sweep from the start of the approach: a swerve robot turns on the way, not in the pile,
    // where the live lag made it overshoot by 30-50 degrees and miss most of what it drove through.
    const yaw = Math.atan2(-task.direction[1], task.direction[0]);
    return { kind: 'auto_cycle_trip', target, cycle_phase: task.phase, pile_fuel: task.fuel, load: Math.round(load),
      command: { ...idle, ...drive, omega: face(robot, input, yaw), intake: true } };
  }

  turnHome(robot, input, world, reading) {
    this.state = 'return';
    this.task = null;
    return this.goHome(robot, input, world, reading);
  }

  goHome(robot, input, world, reading) {
    const load = this.tripLoad(world, reading);
    const nav = fieldNavigation(input.trench_open !== false && load < TRENCH_LOAD);
    const spot = homeSpot(robot);
    return { kind: 'auto_cycle_return', target: spot, load: Math.round(load),
      command: { ...idle, ...steer(robot, spot, .92 * this.speed, input, nav),
        omega: face(robot, input, Math.PI), intake: true, shoot: true } };
  }

  /** Shoot the load; set off again as soon as it is out, if a trip can still score. */
  shoot(robot, input, t, world, reading) {
    const p = this.params;
    const volley = this.volley;
    const fired = fireSeconds(volley.from, t);
    const empty = Number.isFinite(reading) && reading < 6 && input.high_hopper_fuel !== true;
    volley.emptySince = empty ? volley.emptySince ?? t : null;
    const done = fired >= volley.load / p.cycles_shot_rate + .3
      || (fired >= 1.0 && volley.emptySince != null && fireSeconds(volley.emptySince, t) >= .5);
    if (done && this.state === 'volley') {
      if (this.startTrip(robot, world, reading, t, input.capture_s)) return this.trip(robot, input, t, world, reading);
      this.state = 'hold';
      this.counts.holds++;
    }
    return { kind: 'auto_cycle_volley', target: robot.pos, load: Math.round(volley.load),
      command: { ...idle, shoot: true, intake: true } };
  }

  /** A sweep is over once the robot is through it, out of time, or not moving. */
  finished(task, robot, now) {
    if (now > task.until) return true;
    if (task.phase === 'rake') {
      const [ux, uz] = task.direction;
      if ((robot.pos.x - task.end.x) * ux + (robot.pos.z - task.end.z) * uz >= -.12) return true;
    }
    const moved = this.moved;
    if (!moved || distance(moved, robot.pos) > .20) {
      this.moved = { x: robot.pos.x, z: robot.pos.z, at: now };
    } else if (now - moved.at > 1.0) {
      this.moved = null;
      this.counts.stalls++;
      return true;
    }
    return false;
  }

  /**
   * Straight sweeps of cycles_sweep_m through the densest 0.5 m squares in front of our HUB, in 8 directions. Each is
   * worth the FUEL it can add to the load that can still be shot after driving there, through it and home, per
   * second of that.
   */
  chooseSweep(robot, world, t, load, now) {
    const p = this.params;
    const minX = hub.x + STRUCTURE_HALF_X, maxX = p.cycles_max_x, edgeZ = HALF_W - .45;
    const reach = fieldNavigation(load < TRENCH_LOAD), back = fieldNavigation(false);
    const centres = [...world.blocks(.5)].filter(([key, amount]) => {
      if (amount < 1) return false;
      const [i, j] = key.split(',').map(Number);
      const cx = -HALF_L + (i + .5) * .5, cz = -HALF_W + (j + .5) * .5;
      return cx >= minX && cx <= maxX && Math.abs(cz) <= edgeZ;
    }).sort((a, b) => b[1] - a[1]).slice(0, 14);
    const length = p.cycles_sweep_m, room = p.cycles_load - load;
    const recent = t - 4;
    let best = null;
    for (const [key] of centres) {
      const [i, j] = key.split(',').map(Number);
      const centre = { x: -HALF_L + (i + .5) * .5, z: -HALF_W + (j + .5) * .5 };
      for (let k = 0; k < 8; k++) {
        const angle = k * Math.PI / 4, ux = Math.cos(angle), uz = Math.sin(angle);
        const start = { x: centre.x - ux * length / 2, z: centre.z - uz * length / 2 };
        const end = { x: centre.x + ux * length / 2, z: centre.z + uz * length / 2 };
        const lead = { x: start.x - ux * CYCLE_LEAD_M, z: start.z - uz * CYCLE_LEAD_M };
        if ([start, end].some(q => Math.abs(q.z) > edgeZ || q.x < minX - .2 || q.x > maxX + .6)) continue;
        if (Math.abs(lead.z) > HALF_W - .40) continue;
        if ([lead, start, centre, end].some(q => Math.abs(q.x - hub.x) < STRUCTURE_HALF_X && Math.abs(q.z) < STRUCTURE_HALF_Z)) continue;
        const fuel = world.alongLine(start, end, .38);
        const turn = Math.abs(angleError(Math.atan2(-uz, ux), robot.yaw ?? 0)) / 2.5;
        const out = Math.max(reach.distance(robot.pos.x, robot.pos.z, lead.x, lead.z) / (.8 * this.speed), turn) + .3;
        const spot = homeSpot({ pos: end });
        const home = back.distance(end.x, end.z, spot.x, spot.z) / (.75 * this.speed) + TRIP_CROSSING_S;
        if (!Number.isFinite(out) || !Number.isFinite(home)) continue;
        const rake = length / p.cycles_rake_speed;
        const shootable = p.cycles_shot_rate * fireSeconds(arrivalTime(t, out + rake + home), p.cycles_until_s);
        const gain = Math.max(0, Math.min(.8 * fuel, room, shootable - load));
        const again = this.swept.some(spot => spot.at > recent && distance(spot, centre) < .7);
        const value = (again ? .35 : 1) * gain / (out + rake + home);
        if (!best || value > best.value) {
          best = { value, gain: Math.round(gain), fuel: Math.round(fuel), centre, lead, start, end, phase: 'approach',
            direction: [ux, uz], until: now + out * 1.6 + rake + 1.5 };
        }
      }
    }
    return best;
  }
}

export class FieldDecisions {
  constructor(params, speed) {
    this.params = params;
    this.speed = speed;
    this.sweep = null;
    this.nextLook = -Infinity;
    this.home = null;
    this.cooldownUntil = -Infinity;
    this.counts = { zone_sweeps: 0, full_returns: 0, light_returns: 0 };
    this.play = params.field_play || params.play_endgame ? new FieldPlay(params, speed) : null;
    this.homing = null;
    this.harvest = params.dark_harvest ? new DarkHarvest(params, speed) : null;
    this.cycles = params.auto_cycles ? new AutoCycles(params, speed) : null;
  }

  enabled() {
    const p = this.params;
    return p.zone_sweep || p.full_return || p.field_play || p.play_endgame || p.home_by_light || p.dark_harvest || p.auto_cycles;
  }

  /**
   * route: the route's own control for this frame (its solo_plan target and executed command).
   * timeline: { t, poseAt } so a decision can look at where the route goes next.
   */
  update(robot, input, fuel, route, timeline = null) {
    // The bounded reading cannot jump to full as the robot drives into a pile.
    const fill = input.bounded_fill ?? input.observed_hopper_fill ?? input.hopper_fill;
    const left = litSecondsLeft(input);
    return this.cycles?.update(robot, input, timeline?.t, timeline?.world ?? null, route)
      ?? this.lightReturn(robot, input, timeline?.t)
      ?? this.harvest?.update(robot, input, fuel, timeline?.t, timeline?.world ?? null)
      ?? this.play?.update(robot, input, fuel, left, route, timeline)
      ?? this.fullReturn(robot, input, fill, left, route, timeline?.t)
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

  fullReturn(robot, input, fill, left, route, t = null) {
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
    // opening_cut_s: on AUTO's first trip the route sweeps the whole midfield line, and a robot lagging it
    // gets home 2 s after one that turned halfway along. Past the cut, any visible load goes home.
    const openingCut = p.opening_cut_s > 0 && input.phase === 'auto' && t != null && t >= p.opening_cut_s
      && t < OPENING_TRIP_S && Number.isFinite(fill) && fill >= OPENING_CUT_FILL;
    if (!((full && routeOut) || openingCut) || left == null || now < this.cooldownUntil
        || input.inside_blue_zone !== false || x < line + .30 || underTrench(x, z, .30)) return null;
    const spot = homeSpot(robot);
    const eta = distance(robot.pos, spot) / (.75 * this.speed);
    if (eta + .8 > left) return null;
    this.home = { mode: 'return', spot, until: now + eta + 6.0 };
    this.counts.full_returns++;
    if (openingCut && !full) this.counts.opening_cuts = (this.counts.opening_cuts ?? 0) + 1;
    return this.fullReturn(robot, input, fill, left, route, t);
  }

  /**
   * Home before the HUB lights. The route comes home on the expert's schedule: at 104 s it is still
   * 2.4 m past the middle of the field and reaches home at 107-108. Live the robot lags it, and in the
   * focus batch it was still on the BUMP or the line when the HUB lit in 6 of 9 matches at 108 s and 3 of
   * 9 at 58 s, with 50-115 FUEL aboard, so its first shot came 0.6-1.8 s late. Here it sets off when the
   * way home over the nearer BUMP takes all but home_lead_s of the dark time left. Once home the route
   * and the shooting rules take over again (edge_shots starts the volley just before the light); if the
   * route leads back out before the light, the robot comes straight home again.
   * Simulator (no lag, 2026-12-09): with a 2 s lead and a wait at home, 766 against 834. The robot left
   * the pile 1.5-2 s early and stood still.
   */
  lightReturn(robot, input, t) {
    const p = this.params;
    const toLight = p.home_by_light ? secondsToLight(input, t) : null;
    if (toLight == null || toLight > LIGHT_LOOK_S) {
      this.homing = null;
      return null;
    }
    const { x, z } = robot.pos;
    const inside = input.inside_blue_zone === true && x < line - .55;
    if (!this.homing) {
      if (inside) return null;
      const spot = homeSpot(robot);
      const eta = fieldNavigation(false).distance(x, z, spot.x, spot.z) / (.75 * this.speed) + TRIP_CROSSING_S;
      if (!Number.isFinite(eta) || toLight > eta + p.home_lead_s) return null;
      this.homing = { spot };
      this.counts.light_returns++;
    }
    if (inside) return null;
    const { spot } = this.homing;
    return { target: spot, seconds_to_light: toLight, kind: 'light_return',
      command: { ...idle, ...steer(robot, spot, .92 * this.speed, input, fieldNavigation(false)),
        omega: face(robot, input, Math.PI), intake: true } };
  }

  endReturn(now) {
    this.home = null;
    this.cooldownUntil = now + 2.0;
    return null;
  }
}

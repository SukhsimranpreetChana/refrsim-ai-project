// Carry-aware crossing and speed selection for the screen-driven 4414 policy.
import { BLUE, BUMP, HALF_W, HUB, RED, TRENCH } from '../../js/constants.js';
import { Field } from '../../js/field.js';
import { TRENCH_OPENINGS } from '../../js/nav.js';
import { fieldNavigation, keyboardCommand } from './frsim-controls.mjs';
import { SoloPlanner } from './frsim-solo-planner.mjs';

const wallX = [BLUE, RED].map(side => Field.hubCenter(side).x);
const bumpZ = HUB.size / 2 + BUMP.width / 2;
const span = TRENCH.depth / 2 + .43 + .23;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const wrap = angle => Math.atan2(Math.sin(angle), Math.cos(angle));
const keyboardTurnRate = 4.8;
// Live, the robot pushed at full stick against a BUMP edge for 5 s, and entered TRENCHES 0.1-0.2 m
// off centre, ground on the skirt and backed out (87 times in 20 matches). 4414 is 0.98 m wide over
// its bumpers and the opening 1.28 m, so it has ~0.15 m a side and must be within ~6 degrees of square.
const STALL_BACKOFF_S = .5;
const STALL_HOLD_S = 1.3;
const FUNNEL_REACH = 1.1;
// FRSim's 4414 gets under a TRENCH arm with up to ~19 FUEL aboard; with 31 or more its load hits the arm
// (12 replays of live matches: 0 of ~60 such tries got through, mostly coming home at the end of shifts
// 1 and 3). The hopper reading can't tell: with 105-119 aboard its median reads 27. Seconds spent
// intaking past the alliance line can: every failed try home followed 9-15 s of it, every pass out
// came after a volley. So the TRENCH stays shut once a trip has TRIP_LOADED_S of intake, until shooting
// or passing has worked it off (TRIP_UNLOAD_RATE intake-seconds per second) or a volley stops scoring.
export const TRIP_LOADED_S = 2.0;
const TRIP_UNLOAD_RATE = 2.0;
const VOLLEY_EMPTY_S = 1.3;
const allianceLine = Field.allianceLineX(BLUE);
// The hopper reading jumps as the robot drives into a pile. In the 2026-12-08 batch it went from 0 to
// 0.55-0.85 within 0.3 s of the AUTO opening reaching the centre pile, with 20-36 FUEL aboard, and the
// robot turned home with ~40 where the expert's run collects ~100. The expert's intake filled at most
// ~0.45 of the hopper per second, so the bounded reading may rise no faster than FILL_RISE_RATE.
export const FILL_RISE_RATE = .6;
export const FRSIM_HEADING_TURN_RATE = 1.8;
export const DEFAULT_HEADING_BUDGET = .92;

class HopperMemory {
  constructor() {
    this.samples = [];
    this.lowFor = 0;
    this.intakingNearFuel = 0;
    this.floor = 0;
    this.carried = false;
    this.trenchOpen = false;
    this.lastHigh = -Infinity;
    this.discharging = 0;
    this.outtaking = 0;
    this.lastDischarge = -Infinity;
    this.lastGain = -Infinity;
    this.scoredDuringDischarge = false;
    this.score = null;
    this.tripIntake = 0;
    this.bounded = 0;
  }

  updateTrip(input, previous, dt, feeding) {
    const x = input.position_x_m;
    if (previous?.intake && !feeding && Number.isFinite(x) && x > allianceLine) this.tripIntake += dt;
    if (feeding) this.tripIntake = Math.max(0, this.tripIntake - TRIP_UNLOAD_RATE * dt);
    if (feeding && this.scoredDuringDischarge && input.capture_s - this.lastGain >= VOLLEY_EMPTY_S) this.tripIntake = 0;
    return this.tripIntake >= TRIP_LOADED_S;
  }

  update(input, previous, dt) {
    const raw = input.hopper_fill;
    const now = input.capture_s;
    if (raw >= .30 || input.high_hopper_fuel) this.lastHigh = now;
    if (Number.isFinite(raw)) this.samples.push([now, raw]);
    this.samples = this.samples.filter(([time]) => now - time <= .48);
    const values = this.samples.map(([, value]) => value).sort((a, b) => a - b);
    const fill = values.length ? values[Math.floor(values.length / 2)] : null;
    if (fill != null) this.bounded = Math.min(fill, this.bounded + FILL_RISE_RATE * dt);
    const feeding = previous?.shoot || previous?.pass || previous?.outtake;
    const score = input.scores.blue;
    if (score != null && this.score != null && score > this.score && now - this.lastDischarge < 1.7) {
      this.lastGain = now;
      this.scoredDuringDischarge = true;
    }
    if (score != null) this.score = score;
    const empty = fill != null && fill <= .21 && (raw == null || raw <= .24) && !input.high_hopper_fuel;
    this.lowFor = empty ? this.lowFor + dt : 0;
    if (feeding) {
      this.floor = Math.max(0, this.floor - .14 * dt);
      this.discharging += dt;
      if (previous.outtake) this.outtaking += dt;
      this.lastDischarge = now;
    } else if (!this.carried) {
      this.discharging = 0;
    }
    let nearby = 0;
    if (previous?.intake) {
      for (const p of input.fuel) {
        if (Math.hypot(p[0] - input.position_x_m, p[1] - input.position_z_m) < 1.38) nearby++;
      }
    }
    this.intakingNearFuel = nearby >= 6 && (raw == null || fill >= .16) ? this.intakingNearFuel + dt : 0;
    if (!feeding && nearby >= 6) {
      this.discharging = 0;
      this.outtaking = 0;
      this.scoredDuringDischarge = false;
    }
    const confirmedEmpty = this.outtaking >= 1.8 || (this.scoredDuringDischarge
      && (input.score_age_s ?? Infinity) < 1.6 && now - this.lastGain >= 2.35);
    if (this.lowFor >= .65 && this.discharging >= 1.0 && now - this.lastDischarge < 1.1 && nearby < 6 && confirmedEmpty) {
      this.carried = false;
      this.floor = 0;
      this.discharging = 0;
      this.outtaking = 0;
      this.scoredDuringDischarge = false;
    }
    if (input.high_hopper_fuel || fill >= .30 || raw >= .60 || this.intakingNearFuel >= .75) {
      if (!this.carried) {
        this.discharging = 0;
        this.outtaking = 0;
        this.scoredDuringDischarge = false;
      }
      this.carried = true;
      if (!feeding && values.length >= 2) this.floor = Math.max(this.floor, .85 * (fill ?? 0));
      if (input.high_hopper_fuel) this.floor = Math.max(this.floor, .49);
    }
    const initialPreload = input.phase === 'auto' && input.clock_s >= 17 && empty && !previous;
    const tripLoaded = this.updateTrip(input, previous, dt, feeding);
    this.trenchOpen = !this.carried && empty && !tripLoaded && (this.trenchOpen || this.lowFor >= .28 || initialPreload);
    // Briefly fill in a sudden low or missing read using a recently visible load.
    const masked = this.carried && now - this.lastHigh < 2.4 && now - this.lastDischarge > .75
      && this.floor >= .30 && (raw == null || this.floor - raw > .25);
    const policyFill = input.high_hopper_fuel ? Math.max(.57, raw ?? 0) : masked ? this.floor : raw;
    return { estimate: fill == null && this.floor === 0 ? null : Math.max(fill ?? 0, this.floor),
      policyFill, carrying: this.carried, trenchOpen: this.trenchOpen, tripLoaded,
      tripIntake: this.tripIntake, boundedFill: fill == null ? null : this.bounded };
  }
}

// Live, a nearly empty hopper reads 0.35-1.0 in 40% of the neutral zone's frames, mostly one frame at a time,
// and HopperMemory counts one reading of 0.6 as a load until the robot has shot. A real load rises at most
// 0.1 a frame (0.35 a second in the replays), so a reading far above everything seen in the last seconds is
// held back, the last believable reading standing in, until it has lasted SPIKE_HOLD_S.
const SPIKE_WINDOW_S = 2.5, SPIKE_RISE = .6, SPIKE_MARGIN = .15, SPIKE_HOLD_S = .30;

export class HopperSpikes {
  constructor() {
    this.seen = [];
    this.since = null;
    this.last = null;
    this.held = 0;
  }

  filter(input, time) {
    const raw = input.hopper_fill;
    if (!Number.isFinite(raw)) return input;
    this.seen = this.seen.filter(([at]) => time - at <= SPIKE_WINDOW_S);
    const newest = this.seen.at(-1);
    const ceiling = newest ? Math.max(...this.seen.map(([, value]) => value))
      + SPIKE_RISE * (time - newest[0]) + SPIKE_MARGIN : Infinity;
    if (raw > ceiling) {
      this.since ??= time;
      if (time - this.since < SPIKE_HOLD_S - 1e-9) {
        this.held++;
        return { ...input, hopper_fill: this.last, hopper_spike: raw };
      }
    }
    this.since = null;
    this.seen.push([time, raw]);
    this.last = raw;
    return input;
  }
}

function nearTrench(x, z, margin) {
  return TRENCH_OPENINGS.find(o => Math.abs(x - o.x) < o.hx + margin && Math.abs(z - o.z) < o.hz + .14);
}

function toward(x, z, target, speed) {
  const dx = target.x - x, dz = target.z - z;
  const d = Math.hypot(dx, dz);
  const gain = d > .04 ? Math.min(speed / d, 3.9) : 0;
  return { vx: gain * dx, vz: gain * dz };
}

function turnForPickup(robot, input, plan) {
  const heading = input.pickup_heading;
  if (!heading || input.high_hopper_fuel || (input.observed_hopper_fill ?? 1) > .20
      || !['sweep_alliance_zone', 'sweep_home_rail', 'collect_home_supply'].includes(plan?.kind)
      || (plan.expected_fuel ?? 0) < 6) return null;
  const target = plan.target.pickup ?? plan.target;
  const dx = target.x - robot.pos.x, dz = target.z - robot.pos.z;
  const range = Math.hypot(dx, dz);
  if (range < .30 || range > 1.5) return null;
  const face = (plan.target.pickup && range > .62 ? null : plan.target.face) ?? Math.atan2(-dz, dx);
  const delta = face - heading.yaw_rad;
  const error = Math.atan2(Math.sin(delta), Math.cos(delta));
  return Math.abs(error) >= .55 ? clamp(4.4 * error, -3.2, 3.2) : null;
}

function pickCrossing(x, z, gate, nav, projectedZ, avoidZ) {
  const side = Math.sign(x - gate);
  const nearX = gate + side * span;
  const farX = gate - side * span;
  let chosen = null;
  for (const lane of [bumpZ, -bumpZ]) {
    if (!nav.los(nearX, lane, farX, lane)) continue;
    const d = nav.distance(x, z, nearX, lane) + .25 * Math.abs(lane - projectedZ) + (lane === avoidZ ? 4.5 : 0);
    if (Number.isFinite(d) && (!chosen || d < chosen.cost)) {
      chosen = { gate, side, z: lane, nearX, farX, cost: d };
    }
  }
  return chosen;
}

function pickupTarget(x, z, fuel, nav) {
  const cells = new Map();
  for (const [bx, bz] of fuel) {
    if (bx > x + 4 || Math.hypot(bx - x, bz - z) < .67 || !nav.free(bx, bz)) continue;
    const key = `${Math.floor(bx / .9)},${Math.floor(bz / .9)}`;
    const pile = cells.get(key) ?? { x: 0, z: 0, balls: 0 };
    pile.x += bx;
    pile.z += bz;
    pile.balls++;
    cells.set(key, pile);
  }
  let best = null;
  for (const pile of cells.values()) {
    if (pile.balls < 4) continue;
    const target = { x: pile.x / pile.balls, z: pile.z / pile.balls };
    const d = Math.hypot(target.x - x, target.z - z);
    if (d > 4.2 || !nav.los(x, z, target.x, target.z)) continue;
    const value = pile.balls / (.65 + d);
    if (!best || value > best.value) best = { ...target, value };
  }
  return best;
}

function clearOfBlockage(x, z, proposal, input, nav) {
  const heading = Math.atan2(proposal.vz, proposal.vx);
  let best = null;
  for (const offset of [45, -45, 90, -90, 135, -135, 180]) {
    const angle = heading + offset * Math.PI / 180;
    const target = { x: x + 1.05 * Math.cos(angle), z: z + 1.05 * Math.sin(angle) };
    if (!nav.los(x, z, target.x, target.z)) continue;
    const fuel = proposal.intake ? input.fuel.filter(([bx, bz]) =>
      Math.hypot(bx - target.x, bz - target.z) < .75).length : 0;
    const score = Math.cos(angle - heading) + .05 * Math.min(fuel, 8);
    if (!best || score > best.score) best = { ...target, score };
  }
  return best;
}

export class DrivePlanner {
  constructor({ analog = false, solo = false, feed = false, soloPlanner = null,
    headingBudget = DEFAULT_HEADING_BUDGET, headingTurnRate = FRSIM_HEADING_TURN_RATE,
    analogTurnRate, crossings = false, hopperSpikes = false } = {}) {
    this.analog = analog;
    this.spikes = hopperSpikes ? new HopperSpikes() : null;
    this.crossings = crossings;
    this.solo = soloPlanner ?? (solo || feed ? new SoloPlanner({ feed }) : null);
    this.load = new HopperMemory();
    this.previous = null;
    this.crossing = null;
    this.escape = null;
    this.progress = null;
    this.blocked = new Map();
    this.bumpRetry = null;
    this.recovery = null;
    this.stallTries = [];
    this.trenchApproach = new Map();
    this.lastTime = null;
    this.volley = null;
    this.refill = null;
    this.unstick = null;
    this.headingAnchor = null;
    this.headingBudget = headingBudget;
    this.headingTurnRate = headingTurnRate;
    this.analogTurnRate = analogTurnRate;
  }

  estimateHeading(input, time) {
    const keys = input.turn_key_s;
    if (!this.solo?.feed || !this.headingBudget || input.drive_frame === 'robot' || !keys) return input;
    const atHome = input.inside_blue_zone === true && input.position_x_m < Field.allianceLineX(BLUE) - .20
      && (input.position_source === 'field_tags' || input.position_source === 'tracked_tag');
    if (!atHome || !Number.isFinite(keys.j) || !Number.isFinite(keys.l)) {
      this.headingAnchor = null;
      return input;
    }
    if (Number.isFinite(input.yaw_rad)) {
      // Vision's turn estimate is tied to the marker it last trusted, yaw_age_s ago.
      const priorAge = input.yaw_source === 'turn_estimate' ? input.yaw_age_s ?? 1.6 : 0;
      this.headingAnchor = { time: time - priorAge, yaw: input.yaw_rad, keys };
    }
    const anchor = this.headingAnchor;
    if (!anchor || input.phase !== 'endgame' || Number.isFinite(input.yaw_rad)) return input;
    const left = keys.j - anchor.keys.j, right = keys.l - anchor.keys.l;
    const age = time - anchor.time;
    // Small, measured turns on flat home carpet can keep a visually anchored
    // heading usable while 4414's rail is hidden. Crossings clear the anchor.
    if (age > 22 || left < 0 || right < 0 || left + right > this.headingBudget) return input;
    const projected = anchor.yaw + this.headingTurnRate * (left - right);
    const pickup_heading = { yaw_rad: Math.atan2(Math.sin(projected), Math.cos(projected)),
      source: 'turn_key_estimate', age_s: age };
    return { ...input, pickup_heading };
  }

  observe(input) {
    const time = input.capture_s ?? (this.lastTime === null ? 0 : this.lastTime + 1 / 6);
    const gap = this.lastTime === null ? 0 : time - this.lastTime;
    const dt = clamp(gap, 0, .28);
    this.lastTime = time;
    if (this.solo?.feed && gap > .70) {
      this.crossing = this.progress = this.unstick = this.previous = this.recovery = null;
      if (gap > 1.5) this.bumpRetry = null;
    }
    if (this.spikes) input = this.spikes.filter(input, time);
    input = this.estimateHeading(input, time);
    const load = this.load.update({ ...input, capture_s: time }, this.previous, dt);
    return { ...input, capture_s: time,
      observed_hopper_fill: input.hopper_fill,
      hopper_fill: load.policyFill,
      remembered_fill: load.estimate, carrying_fuel: load.carrying, trench_open: load.trenchOpen,
      trip_loaded: load.tripLoaded, trip_intake_s: Math.round(load.tripIntake * 100) / 100,
      bounded_fill: load.boundedFill == null ? null : Math.round(load.boundedFill * 1000) / 1000 };
  }

  stalled(x, z, time, wantsMove) {
    if (!this.progress || time - this.progress.seen > .55 || !wantsMove
        || Math.hypot(x - this.progress.x, z - this.progress.z) > .27) {
      this.progress = { x, z, since: time, seen: time };
    }
    this.progress.seen = time;
    return wantsMove && time - this.progress.since >= .72;
  }

  /**
   * Any plan pushing into a BUMP or TRENCH without moving backs off, squares up and tries again
   * with a run-up. Every second attempt crosses the other way round, in case the chassis is what
   * catches. The drive planner's own bump crossings and trench exits keep their recovery.
   */
  recoverStall(x, z, yaw, time, goal, stalled, speed) {
    const r = this.recovery;
    if (r && (time >= r.until || (x - r.gate) * r.away < -span)) this.recovery = null;
    if (!this.recovery) {
      if (!stalled || this.crossing || !Number.isFinite(yaw)) return null;
      const gate = wallX.find(g => Math.abs(x - g) <= span + .25);
      if (gate == null || Math.abs(z) < HUB.size / 2 + .08) return null;
      if (!((gate - x) * goal.vx > 0) || Math.abs(goal.vx) < .45 * speed) return null;
      const tries = this.stallTries.filter(t => t.gate === gate && time - t.at < 8);
      this.stallTries = [...tries, { gate, at: time }];
      const square = Math.abs(wrap(yaw)) < Math.PI / 2 ? 0 : Math.PI;
      const trench = nearTrench(x, z, FUNNEL_REACH);
      this.recovery = { gate, away: Math.sign(x - gate) || -Math.sign(goal.vx), toward: Math.sign(goal.vx),
        lane: trench ? trench.z : z, heading: tries.length % 2 ? square + Math.PI : square,
        backUntil: time + STALL_BACKOFF_S, until: time + STALL_BACKOFF_S + STALL_HOLD_S, attempt: tries.length + 1 };
      this.progress = null;
    }
    const rec = this.recovery;
    const omega = clamp(3.2 * wrap(rec.heading - yaw), -2.8, 2.8);
    const vz = clamp(2.4 * (rec.lane - z), -.9, .9);
    if (time < rec.backUntil) {
      return { reason: `stall_backoff_${rec.attempt}`, goal: { vx: rec.away * .62 * speed, vz, omega,
        intake: false, shoot: false, pass: false, outtake: false } };
    }
    // Re-approach square to the obstacle at speed: the plan keeps its intake and shooting.
    return { reason: 'stall_reapproach', goal: { vx: rec.toward * Math.max(Math.abs(goal.vx), .85 * speed), vz, omega } };
  }

  /** Line up on a TRENCH lane, square to it, before the chassis reaches the opening. */
  funnelIntoTrench(x, z, yaw, goal, speed) {
    const opening = nearTrench(x, z, FUNNEL_REACH);
    if (!opening || !((opening.x - x) * goal.vx > 0) || Math.abs(goal.vx) < .3 * speed) return null;
    const offset = opening.z - z;
    const outside = Math.abs(x - opening.x) - opening.hx;
    const square = Number.isFinite(yaw) ? (Math.abs(wrap(yaw)) < Math.PI / 2 ? 0 : Math.PI) : null;
    const skew = square == null ? 0 : wrap(square - yaw);
    const out = { vz: clamp(2.6 * offset, -1.2, 1.2) };
    if (square != null && Math.abs(skew) > .04) out.omega = clamp(3.2 * skew, -2.8, 2.8);
    // The front bumper (about 0.40 m ahead of the centre) is still short of the opening and the
    // chassis is off the lane or skewed: slow down until lined up. Once it is entering, hold the lane.
    if (outside > .40 && outside < .95 && (Math.abs(offset) > .10 || Math.abs(skew) > .12)) out.vx = goal.vx * .35;
    return { reason: 'trench_funnel', goal: out };
  }

  finishVolley(robot, proposal, input, nav) {
    const time = input.capture_s, score = input.scores.blue;
    if (this.previous?.shoot && score != null && input.hub_lights.blue) {
      this.volley ??= { score, lastGain: time, gained: 0 };
      if (score > this.volley.score) {
        this.volley.gained += score - this.volley.score;
        this.volley.score = score;
        this.volley.lastGain = time;
      }
    } else {
      this.volley = null;
    }

    const { x, z } = robot.pos;
    const quiet = this.volley && this.volley.gained >= 8 && time - this.volley.lastGain >= 2.6;
    if (!this.refill && quiet && (input.score_age_s ?? Infinity) < 1.6 && input.hub_lights.blue
        && proposal.shoot && this.load.lowFor >= .80 && this.load.floor < .13) {
      const target = pickupTarget(x, z, input.fuel, nav);
      if (target) this.refill = { ...target, expires: time + 1.8 };
    }
    if (this.refill && (time > this.refill.expires || Math.hypot(x - this.refill.x, z - this.refill.z) < .46)) {
      this.refill = null;
    }
    if (!this.refill) return null;
    const move = toward(x, z, this.refill, .75 * robot.cfg.drive.maxSpeed);
    return { ...proposal, ...move, intake: true, shoot: false, pass: false, outtake: false };
  }

  command(robot, proposal, input) {
    const { x, z } = robot.pos;
    const time = input.capture_s;
    const speed = robot.cfg.drive.maxSpeed;
    const mouth = nearTrench(x, z, .19);
    const approach = nearTrench(x, z, 1.12);
    if (approach && !mouth) this.trenchApproach.set(approach.x, [Math.sign(x - approach.x), time]);
    const localNav = fieldNavigation(input.trench_open);
    const scoreTiming = this.solo?.scoreTiming(robot, input) ?? null;
    if (scoreTiming) input = { ...input, score_timing: scoreTiming };
    const soloPlan = this.solo?.choose(robot, proposal, input);
    const pickupTurn = turnForPickup(robot, input, soloPlan);
    if (pickupTurn != null) soloPlan.command.omega = pickupTurn;
    if (soloPlan) proposal = { ...proposal, pass: false, outtake: false, ...soloPlan.command };
    const destination = soloPlan?.target;
    const keepHome = Boolean(this.solo?.feed && input.inside_blue_zone && soloPlan?.command.shoot);
    const fuelRun = soloPlan ? null : this.finishVolley(robot, proposal, input, localNav);
    if (fuelRun) proposal = fuelRun;
    const v = Math.hypot(proposal.vx, proposal.vz);
    const stalled = this.stalled(x, z, time, v > .36 || Boolean(this.crossing));
    let goal = { ...proposal };
    const reasons = soloPlan ? [soloPlan.kind] : fuelRun ? ['refill_after_volley'] : [];
    if (this.escape && (Math.abs(x - this.escape.gate) >= span || time - this.escape.start > 2.2)) {
      this.escape = null;
    }
    if (!this.escape && mouth && !input.starting_exit && (!input.trench_open || stalled || (v < .43 && !this.crossing))) {
      const entered = this.trenchApproach.get(mouth.x);
      const side = (entered && time - entered[1] < 2.4 && (!input.trench_open || stalled) ? entered[0] : null)
        || Math.sign(x - mouth.x) || Math.sign(proposal.vx) || 1;
      this.escape = { gate: mouth.x, side, start: time };
      if (!input.trench_open || stalled) this.blocked.set(mouth.x, time + 8);
      this.crossing = null;
    }
    if (this.escape) {
      const { side } = this.escape;
      goal.vx = side * .67 * speed;
      goal.vz = 0;
      goal.omega = 0;
      goal.intake = false;
      reasons.push('trench_straight_exit');
    } else if (soloPlan?.drive_crossing) {
      // Keep the adaptive planner's lane between its entry and exit waypoints.
      // The obstacle guard below still checks the drive command.
      this.crossing = null;
    } else {
      const gate = this.crossing?.gate ?? wallX.find(g => Math.abs(x - g) <= 2.5 && (
        destination ? (x - g) * (destination.x - g) < 0 && Math.abs(destination.x - g) > .62
          : (g - x) * proposal.vx > .38));
      const clear = input.trench_open && !(gate != null && this.blocked.get(gate) > time);
      const nav = fieldNavigation(clear);
      let plan = this.crossing;
      const done = plan && (plan.backing
        ? (x - plan.nearX) * plan.side >= -.13 || time > plan.backing
        : (x - plan.farX) * plan.side < .10 || time - plan.started > 5.);
      const retarget = plan && !plan.entered && destination && (destination.x - plan.gate) * plan.side > .1;
      if (plan && (done || retarget || keepHome)) {
        if (plan.backing) this.bumpRetry = { gate: plan.gate, z: plan.z, until: time + 5. };
        plan = null;
        this.crossing = null;
      }
      if (plan && !plan.entered && proposal.vx * plan.side > .7) {
        if (plan.reversing == null) plan.reversing = time;
        if (time - plan.reversing >= .63) plan = null;
      } else if (plan) {
        plan.reversing = null;
      }
      const crossingIntent = destination ? (x - gate) * (destination.x - gate) < 0 : (gate - x) * proposal.vx > .38;
      if (!plan && !keepHome && gate != null && Math.abs(x - gate) >= .18 && crossingIntent) {
        const desired = destination?.z ?? clamp(z + proposal.vz * .5, -HALF_W + .52, HALF_W - .52);
        const wantsBump = destination && Math.abs(Math.abs(desired) - bumpZ) < .25;
        if (wantsBump || (!clear && Math.abs(desired) >= 2.62 && (input.carrying_fuel || this.blocked.get(gate) > time))) {
          const avoidZ = this.bumpRetry?.gate === gate && this.bumpRetry.until > time ? this.bumpRetry.z : null;
          const chosen = pickCrossing(x, z, gate, nav, desired, avoidZ);
          if (chosen) plan = { ...chosen, started: time, progressX: x, progressAt: time };
        }
      }
      this.crossing = plan;
      if (plan) {
        const aligned = Math.abs(z - plan.z) < .30;
        const direct = aligned && nav.los(x, z, plan.farX, z);
        plan.entered ||= direct && (x - plan.nearX) * plan.side < .30;
        const approachingExit = this.solo?.feed && (input.velocity_mps?.[0] ?? 0) * plan.side < -.52;
        if ((plan.progressX - x) * plan.side >= .19 || approachingExit) {
          plan.progressX = x;
          plan.progressAt = time;
        }
        if (!plan.backing && plan.entered && time - plan.progressAt >= 1.0) plan.backing = time + 1.45;
        if (plan.backing) {
          Object.assign(goal, { vx: plan.side * .85 * speed, vz: 0, omega: 0, intake: false, pass: false });
          reasons.push('bump_backout');
        } else if (direct) {
          Object.assign(goal, { vx: -plan.side * speed, vz: 0, omega: 0 });
          reasons.push('committed_bump_crossing');
          if (!plan.entered) plan.progressAt = time;
        } else {
          const target = { x: plan.entered ? plan.farX : plan.nearX, z: plan.z };
          const next = nav.plan(x, z, target.x, target.z).find(p => Math.hypot(p.x - x, p.z - z) > .16) ?? target;
          Object.assign(goal, toward(x, z, next, speed * .79));
          reasons.push('committed_bump_crossing');
          if (!plan.entered) plan.progressAt = time;
        }
      } else if (!proposal.shoot && v > .32 * speed && v < .66 * speed) {
        const ahead = [x + 1.06 * proposal.vx / v, z + 1.06 * proposal.vz / v];
        if (!input.fuel.some(p => Math.hypot(p[0] - ahead[0], p[1] - ahead[1]) < .71)
            && nav.los(x, z, x + 1.55 * proposal.vx / v, z + 1.55 * proposal.vz / v)) {
          const pace = (this.solo?.feed ? .83 : .67) * speed / v;
          goal.vx *= pace;
          goal.vz *= pace;
          reasons.push('open_field_pace');
        }
      }
      input = { ...input, trench_open: clear };
    }
    if (this.crossings && !this.escape) {
      const recovery = this.recoverStall(x, z, robot.yaw, time, goal, stalled, speed);
      const guided = recovery ?? this.funnelIntoTrench(x, z, robot.yaw, goal, speed);
      if (guided) {
        Object.assign(goal, guided.goal);
        reasons.push(guided.reason);
      }
    }
    const options = { escape: this.escape?.side, analog: this.analog,
      feed: soloPlan?.kind === 'feed_stockpile', keepHome, scoreTiming,
      keyboardTurnRate: this.analog ? this.analogTurnRate : this.solo?.feed ? keyboardTurnRate : undefined };
    let control = keyboardCommand(robot, goal, input, options);
    if (this.unstick && (time >= this.unstick.until || Math.hypot(this.unstick.x - x, this.unstick.z - z) < .40)) {
      this.unstick = null;
    }
    if (this.escape || this.crossing || soloPlan?.drive_crossing || (goal.shoot && !keepHome) || v < .45) {
      this.unstick = null;
    } else {
      const nav = fieldNavigation(input.trench_open);
      if (!this.unstick && stalled && (control.reasons.includes('no_clear_motion') || (this.solo?.feed
          && input.velocity_mps && Math.hypot(...input.velocity_mps) < .32 && v > 1.1))) {
        const target = clearOfBlockage(x, z, goal, input, nav);
        if (target) this.unstick = { ...target, until: time + .70 };
      }
      if (this.unstick && nav.los(x, z, this.unstick.x, this.unstick.z)) {
        const move = toward(x, z, this.unstick, .56 * speed);
        const trial = keyboardCommand(robot, { ...goal, ...move }, input, options);
        if (Math.hypot(trial.executed.vx, trial.executed.vz) > .35) {
          control = trial;
          reasons.push('stalled_drive_escape');
        }
      }
    }
    if (pickupTurn != null && control.turn) reasons.push('turn_at_visible_pickup');
    this.previous = control.executed;
    return { ...control, solo_plan: soloPlan ?? null, score_timing: scoreTiming, reasons: [...reasons, ...control.reasons], route: this.crossing ? {
      lane_z_m: this.crossing.z, crossing_x_m: this.crossing.gate, type: 'bump',
    } : null };
  }
}

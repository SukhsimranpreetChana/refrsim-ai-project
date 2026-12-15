import { BLUE, BUMP, HALF_W, HUB, TRENCH } from '../../js/constants.js';
import { Field } from '../../js/field.js';
import { underTrench } from '../../js/nav.js';
import { feedLane, fieldNavigation } from './frsim-controls.mjs';
import { FuelMap } from './frsim-fuel-map.mjs';
import { scoringWindow, sweepCandidates } from './frsim-solo-planner.mjs';

const line = Field.allianceLineX(BLUE);
const hubX = Field.hubCenter(BLUE).x;
const bumpLane = (HUB.size + BUMP.width) / 2;
const trenchLane = HALF_W - TRENCH.clearWidth / 2;
const trenchEnd = hubX + TRENCH.depth / 2;
const fieldSide = hubX + 1.27;
const homeSide = line - .68;
const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
const angleError = (a, b) => Math.atan2(Math.sin(a - b), Math.cos(a - b));
const stopped = { vx: 0, vz: 0, omega: 0, intake: false, shoot: false, pass: false, outtake: false };
const byDistance = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
const frameLead = input => clamp((input.frame_age_ms ?? 0) / 1000, 0, .18);
// The AUTO opening runs its intake from the diagonal on and reaches the centre pile ~0.6 s later, so
// 2.7 s of intake is ~2 s in the pile: what the expert spent filling to ~100 FUEL.
export const AUTO_FULL_INTAKE_S = 2.7;
// The AUTO clock at which the opening turns home whatever it holds (4.6 s into AUTO).
export const AUTO_RETURN_CLOCK_S = 15.4;

function face(robot, input, yaw) {
  const heading = robot.yaw + frameLead(input) * clamp(input.omega_rad_s ?? 0, -4.8, 4.8);
  return Number.isFinite(input.yaw_rad) ? clamp(3.8 * angleError(yaw, heading), -3.25, 3.25) : 0;
}

function drive(robot, target, speed, input) {
  const lead = frameLead(input);
  const [vx, vz] = input.velocity_mps ?? [0, 0];
  const dx = target.x - robot.pos.x - lead * vx, dz = target.z - robot.pos.z - lead * vz;
  const gain = Math.min(3.9, speed / Math.max(.02, Math.hypot(dx, dz)));
  return { vx: dx * gain, vz: dz * gain };
}

function pathDrive(robot, target, speed, nav, input) {
  const { x, z } = robot.pos;
  if (nav.los(x, z, target.x, target.z)) return drive(robot, target, speed, input);
  const next = nav.plan(x, z, target.x, target.z).find(point => byDistance(robot.pos, point) > .23);
  return next ? drive(robot, next, speed, input) : stopped;
}

function loadedReturnLane(robot) {
  const nav = fieldNavigation(false);
  let best = null;
  for (const z of [bumpLane, -bumpLane]) {
    const cost = nav.distance(robot.pos.x, robot.pos.z, fieldSide, z);
    if (!best || cost < best.cost) best = { z, cost, aligned: false };
  }
  return best;
}

function returnLoaded(robot, input, lane, speed) {
  const { x, z } = robot.pos;
  const near = { x: fieldSide, z: lane.z };
  const finish = { x: line - 1.22, z: lane.z };
  if (x < fieldSide + .32 && Math.abs(z - lane.z) < .27) lane.aligned = true;
  if (lane.aligned) {
    return { target: finish, travel: { vx: -clamp(4.0 * (x - finish.x), 0, speed),
      vz: clamp(4.0 * (lane.z - z), -.56, .56), omega: 0 } };
  }
  const travel = pathDrive(robot, near, speed * .93, fieldNavigation(false), input);
  return { target: near, travel: { ...travel, omega: face(robot, input, Math.PI) } };
}

function fuelAhead(pos, fuel, vx, vz, range, width) {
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

export class LiveCycles {
  constructor(speed, params = null) {
    this.speed = speed;
    // Dark-shift pile thresholds; the defaults are the values the 549-point controller used.
    this.pile = { seek: params?.pile_seek ?? false, minFuel: params?.pile_min_fuel ?? 28,
      margin: params?.pile_margin ?? 17 };
    // With always_shoot the hopper stays light in dark shifts, so the TRENCH-lane push can run again
    // after each one ends, for smaller piles. The expert pushed most of its carpet FUEL home that way,
    // intake first with under 20 FUEL aboard; ours pushed by accident while carrying 60 or more.
    this.repeatPush = params?.always_shoot ?? false;
    this.pushAgainAt = -Infinity;
    this.fuel = new FuelMap();
    // fuel_world: the route sets this to the FUEL world model's points each frame, in place of the camera map.
    this.worldPoints = null;
    this.volley = null;
    this.pickup = null;
    this.push = null;
    this.pushedPhase = null;
    this.pickupAfter = -Infinity;
    this.volleyAfter = -Infinity;
    this.intakeOn = null;
    this.releaseUntil = -Infinity;
    this.lastTurn = 0;
    this.lastFrame = null;
    this.rejoin = null;
    this.opening = null;
    this.stockpile = null;
    this.shiftVolley = null;
  }

  choose(robot, input, replay, startSide = null) {
    const { phase, capture_s: now } = input;
    const { x } = robot.pos;
    const active = input.hub_lights.blue === true;
    const inside = input.inside_blue_zone === true;
    const window = scoringWindow(input);
    if (!window || replay.reasons?.includes('expert_loaded_trench')) return null;

    const fill = Math.max(input.hopper_fill ?? 0, input.remembered_fill ?? 0);
    if (phase === 'auto') return this.openingTrip(robot, input, startSide, input.bounded_fill ?? fill, window.close,
      { referenceTime: replay.solo_plan?.reference_time_s, intakeSeconds: input.trip_intake_s });
    const off = input.hub_lights.blue === false && /^shift[1-4]$/.test(phase)
      && (input.hub_lights.red === true || this.stockpile?.phase === phase);
    if (off) return this.bankFuel(robot, input, replay, fill, window.open);
    const reserve = this.stockpile;
    this.stockpile = null;
    this.push = null;
    if (active && reserve?.returning && reserve.lane && x > homeSide) {
      const { target, travel } = returnLoaded(robot, input, reserve.lane, this.speed);
      // Keep the loaded return across the shift boundary, even when the replay is elsewhere.
      this.stockpile = reserve;
      return { kind: 'return_with_reserve', target, command: { ...stopped, ...travel } };
    }
    if (active && inside && reserve?.parked && x < homeSide + .28) {
      this.shiftVolley = { phase, until: now + .68 };
    }
    if (active && inside && this.shiftVolley?.phase === phase && now <= this.shiftVolley.until) {
      return { kind: 'score_reserved_load', target: robot.pos, command: { ...stopped, shoot: true } };
    }
    this.shiftVolley = null;
    if (active && inside && (this.volley || replay.executed.shoot) && phase !== 'endgame') {
      const shot = this.finishLoad(robot, input, fill, replay.executed);
      if (shot) return shot;
    } else {
      this.volley = null;
    }

    const seconds = window.close - (input.clock_age_s ?? 0);
    const lastPickup = phase === 'endgame' && seconds <= 5.4 && (input.observed_hopper_fill ?? 1) < .13;
    const missed = (replay.solo_plan?.route_error_m ?? 0) > .92 || Math.hypot(replay.executed.vx, replay.executed.vz) < .55;
    const atHome = active && inside && x < line - .50 && fill < .34
      && (missed || this.pickup) && (phase !== 'endgame' || lastPickup);
    if (!atHome || seconds < 2.7) {
      this.pickup = null;
      return null;
    }
    if (this.pickup && (this.pickup.phase !== phase || now > this.pickup.until
        || byDistance(robot.pos, this.pickup) < .30)) {
      this.pickup = null;
      this.pickupAfter = now + 2.1;
    }
    if (!this.pickup && now >= this.pickupAfter) {
      const nav = fieldNavigation(input.trench_open);
      const visible = { ...input, fuel: (this.worldPoints ?? this.fuel.points) };
      const maxRun = lastPickup ? 1.60 : Math.min(4.15, (seconds - 1.4) * 1.62);
      const best = sweepCandidates(robot, visible, nav, true, -7.70, line - .68, true, { maxRun })[0];
      const onRoute = fuelAhead(robot.pos, (this.worldPoints ?? this.fuel.points), replay.executed.vx, replay.executed.vz, maxRun, .53);
      if (best && best.fuel >= Math.max(lastPickup ? 11 : 21, onRoute + 12)) {
        this.pickup = { ...best, phase, until: now + clamp(byDistance(robot.pos, best) / 1.45 + .45, 1.1, 2.8) };
      }
    }
    if (!this.pickup) return null;
    const target = this.pickup;
    const omega = face(robot, input, target.face);
    const steering = Math.abs(omega) > 1.7;
    const speed = steering ? .96 : 1.86;
    const shoot = fill >= .16 && !steering;
    return { kind: 'sweep_visible_fuel', target, expected_fuel: target.fuel, remembered_fuel: this.fuel.remembered,
      command: { ...stopped, ...drive(robot, target, speed, input), omega, intake: true, shoot } };
  }

  openingTrip(robot, input, side, fill, seconds, { referenceTime, observedExit = false, intakeSeconds = null }) {
    const { x, z } = robot.pos;
    if (!side || this.opening?.mode === 'finished') return null;
    // Drive straight until the whole chassis is out from under the arm, then start. Live, the opening
    // started in 18 of 20 matches, 1 s into AUTO at x ~ -2.4 by the wall. The simulator's robot is
    // seen at once and turns inward sooner, so the old start (route time 0.96-1.95 s, still by the
    // wall, not yet turning in) never came and it replayed the route's own opening instead.
    if (!this.opening) {
      const early = observedExit || (Number.isFinite(referenceTime) && referenceTime <= 1.95);
      if (!early || x < trenchEnd + .44 || z * side < 1.2 || x > -.48) return null;
    }
    this.opening ??= { mode: 'diagonal', column: -.28 };
    const plan = this.opening;
    if (plan.mode === 'diagonal' && x >= -1.0 && z * side <= 2.27) {
      // Choose a longitudinal stripe through the main FUEL pile before turning across it.
      const stripe = [-.72, -.38, -.08].map(column => ({ column, count: (this.worldPoints ?? this.fuel.points).filter(([bx, bz]) =>
        Math.abs(bx - column) < .54 && (z - bz) * side >= .17 && bz * side > -2.68).length }));
      plan.column = stripe.reduce((a, b) => a.count > b.count + 5 ? a : b).column;
      plan.mode = 'sweep';
    }
    // With the intake time known (the drive planner counts it), the robot stays ~0.5 s longer: it
    // reaches the pile ~0.8 s after the expert, whose run had 91 FUEL 3 s into AUTO and 101 at 4 s.
    const counted = Number.isFinite(intakeSeconds);
    const full = plan.mode === 'sweep' && (fill >= .84 || (counted && intakeSeconds >= AUTO_FULL_INTAKE_S));
    const deadline = observedExit ? 14.5 : counted ? AUTO_RETURN_CLOCK_S : 15.85;
    if ((plan.mode === 'diagonal' || plan.mode === 'sweep') && (z * side <= -2.25 || full || seconds <= deadline)) {
      plan.mode = 'return';
      plan.lane = loadedReturnLane(robot);
    }
    if (plan.mode === 'return') {
      if (x <= line - .75 && input.inside_blue_zone === true) {
        plan.mode = 'finished';
        return null;
      }
      const { target, travel } = returnLoaded(robot, input, plan.lane, this.speed);
      return { kind: 'auto_return_over_bump', target, command: { ...stopped, ...travel } };
    }
    const diagonal = plan.mode === 'diagonal';
    const target = diagonal ? { x: -.50, z: side * 1.96 } : { x: plan.column, z: -side * 2.55 };
    const targetYaw = diagonal ? side * .61 : side * Math.PI / 2;
    const nav = fieldNavigation(true);
    return { kind: diagonal ? 'auto_diagonal' : 'auto_midfield_sweep', target,
      command: { ...stopped, ...pathDrive(robot, target, diagonal ? this.speed : this.speed * .86, nav, input),
        omega: face(robot, input, targetYaw), intake: true } };
  }

  bankFuel(robot, input, replay, fill, left) {
    const { phase, capture_s: now } = input;
    const { x, z } = robot.pos;
    const seconds = left - (input.clock_age_s ?? 0);
    if (this.stockpile?.phase !== phase) {
      this.stockpile = { phase, lane: null, sweep: null, reserving: false, returning: false, sweepAfter: now };
      this.pickup = null;
      this.push = null;
    }
    const bank = this.stockpile;
    const planned = replay.solo_plan;
    const gap = planned?.route_error_m ?? Infinity;
    const visible = { ...input, fuel: (this.worldPoints ?? this.fuel.points) };
    const returnDistance = Math.min(...[-bumpLane, bumpLane].map(lane =>
      Math.hypot(Math.max(0, x - fieldSide), z - lane) + Math.max(0, Math.min(x, fieldSide) - homeSide)));
    const returnTime = returnDistance / (.72 * this.speed) + .52;
    if (!bank.reserving && seconds <= Math.max(3.10, returnTime + (fill < .47 ? 1.53 : .65))) {
      bank.reserving = true;
      bank.sweep = bank.lane = this.push = null;
    }
    if (!bank.reserving && replay.executed.shoot && replay.reasons.includes('shot_after_close')) return null;

    if (bank.reserving && (bank.returning || bank.parked) && input.inside_blue_zone === true && x < homeSide + .30) {
      bank.returning = false;
      bank.parked = true;
      const nav = fieldNavigation(false);
      const pile = fill < .58 && seconds > 1.60
        ? sweepCandidates(robot, visible, nav, true, -7.70, homeSide, true,
          { maxRun: Math.min(2.45, seconds * 1.5) })[0] : null;
      if (pile && pile.fuel >= 14) {
        return { kind: 'finish_packing_at_home', target: pile, expected_fuel: pile.fuel,
          command: { ...stopped, ...drive(robot, pile, 1.75, input), omega: face(robot, input, pile.face), intake: true } };
      }
      return { kind: 'hold_reserve', target: robot.pos, command: stopped };
    }
    const missingReturn = input.inside_blue_zone !== true
      && (gap > 1.75 || (seconds <= 1.18 && replay.executed.vx >= -.48));
    if (bank.reserving && (bank.returning || (missingReturn && seconds <= returnTime + .50))) {
      if (!bank.returning) {
        bank.returning = true;
        bank.lane = loadedReturnLane(robot);
      }
      const { target, travel } = returnLoaded(robot, input, bank.lane, this.speed);
      return { kind: 'return_with_reserve', target, return_lead_s: returnTime, command: { ...stopped, ...travel } };
    }

    const safeFeed = input.hub_lights.red === true && this.canFeed(robot, input);
    if (!bank.reserving && (this.push || !safeFeed || fill < .16)) {
      const push = this.pushHome(robot, input, seconds);
      if (push) return push;
    }
    if (bank.sweep && (now >= bank.sweep.until || byDistance(robot.pos, bank.sweep) < .32 || fill >= .76)) {
      bank.sweep = null;
      bank.sweepAfter = now + 1.5;
    }
    const offRoute = gap > 1.35 || (bank.reserving && fill < .30) || (this.pile.seek && !bank.reserving);
    if (!bank.sweep && offRoute && now >= bank.sweepAfter
        && x > fieldSide + .10 && fill < (bank.reserving ? .74 : .54)) {
      const nav = fieldNavigation(false);
      const maxRun = bank.reserving ? clamp((seconds - returnTime - .42) * 2.5, .82, 2.5) : 3.85;
      const accept = point => bank.reserving || feedLane(point.x, point.z);
      const best = sweepCandidates(robot, visible, nav, false, fieldSide + .06, 2.65, true, { maxRun, accept })[0];
      const alongRoute = fuelAhead(robot.pos, (this.worldPoints ?? this.fuel.points), replay.executed.vx, replay.executed.vz, maxRun, .53);
      if (best && best.fuel >= Math.max(bank.reserving ? 15 : this.pile.minFuel,
        alongRoute + (bank.reserving ? 9 : this.pile.margin))) {
        bank.sweep = { ...best, until: now + clamp(byDistance(robot.pos, best) / 2.05 + .33, .90, 2.2) };
      }
    }
    const target = bank.sweep;
    if (!target) {
      const followingPassLane = replay.executed.pass && replay.reasons.includes('expert_feed_corridor')
        && (Math.abs(z) > .72 || x > -1.38);
      if (!bank.reserving && followingPassLane) return null;
      const pass = !bank.reserving && safeFeed;
      if (replay.executed.pass === pass && !replay.executed.shoot) return null;
      return { kind: bank.reserving ? 'pack_hopper' : 'feed_stockpile', target: planned?.target ?? robot.pos,
        reuseMotion: true, command: { ...replay.executed, pass, shoot: false } };
    }
    const omega = face(robot, input, target.face);
    const pace = Math.abs(omega) > 2.35 ? 1.90 : 2.88;
    const travel = drive(robot, target, pace, input);
    return { kind: bank.reserving ? 'pack_hopper' : 'feed_stockpile', target, expected_fuel: target.fuel, return_lead_s: returnTime,
      command: { ...stopped, ...travel, omega, intake: !underTrench(x, z, .34), pass: !bank.reserving && safeFeed } };
  }

  canFeed(robot, input) {
    const { x, z } = robot.pos;
    return input.inside_blue_zone === false && x > hubX + .64 && !underTrench(x, z, .30)
      && (Math.abs(z) < HALF_W - TRENCH.clearWidth || x > trenchEnd + 1.48) && feedLane(x, z);
  }

  finishLoad(robot, input, fill, replay) {
    const { x, z } = robot.pos;
    const { capture_s: now, phase } = input;
    const distance = Math.hypot(x - hubX, z);
    const speed = Math.hypot(...(input.velocity_mps ?? [0, 0]));
    const readableScore = (input.score_age_s ?? Infinity) < 2.6;
    const tally = input.scores.blue;
    const intendedSpeed = Math.hypot(replay.vx, replay.vz);
    if (this.volley && this.volley.phase !== phase) this.volley = null;
    if (!this.volley && now >= this.volleyAfter && fill >= (phase === 'transition' ? .26 : .48)
        && x <= line - .72 && distance >= 1.7 && distance <= 5.65 && speed <= .85
        && intendedSpeed < (phase === 'transition' ? .95 : .62)) {
      this.volley = { phase, start: now, lastGain: now, tally };
    }
    const volley = this.volley;
    if (!volley) return null;
    if (readableScore && (volley.tally == null || tally > volley.tally)) {
      volley.tally = tally;
      volley.lastGain = now;
    }
    const elapsed = now - volley.start;
    const quiet = now - volley.lastGain;
    if (elapsed >= 3.1 || (elapsed >= .65 && intendedSpeed > 1.35)
        || (elapsed >= 1.6 && ((fill < .17 && quiet >= .9) || (quiet >= 2.65 && readableScore)))) {
      this.volley = null;
      this.volleyAfter = now + 1.8;
      return null;
    }
    return { kind: 'hold_scoring_volley', target: robot.pos, command: { ...stopped, shoot: true } };
  }

  pushHome(robot, input, seconds) {
    const now = input.capture_s;
    const nav = fieldNavigation(true);
    const { x, z } = robot.pos;
    if (!input.trench_open || input.carrying_fuel || input.high_hopper_fuel) {
      this.push = null;
      return null;
    }
    if (this.push && (now > this.push.until
        || (this.push.crossing && (x < line - .56 || Math.abs(z - this.push.home.z) > .27)))) {
      this.push = null;
      this.pushAgainAt = now + 3.0;
    }
    const pushAgain = this.pushedPhase !== input.phase || (this.repeatPush && now >= this.pushAgainAt);
    if (!this.push && pushAgain && seconds >= 8.0 && x > fieldSide - .32 && x < .25
        && Number.isFinite(input.yaw_rad)) {
      let best = null;
      for (const lane of [trenchLane, -trenchLane]) {
        const pile = input.fuel.filter(([bx, bz]) => bx >= trenchEnd - .08 && bx <= trenchEnd + 1.75 && Math.abs(bz - lane) < .37);
        if (pile.length < (this.repeatPush ? 12 : 16)) continue;
        const stage = { x: Math.max(...pile.map(([bx]) => bx)) + .62, z: lane };
        const home = { x: line - .70, z: lane };
        const run = nav.distance(x, z, stage.x, stage.z);
        if (run > 2.8 || !nav.los(stage.x, stage.z, home.x, home.z)) continue;
        const value = pile.length / (1.3 + run);
        if (!best || value > best.value) best = { stage, home, value, count: pile.length };
      }
      if (best) {
        this.pickup = null;
        this.pushedPhase = input.phase;
        this.push = { ...best, until: now + 4.65, crossing: false };
      }
    }
    const push = this.push;
    if (!push) return null;
    const turn = face(robot, input, Math.PI);
    const staged = Math.abs(z - push.stage.z) <= .15 && x >= push.stage.x - .26;
    if (staged && Number.isFinite(input.yaw_rad) && Math.abs(turn) < .92) push.crossing = true;
    const target = push.crossing ? push.home : push.stage;
    const speed = push.crossing ? 2.65 : 2.24;
    const travel = push.crossing ? drive(robot, target, speed, input)
      : staged ? stopped : pathDrive(robot, target, speed, nav, input);
    return { kind: 'push_fuel_through_trench', target, expected_fuel: push.count,
      command: { ...stopped, vx: travel.vx, vz: travel.vz, omega: push.crossing ? 0 : turn } };
  }

  shape(robot, input, control) {
    const now = input.capture_s;
    const dt = this.lastFrame === null ? .16 : clamp(now - this.lastFrame, .08, .40);
    if (this.lastFrame !== null && now - this.lastFrame > .62) {
      this.lastTurn = 0;
      this.intakeOn = null;
    }
    this.lastFrame = now;
    const command = { ...control.executed };
    const reasons = [...control.reasons];
    const speed = Math.hypot(command.vx, command.vz);
    const load = input.observed_hopper_fill;
    const purpose = control.solo_plan?.kind;
    if (input.phase === 'auto' && command.vx > 0) {
      command.vx = Math.min(command.vx, Math.max(0, (.06 - robot.pos.x) / .32));
    }
    const nearby = fuelAhead(robot.pos, (this.worldPoints ?? this.fuel.points), command.vx, command.vz, 1.6, .61);
    const actualSpeed = Math.hypot(...(input.velocity_mps ?? [command.vx, command.vz]));
    if (command.intake && !command.outtake) {
      const carryingHome = input.high_hopper_fuel && command.vx < -1.0 && nearby < 3;
      const atPickup = purpose === 'sweep_home_fuel' && control.solo_plan?.target?.bite;
      const atVolley = command.shoot && !atPickup && (speed < .38 || (actualSpeed < .43 && (load ?? 0) > .42 && nearby < 3));
      if (carryingHome || atVolley) {
        command.intake = false;
        reasons.push(atVolley ? 'intake_released_for_volley' : 'intake_released_on_return');
      } else if (now < this.releaseUntil) {
        command.intake = false;
        reasons.push('intake_unjam_release');
      } else {
        this.intakeOn ??= { at: now, fill: load };
        const held = now - this.intakeOn.at;
        const noGain = load == null || this.intakeOn.fill == null || load - this.intakeOn.fill < .07;
        const stalledIntake = actualSpeed < .58 && (nearby >= 3 || (load ?? 0) > .47);
        if ((held >= 1.55 && noGain && stalledIntake) || (held >= 3.6 && noGain && (load ?? 0) > .60)) {
          this.releaseUntil = now + .30;
          command.intake = false;
          reasons.push('intake_unjam_release');
        }
      }
    }
    if (!command.intake) this.intakeOn = null;

    const straight = (command.shoot && Math.min(speed, actualSpeed) < .49) || !Number.isFinite(input.yaw_rad)
      || control.reasons.includes('expert_trench_exit') || purpose === 'hold_scoring_volley';
    const deadReckoning = ['turn_estimate', 'turn_key_estimate'].includes(input.yaw_source);
    const travelTurn = deadReckoning ? 2.85 : 4.45;
    const shootingTurn = deadReckoning ? 1.65 : 2.85;
    const maxTurn = command.shoot ? shootingTurn : travelTurn;
    const request = Math.abs(command.omega) < .36 ? 0 : clamp(command.omega, -maxTurn, maxTurn);
    const turn = straight || request === 0 ? 0 : this.lastTurn + clamp(request - this.lastTurn, -9.5 * dt, 9.5 * dt);
    this.lastTurn = command.omega = Math.abs(turn) < .34 ? 0 : turn;
    if (command.shoot && speed > 2.90) {
      command.vx *= 2.90 / speed;
      command.vz *= 2.90 / speed;
    }
    const keys = control.keys.filter(key => (key !== 'f' || command.intake) && (key !== 'space' || command.shoot || command.pass));
    return { ...control, keys, reasons, turn: command.omega / 4.8, executed: command };
  }
}

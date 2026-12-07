import { BLUE, BUMP, HUB } from '../../js/constants.js';
import { Field } from '../../js/field.js';
import { feedLane, fieldNavigation } from './frsim-controls.mjs';
import { FuelMap } from './frsim-fuel-map.mjs';
import { scoringWindow, sweepCandidates } from './frsim-solo-planner.mjs';

const line = Field.allianceLineX(BLUE);
const hubX = Field.hubCenter(BLUE).x;
const bumpLane = (HUB.size + BUMP.width) / 2;
const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
const angleError = (a, b) => Math.atan2(Math.sin(a - b), Math.cos(a - b));
const stopped = { vx: 0, vz: 0, omega: 0, intake: false, shoot: false, pass: false, outtake: false };
const byDistance = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);

function face(robot, input, yaw) {
  return Number.isFinite(input.yaw_rad) ? clamp(3.8 * angleError(yaw, robot.yaw), -3.25, 3.25) : 0;
}

function drive(robot, target, speed) {
  const dx = target.x - robot.pos.x, dz = target.z - robot.pos.z;
  const gain = Math.min(3.9, speed / Math.max(.02, Math.hypot(dx, dz)));
  return { vx: dx * gain, vz: dz * gain };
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
  constructor(speed) {
    this.speed = speed;
    this.fuel = new FuelMap();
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
  }

  choose(robot, input, replay) {
    const { phase, capture_s: now } = input;
    const { x, z } = robot.pos;
    const active = input.hub_lights.blue === true;
    const inside = input.inside_blue_zone === true;
    const window = scoringWindow(input);
    if (!window || phase === 'auto') return null;

    const fill = Math.max(input.hopper_fill ?? 0, input.remembered_fill ?? 0);
    if (active && inside && (this.volley || replay.executed.shoot) && phase !== 'endgame') {
      const shot = this.finishLoad(robot, input, fill, replay.executed);
      if (shot) return shot;
    } else {
      this.volley = null;
    }

    const stockpile = !active && input.hub_lights.red === true && /^shift[1-4]$/.test(phase);
    if (stockpile && window.open >= 4.8) {
      const push = this.pushHome(robot, input, window.open, replay.executed.pass);
      if (push) return push;
    } else {
      this.push = null;
    }

    const seconds = active ? window.close : window.open;
    const missed = (replay.solo_plan?.route_error_m ?? 0) >= 1.06 || Math.hypot(replay.executed.vx, replay.executed.vz) < .42;
    const lastPickup = phase === 'endgame' && seconds <= 5.4 && (input.observed_hopper_fill ?? 1) < .13;
    const atHome = active && inside && x < line - .50 && fill < .24
      && (phase !== 'endgame' || lastPickup) && (missed || this.pickup);
    const inMidfield = stockpile && !inside && x > hubX + 1.20 && x < 2.15
      && fill < .39 && replay.executed.vx > -.8 && (missed || this.pickup);
    if ((!atHome && !inMidfield) || seconds < (inMidfield ? 6.1 : 2.7)) {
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
      const visible = { ...input, fuel: this.fuel.points };
      const best = sweepCandidates(robot, visible, nav, atHome, hubX + 1.10, 1.82, true)[0];
      const onRoute = fuelAhead(robot.pos, input.fuel, replay.executed.vx, replay.executed.vz, 2.2, .51);
      if (best && best.fuel >= Math.max(atHome ? 9 : 15, onRoute + (atHome ? 7 : 10))
          && byDistance(robot.pos, best) <= (lastPickup ? 1.15 : atHome ? 1.95 : 1.85)) {
        this.pickup = { ...best, phase, until: now + 1.46 };
      }
    }
    if (!this.pickup) return null;
    const target = this.pickup;
    const near = byDistance(robot.pos, target.pickup) < .75;
    const aim = near ? target.face : Math.atan2(z - target.pickup.z, target.pickup.x - x);
    const omega = face(robot, input, aim);
    const steering = Math.abs(omega) > 1.7;
    const speed = (atHome ? 1.70 : 2.45) * (steering && near ? .45 : 1);
    const shoot = atHome && fill >= .16 && !steering;
    const pass = stockpile && Math.abs(omega) < 1.8 && feedLane(x, z) && feedLane(target.x, target.z);
    return { kind: 'sweep_visible_fuel', target, expected_fuel: target.fuel, remembered_fuel: this.fuel.remembered,
      command: { ...stopped, ...drive(robot, target, speed), omega, intake: true, shoot, pass } };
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

  pushHome(robot, input, seconds, alreadyFeeding) {
    const now = input.capture_s;
    const nav = fieldNavigation(false);
    const { x, z } = robot.pos;
    if (this.push && (now > this.push.until || (this.push.crossing && x < line - .56))) {
      this.push = null;
    }
    if (!this.push && !alreadyFeeding && this.pushedPhase !== input.phase && seconds >= 6.7 && x > hubX - .30 && x < 1.8) {
      let best = null;
      for (const lane of [bumpLane, -bumpLane]) {
        const pile = input.fuel.filter(([bx, bz]) => bx >= hubX + .42 && bx <= hubX + 2.12 && Math.abs(bz - lane) < .49);
        if (pile.length < 12) continue;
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
    const staged = Math.abs(z - push.stage.z) <= .27 && x >= push.stage.x - .30;
    if (staged && Math.abs(turn) < 1.60) push.crossing = true;
    const target = push.crossing ? push.home : push.stage;
    const speed = push.crossing ? 2.7 : 2.25;
    const travel = staged && !push.crossing ? stopped : drive(robot, target, speed);
    return { kind: 'push_fuel_home', target, expected_fuel: push.count,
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
    const nearby = fuelAhead(robot.pos, this.fuel.points, command.vx, command.vz, 1.6, .61);
    const actualSpeed = Math.hypot(...(input.velocity_mps ?? [command.vx, command.vz]));
    if (command.intake && !command.outtake) {
      const carryingHome = input.high_hopper_fuel && command.vx < -1.0 && nearby < 3;
      const shooting = command.shoot && (speed < .38 || (actualSpeed < .43 && (load ?? 0) > .42 && nearby < 3));
      if (carryingHome || shooting) {
        command.intake = false;
        reasons.push(shooting ? 'intake_released_for_volley' : 'intake_released_on_return');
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

// Field-relative keyboard controls for a continuous robot command.
import { BLUE, HALF_L, HALF_W, HUB, RED } from '../../js/constants.js';
import { Field } from '../../js/field.js';
import { NavGrid, underTrench } from '../../js/nav.js';

const open = new NavGrid(.43);
const tall = new NavGrid(.43, { trench: false });
export const fieldNavigation = canTrench => canTrench ? open : tall;
const directions = [
  [1, 0, ['w']], [1, 1, ['w', 'd']], [0, 1, ['d']], [-1, 1, ['s', 'd']],
  [-1, 0, ['s']], [-1, -1, ['s', 'a']], [0, -1, ['a']], [1, -1, ['w', 'a']],
];

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

export const GAMEPAD_TURN_RATE = 4.8;

// The camera's forward direction; a bridged frame (PoseBridge) carries the last one seen.
const cameraAxes = input => {
  const forward = input.camera?.basis?.[2] ?? input.camera_forward;
  return forward && [forward[0], forward[2]];
};

// FRSim's sticks do nothing up to this much and scale from there: over 80 live matches (2026-12-16) a drive stick of
// 0.12 moved the robot at 0 m/s, 0.25 at 0.15 of full speed, 0.40 at 0.31 and 0.65 at 0.55-0.59, which is
// (stick - 0.12) / 0.88. Turning is the same, at 5.3 rad/s per unit past it (frsim_world_pose.py turn_rate).
export const STICK_DEADBAND = .12;
export const STICK_TURN_GAIN = 5.3;

/** The stick, 0 to 1, that gives a share of full speed. Under a hundredth it rests. */
export const driveStick = share => share < .01 ? 0 : Math.min(1, STICK_DEADBAND + (1 - STICK_DEADBAND) * share);
/** The turn stick, -1 to 1, that gives a yaw rate in rad/s. */
export const turnStick = omega => Math.abs(omega) < .05 ? 0
  : Math.sign(omega) * Math.min(1, STICK_DEADBAND + Math.abs(omega) / STICK_TURN_GAIN);

/**
 * The executed command as gamepad axes. A glide_s in it goes along: the sticks get there by that time constant
 * (frsim_match_drive.py glided; the simulator's is LiveFlaws.drive). exact: allow for the sticks' dead zone, so the robot moves and turns as fast as
 * asked. The learned driver does; the route and the adaptive controller were tuned live without it.
 */
export function gamepadControl(control, input, robot, maxSpeed, { exact = false } = {}) {
  const { vx, vz, omega, intake, shoot, pass, outtake, glide_s: glide } = control.executed;
  const forward = input.drive_frame === 'robot'
    ? Number.isFinite(input.yaw_rad) && [Math.cos(robot.yaw), -Math.sin(robot.yaw)]
    : cameraAxes(input);
  const length = forward ? Math.hypot(...forward) : 0;
  const [fx, fz] = length > .2 ? forward.map(value => value / length) : [0, 0];
  const reasons = !(length > .2) && Math.hypot(vx, vz) > .15
    ? [...control.reasons, 'drive_axes_unavailable'] : control.reasons;
  let right = clamp((vz * fx - vx * fz) / maxSpeed, -1, 1), ahead = clamp((vx * fx + vz * fz) / maxSpeed, -1, 1);
  const share = Math.hypot(right, ahead);
  if (exact && share > 0) {
    const scale = driveStick(Math.min(1, share)) / share;
    right *= scale;
    ahead *= scale;
  }
  return { ...control, reasons, gamepad: { right, forward: ahead,
    turn: exact ? turnStick(omega) : clamp(omega / GAMEPAD_TURN_RATE, -1, 1), intake, score: shoot || pass, outtake,
    ...(glide ? { glide_s: glide } : {}) } };
}

export function blueBumperEdge(yaw) {
  const reach = Number.isFinite(yaw) ? .40 * Math.abs(Math.cos(yaw)) + .48 * Math.abs(Math.sin(yaw)) : .40;
  return Field.allianceLineX(BLUE) + reach;
}

// FRSim's 4414 only shoots once its trigger has been held about 1.2 s, and spins down within about a
// second of release. In 8 live replays it fired in 16% of frames during a press's first second and in
// 81-88% from 1.5 s on; 38% of the controller's presses were shorter than a second, so their FUEL never
// left (the "brownout" look). The expert holds the trigger nearly all match: it fired in 74% of shift 1,
// 50% of shift 3 and every keyframe of shifts 2 and 4, against our 11-26% in shift 3.
export const SPIN_UP_S = 1.2;
// The clock reading at which the blue HUB lights again after each dark shift.
const DARK_SHIFT_ENDS = { shift1: 105, shift3: 55 };
// Plans that are bringing a load home for the next lit window: passing it away would undo them.
const KEEP_LOAD_PLANS = new Set(['return_with_reserve', 'hold_reserve', 'pack_hopper', 'finish_packing_at_home',
  'full_return', 'play_return', 'auto_return_over_bump', 'light_return']);
// Past this field x a pass flies over the middle of the red half (and near the red HUB).
const FAR_PASS_X = 2.4;
// The dark-shift load estimate: a TELEOP trip gains a median 6.5 FUEL per second of intake (12 replays),
// and the live hopper holds about 110. Passing starts once the robot carries PASS_START_FUEL and stops
// below PASS_STOP_FUEL. Passing from the first second instead sent home FUEL the robot would have carried
// into the lit window: in the simulator it came home with half the load and scored 606 against 633.
const TRIP_FUEL_PER_S = 6.5;
const HOPPER_FUEL = 110;
const PASS_START_FUEL = 45;
const PASS_STOP_FUEL = 12;
// Lead for the arriving pre-spin: a little under the spin-up, so no FUEL leaves before the line.
const ARRIVING_LEAD_S = .9;

/** Seconds until the blue HUB lights again during a dark shift, or Infinity. */
export function secondsToLit(input) {
  if (!Object.hasOwn(DARK_SHIFT_ENDS, input.phase) || input.hub_lights?.blue !== false
      || !Number.isFinite(input.clock_s)) return Infinity;
  return input.clock_s - DARK_SHIFT_ENDS[input.phase] - (input.clock_age_s ?? 0);
}

/**
 * The last stage before the gamepad: keeps the score trigger held while a shot can't be wasted, so the
 * shooter stays spun up. It only adds holds; a shot or pass a plan asked for is never dropped.
 *   hold     inside the zone while the blue HUB is lit, driving or not
 *   pass     outside the zone in a dark shift, once the robot carries a load (PASS_START_FUEL, by intake
 *            time or the bounded reading) and until passUntil seconds before the HUB lights: the load
 *            flies home and the intake keeps collecting, where live the robot carried a full hopper for
 *            63-89% of shift 3 without shooting. A light hopper also fits under the TRENCH arm.
 *   prespin  (prespin > 0) inside the zone in the last prespin seconds before the HUB lights, and
 *            arriving home in a lit window, so the first FUEL leaves as the window opens. The simulator's
 *            shooter spins up in half FRSim's time, so there these shots left early and it lost 9-20
 *            FUEL; whether FRSim's slower spin-up makes them pay is for live matches to show.
 * It releases under a TRENCH arm, while leaving the zone, past FAR_PASS_X and in AUTO.
 */
export class ShotTrigger {
  constructor({ passUntil = 5.0, prespin = 0 } = {}) {
    this.passUntil = passUntil;
    this.prespin = prespin;
    this.unloading = false;
    this.counts = { hold: 0, pass: 0, prespin: 0 };
  }

  apply(robot, input, control) {
    const executed = control?.executed;
    if (!executed || !/^(transition|shift[1-4]|endgame)$/.test(input.phase ?? '')) return control;
    const { x, z } = robot.pos;
    if (!Number.isFinite(x) || !Number.isFinite(z)) return control;
    const load = Math.max(Number.isFinite(input.trip_intake_s) ? input.trip_intake_s * TRIP_FUEL_PER_S : 0,
      Number.isFinite(input.bounded_fill) ? input.bounded_fill * HOPPER_FUEL : 0);
    this.unloading = this.unloading ? load > PASS_STOP_FUEL : load >= PASS_START_FUEL;
    if (executed.shoot || executed.pass) return control;
    const velocity = input.velocity_mps ?? [0, 0];
    const inside = input.inside_blue_zone === true;
    const lit = input.hub_lights?.blue === true;
    const toLit = secondsToLit(input);
    const dark = Number.isFinite(toLit);
    const edge = blueBumperEdge(input.yaw_rad);
    const outward = Math.max(velocity[0], executed.vx);
    const leaving = inside && outward > .45 && x + .26 * outward > edge - .10;
    const inward = Math.min(velocity[0], executed.vx);
    const arriving = !inside && inward < -.5 && x + ARRIVING_LEAD_S * inward < edge - .25;
    const turning = Math.abs(executed.omega ?? 0) > 4.0 || Math.abs(input.omega_rad_s ?? 0) > 4.5;
    const crossingMiddle = Math.abs(z) < .35 && z * (z + .4 * velocity[1]) <= 0;
    const keepLoad = KEEP_LOAD_PLANS.has(control.solo_plan?.kind);
    let reason = null;
    if (underTrench(x, z, .30) || leaving || x > FAR_PASS_X) {
      reason = null;
    } else if (inside && lit) {
      reason = 'hold';
    } else if (this.prespin > 0 && ((inside && toLit <= this.prespin) || (arriving && lit))) {
      reason = 'prespin';
    } else if (!inside && dark && this.unloading && toLit > this.passUntil && !keepLoad && !turning
        && !crossingMiddle && x > edge + .15) {
      reason = 'pass';
    }
    if (!reason) return control;
    this.counts[reason]++;
    if (inside) executed.shoot = true;
    else executed.pass = true;
    if (control.gamepad) control.gamepad.score = true;
    if (Array.isArray(control.keys) && !control.keys.includes('space')) control.keys.push('space');
    control.reasons = [...(control.reasons ?? []), `trigger_${reason}`];
    return control;
  }
}

export function feedLane(x, z, center = false) {
  // Short or misaligned passes near the center can drop into the HUB. With center (center_pass) only the lob's
  // line past the HUB below decides, and the game refuses a pass that would drop into a HUB anyway.
  if (Math.abs(z) < (center ? .35 : 1.12)) return false;
  const targetX = -HALF_L + 1.7, targetZ = (z < 0 ? -1 : 1) * (HALF_W - 1.8);
  if (Math.hypot(targetX - x, targetZ - z) > 9.4) return false;
  return [BLUE, RED].every(side => {
    const hub = Field.hubCenter(side).x;
    if (hub < targetX || hub > x) return true;
    const crossingZ = z + (targetZ - z) * ((x - hub) / (x - targetX));
    return Math.abs(crossingZ) > HUB.size / 2 + .38;
  });
}

export function keyboardCommand(robot, command, input,
  { escape = 0, analog = false, feed = false, keepHome = false, scoreTiming = null, keyboardTurnRate,
    routeClear = false, centerPass = false } = {}) {
  const { x, z } = robot.pos;
  const speed = robot.cfg.drive.maxSpeed;
  const velocity = input.velocity_mps ?? [0, 0];
  const nav = fieldNavigation(escape || (input.trench_open ?? (input.hopper_fill != null && input.hopper_fill < .27)));
  const axes = input.drive_frame === 'robot'
    ? (Number.isFinite(input.yaw_rad) ? [Math.cos(robot.yaw), -Math.sin(robot.yaw)] : null)
    : cameraAxes(input);
  const reasons = [];
  let vx = command.vx, vz = command.vz;
  const wantsMove = Math.hypot(vx, vz) > .15;
  const nearClear = nav.free(x, z), outsideSafe = !nearClear && wantsMove;
  if (outsideSafe && !escape && !routeClear) {
    const target = nav.center(nav.nearestFree(nav.cell(x, z)));
    const d = Math.hypot(target.x - x, target.z - z);
    if (d > .02) {
      const step = Math.min(.58 * speed, Math.max(speed / 3, 3.5 * d));
      vx = step * (target.x - x) / d;
      vz = step * (target.z - z) / d;
      reasons.push('get_clear_of_obstacle');
    }
  } else if (wantsMove && !escape && !routeClear && !nav.los(x, z, x + .36 * vx, z + .36 * vz)) {
    const path = nav.plan(x, z, clamp(x + .80 * vx, -HALF_L + .48, HALF_L - .48),
      clamp(z + .80 * vz, -HALF_W + .48, HALF_W - .48));
    const point = path.find(p => Math.hypot(p.x - x, p.z - z) > .22) ?? path.at(-1);
    if (point) {
      const d = Math.hypot(point.x - x, point.z - z);
      if (d > .10) {
        const s = Math.min(Math.hypot(vx, vz), Math.max(.55, 3.6 * d));
        vx = (point.x - x) * s / d;
        vz = (point.z - z) * s / d;
        reasons.push('obstacle_detour');
      }
    }
  }

  let motion = { keys: [], vx: 0, vz: 0 };
  let cost = vx * vx + vz * vz;
  const edge = blueBumperEdge(input.yaw_rad);
  const staysHome = (u, tx) => !keepHome || u <= 0 || tx < edge - .23;
  if (analog && wantsMove && staysHome(vx, x + .38 * vx)
      && (routeClear || (nearClear && nav.los(x, z, x + .38 * vx, z + .38 * vz)))) {
    motion = { keys: ['analog'], vx, vz };
  } else if (axes && wantsMove && Math.hypot(...axes) > .2) {
    const norm = Math.hypot(...axes), fx = axes[0] / norm, fz = axes[1] / norm;
    for (const [forward, right, keys] of directions) {
      const diagonal = Math.hypot(forward, right);
      const dx = (forward * fx - right * fz) / diagonal, dz = (forward * fz + right * fx) / diagonal;
      if (escape && (dx * escape < .85 || Math.abs(dz) > .29)) continue;
      for (let gear = 1; gear <= 4; gear++) {
        const effective = (gear / 4) * speed;
        const u = dx * effective, v = dz * effective;
        const error = (u - vx) ** 2 + (v - vz) ** 2;
        if (error >= cost) continue;
        const tx = x + .38 * u + .08 * velocity[0], tz = z + .38 * v + .08 * velocity[1];
        if (!staysHome(u, tx)) continue;
        const free = escape
          ? Math.abs(tz) <= HALF_W - .38 && Math.abs(z - tz) < .30
          : nearClear ? nav.los(x, z, tx, tz) : (u * vx + v * vz > 0 && nav.free(tx, tz));
        if (!free) continue;
        cost = error;
        motion = { keys: gear < 4 ? [String(gear), ...keys] : keys, vx: u, vz: v };
      }
    }
  }
  if (wantsMove && !motion.keys.length) reasons.push(axes ? 'no_clear_motion' : 'drive_axes_unavailable');
  const turnRate = keyboardTurnRate ?? robot.cfg.drive.maxOmega;
  const rotation = clamp(command.omega / turnRate, -1, 1);
  const turn = Math.abs(rotation) >= .07 && !escape && !underTrench(x, z, .05) ? rotation : 0;
  if (!turn && Math.abs(rotation) >= .07) reasons.push('trench_clearance');
  // The key remains down between decisions. Allow for travel and residual velocity toward the line.
  const onDeparture = Math.max(velocity[0], motion.vx) > .45
    && x + .26 * Math.max(velocity[0], motion.vx) > edge - .10;
  const shoot = command.shoot && input.inside_blue_zone === true && !onDeparture
    && (input.hub_lights.blue === true || scoreTiming === 'lead' || scoreTiming === 'grace');
  if (command.shoot && !shoot) reasons.push('score_window');
  if (shoot && scoreTiming) reasons.push(scoreTiming === 'lead' ? 'shot_before_open' : 'shot_after_close');
  // The score trigger feeds toward home when safely outside its scoring zone.
  // Keep it released during the crossing, including motion left over from the last press.
  const feedX = x + .42 * Math.min(0, velocity[0], motion.vx);
  const feedZ = z + .42 * (Math.abs(velocity[1]) > Math.abs(motion.vz) ? velocity[1] : motion.vz);
  const settledTurret = Math.abs(turn * turnRate) <= 3.4 && Math.abs(input.omega_rad_s ?? 0) <= 4.0;
  const pass = command.pass && feed && !escape && /^shift[1-4]$/.test(input.phase)
    && input.hub_lights.blue === false && input.hub_lights.red === true
    && input.inside_blue_zone === false && feedX > edge + .48
    && settledTurret && z * feedZ > 0 && feedLane(x, z, centerPass) && feedLane(feedX, feedZ, centerPass);
  if (command.pass && !pass) reasons.push(feed ? 'feed_window' : 'pass_binding_unavailable');
  const mechanism = [];
  if (command.intake) mechanism.push('f');
  if (command.outtake) mechanism.push('o');
  if (shoot || pass) mechanism.push('space');
  return { keys: [...motion.keys, ...mechanism], turn, reasons, executed: {
    vx: motion.vx, vz: motion.vz, omega: turn * turnRate,
    intake: command.intake, shoot, pass, outtake: command.outtake,
  } };
}

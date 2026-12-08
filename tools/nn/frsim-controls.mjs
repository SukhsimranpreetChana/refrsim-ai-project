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

export function gamepadControl(control, input, robot, maxSpeed) {
  const { vx, vz, omega, intake, shoot, pass, outtake } = control.executed;
  const forward = input.drive_frame === 'robot'
    ? Number.isFinite(input.yaw_rad) && [Math.cos(robot.yaw), -Math.sin(robot.yaw)]
    : input.camera?.basis?.[2] && [input.camera.basis[2][0], input.camera.basis[2][2]];
  const length = forward ? Math.hypot(...forward) : 0;
  const [fx, fz] = length > .2 ? forward.map(value => value / length) : [0, 0];
  const reasons = !(length > .2) && Math.hypot(vx, vz) > .15
    ? [...control.reasons, 'drive_axes_unavailable'] : control.reasons;
  return { ...control, reasons, gamepad: { right: clamp((vz * fx - vx * fz) / maxSpeed, -1, 1),
    forward: clamp((vx * fx + vz * fz) / maxSpeed, -1, 1),
    turn: clamp(omega / GAMEPAD_TURN_RATE, -1, 1), intake, score: shoot || pass, outtake } };
}

export function blueBumperEdge(yaw) {
  const reach = Number.isFinite(yaw) ? .40 * Math.abs(Math.cos(yaw)) + .48 * Math.abs(Math.sin(yaw)) : .40;
  return Field.allianceLineX(BLUE) + reach;
}

export function feedLane(x, z) {
  // Short or misaligned passes near the center can drop into the HUB.
  if (Math.abs(z) < 1.12) return false;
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
    routeClear = false } = {}) {
  const { x, z } = robot.pos;
  const speed = robot.cfg.drive.maxSpeed;
  const velocity = input.velocity_mps ?? [0, 0];
  const nav = fieldNavigation(escape || (input.trench_open ?? (input.hopper_fill != null && input.hopper_fill < .27)));
  const axes = input.drive_frame === 'robot'
    ? (Number.isFinite(input.yaw_rad) ? [Math.cos(robot.yaw), -Math.sin(robot.yaw)] : null)
    : input.camera?.basis?.[2] && [input.camera.basis[2][0], input.camera.basis[2][2]];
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
    && settledTurret && z * feedZ > 0 && feedLane(x, z) && feedLane(feedX, feedZ);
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

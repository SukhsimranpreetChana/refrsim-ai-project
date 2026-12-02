import { BLUE, BUMP, FUEL, HALF_L, HALF_W, HUB, TRENCH } from './constants.js';
import { Field } from './field.js';
import { obstacleAt, towerRect, underTrench } from './nav.js';
import { clamp } from './util.js';

// Stop feeding before an outbound crossing. A ball already in the mechanism
// takes time to leave the wheels even when the shoot command has been released.
export function leavingShotZone(robot) {
  const s = robot.alliance === BLUE ? 1 : -1;
  const outward = Math.max(s * robot.cmd.vx, s * robot.vel.x);
  const edge = robot.pos.x + s * (0.23 * outward - robot.halfL + 0.08);
  return outward > 0.35 && !Field.inAllianceZone(robot.alliance, edge);
}

// Return via an opening that the loaded robot can actually cross. Compare travel to
// the lane entrance and count the time lost slowing down and settling on a BUMP.
export function returnLane(robot, nav, home, canTrench) {
  const { x, z } = robot.pos;
  const side = robot.alliance === BLUE ? -1 : 1;
  const approachX = Field.hubCenter(robot.alliance).x - side * (TRENCH.depth / 2 + robot.halfL + 0.18);
  const bumpZ = HUB.size / 2 + BUMP.width / 2;
  const trenchZ = HALF_W - TRENCH.clearWidth / 2;
  const lanes = canTrench ? [bumpZ, -bumpZ, trenchZ, -trenchZ] : [bumpZ, -bumpZ];
  let best = null;
  for (const lane of lanes) {
    const trench = Math.abs(lane) === trenchZ;
    if (!nav.free(home.x, lane)) continue;
    const approach = (x - approachX) * side < 0;
    const dist = approach
      ? nav.distance(x, z, approachX, lane) + Math.abs(approachX - home.x)
      : nav.distance(x, z, home.x, lane);
    const cost = dist + (trench ? 0 : 1.15);
    if (Number.isFinite(cost) && (!best || cost < best.cost)) best = { x: home.x, z: lane, cost, trench };
  }
  return best;
}

// Price an aligned crossing against the best route around the arm. Keep the
// entry and exit clear of the arm by a bumper length before asking for a turn.
export function trenchLeg(robot, nav, tallNav, goal, others) {
  const hubX = Field.hubCenter(robot.alliance).x;
  const { x, z } = robot.pos;
  const span = TRENCH.depth / 2 + robot.halfL + 0.39;
  const side = Math.sign(x - hubX);
  if (side * (goal.x - hubX) > -span || Math.abs(x - hubX) < span - 0.15 || Math.abs(x - hubX) > 3.9) return null;
  const nearX = hubX + side * span, farX = hubX - side * span;
  const lane = HALF_W - TRENCH.clearWidth / 2;
  let best = null, bound = tallNav.distance(x, z, goal.x, goal.z) + 1.45;
  for (const lz of [lane, -lane]) {
    if (others.some(o => Math.abs(o.pos.x - hubX) < span + 0.65 && Math.abs(o.pos.z - lz) < 0.95)) continue;
    if (!nav.los(nearX, lz, farX, lz)) continue;
    const cost = nav.distance(x, z, nearX, lz) + 2 * span + nav.distance(farX, lz, goal.x, goal.z);
    if (cost < bound) { best = { nearX, farX, z: lz }; bound = cost; }
  }
  return best;
}

// The chassis stays outside the TOWER footprint. The deployed intake can reach
// FUEL a short way past its edge, so aim the intake at those balls from a stand-off.
export function towerPickup(robot, nav, tower, p) {
  const { x, z, hx, hz } = tower;
  const pad = robot.halfL + 0.08;
  const reach = robot.halfL + robot.cfg.intake.reach + FUEL.radius * 0.65;
  if (Math.abs(p.x - x) > hx + reach || Math.abs(p.z - z) > hz + reach) return null;
  const fieldSide = robot.alliance === BLUE ? 1 : -1;
  const poses = [[x + fieldSide * (hx + pad), p.z], [p.x, z + hz + pad], [p.x, z - hz - pad]];
  let best = null, distance = Infinity;
  for (const [px, pz] of poses) {
    const ballDist = Math.hypot(p.x - px, p.z - pz);
    if (ballDist < robot.halfL || ballDist > reach || obstacleAt(px, pz, pad - 0.025) || !nav.free(px, pz)) continue;
    const dist = Math.hypot(px - robot.pos.x, pz - robot.pos.z);
    if (dist < distance) {
      distance = dist;
      best = { x: px, z: pz, face: Math.atan2(pz - p.z, p.x - px) };
    }
  }
  return best;
}

// Aim the intake at the rail from inside the field. Navigating to the ball's
// center would leave the chassis trying to drive into the wall.
export function wallPickup(robot, nav, p) {
  const dx = HALF_L - Math.abs(p.x), dz = HALF_W - Math.abs(p.z);
  if (Math.min(dx, dz) > 0.55) return null;
  const sx = Math.sign(p.x), sz = Math.sign(p.z);
  const reach = robot.halfL + robot.cfg.intake.reach;
  const pad = robot.halfW + 0.06;
  const endWall = dx < dz;
  const x = endWall ? p.x - sx * reach : clamp(p.x, -HALF_L + pad, HALF_L - pad);
  const z = endWall ? clamp(p.z, -HALF_W + pad, HALF_W - pad) : p.z - sz * reach;
  const along = endWall ? Math.abs(z - p.z) : Math.abs(x - p.x);
  if (along > robot.cfg.intake.width / 2 || !nav.free(x, z)) return null;
  return { x, z, face: endWall ? (sx > 0 ? 0 : Math.PI) : -sz * Math.PI / 2 };
}

// Finish driving a short line through a pile even after the first targeted ball is
// picked up. Only extend a straight approach when more FUEL lies along the intake.
export function fuelBite(robot, nav, p, balls, keepZone) {
  const { pos, halfL, halfW, cfg, alliance } = robot;
  const dx = p.x - pos.x, dz = p.z - pos.z, d = Math.hypot(dx, dz);
  if (d < 0.55 || d > 1.85 || underTrench(p.x, p.z, 0.25)) return null;
  const ux = dx / d, uz = dz / d;
  const f = robot.forward();
  if (ux * f.x + uz * f.z < 0.65) return null;
  const reach = halfL + cfg.intake.reach;
  const halfIntake = cfg.intake.width / 2 + 0.04;
  let furthest = 0, extra = 0;
  for (const b of balls) {
    if (b.state !== 'field' || b.held || b.hubFresh || b.inFlight || b.inCorral || b.pos.y > 0.32) continue;
    const x = b.pos.x - p.x, z = b.pos.z - p.z;
    const along = ux * x + uz * z;
    if (along < 0.16 || along > 2.35 || Math.abs(ux * z - uz * x) > halfIntake) continue;
    extra++;
    furthest = Math.max(furthest, along);
  }
  if (extra < 2) return null;
  const ahead = clamp(furthest - reach + 0.12, 0.3, 1.65);
  const x = p.x + ux * ahead, z = p.z + uz * ahead;
  const pad = Math.max(halfL, halfW) + 0.1;
  if (obstacleAt(x, z, pad) || underTrench(x, z, 0.25) || !nav.los(pos.x, pos.z, x, z)) return null;
  if (keepZone && !Field.inAllianceZone(alliance, x)) return null;
  return { x, z, face: Math.atan2(-uz, ux) };
}

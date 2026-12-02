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
export function returnLane(robot, nav, home, canTrench, others = [], blockedLane = null) {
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
    const traffic = others.reduce((penalty, o) => {
      const dz = Math.abs(o.pos.z + o.vel.z * 0.25 - lane);
      const dx = Math.abs(o.pos.x + o.vel.x * 0.25 - approachX);
      return dz < 1.2 && dx < 2.25 ? penalty + 7 * (1 - dz / 1.2) : penalty;
    }, 0);
    const retry = blockedLane !== null && Math.abs(lane - blockedLane) < 0.6 ? 10 : 0;
    const distance = dist + (trench ? 0 : 1.15);
    const cost = distance + traffic + retry;
    if (Number.isFinite(cost) && (!best || cost < best.cost)) best = { x: home.x, z: lane, distance, cost, trench };
  }
  return best;
}

// Price an aligned crossing against the best route around the arm. Keep the
// entry and exit clear of the arm by a bumper length before asking for a turn.
export function trenchLeg(robot, nav, tallNav, goal, others, blockedLane = null) {
  const hubX = Field.hubCenter(robot.alliance).x;
  const { x, z } = robot.pos;
  const span = TRENCH.depth / 2 + robot.halfL + 0.16;
  const side = Math.sign(x - hubX);
  if (side * (goal.x - hubX) > -0.62 || Math.abs(x - hubX) < 0.62) return null;
  const nearX = hubX + side * span, farX = hubX - side * span;
  const lane = HALF_W - TRENCH.clearWidth / 2;
  // The flat lane can save time even with a small detour to line up.
  let best = null, bound = tallNav.distance(x, z, goal.x, goal.z) + 1.55;
  for (const lz of [lane, -lane]) {
    if (blockedLane !== null && Math.abs(lz - blockedLane) < 0.6) continue;
    if (Math.abs(x - hubX) < span && Math.abs(z - lz) > 0.24) continue;
    if (others.some(o => Math.abs(o.pos.x - hubX) < span + 0.65 && Math.abs(o.pos.z - lz) < 0.95)) continue;
    const startX = Math.abs(x - hubX) < span ? x : nearX;
    if (!nav.los(startX, lz, farX, lz)) continue;
    const cost = nav.distance(x, z, startX, lz) + Math.abs(farX - startX)
      + nav.distance(farX, lz, goal.x, goal.z) + 0.4;
    if (cost < bound) { best = { nearX, farX, z: lz }; bound = cost; }
  }
  return best;
}

// With a full hopper, bring a dense strip of loose FUEL home ahead of the
// bumper. Approach from midfield or beside the strip so we never drive it
// farther out on the way to the start. The run must finish before the HUB opens.
export function fuelPush(robot, nav, balls, others, seconds) {
  const { alliance, pos, halfL, cfg } = robot;
  const side = alliance === BLUE ? 1 : -1;
  const line = Field.allianceLineX(alliance);
  const bump = HUB.size / 2 + BUMP.width / 2;
  const halfWidth = 0.5 * cfg.intake.width + 0.06;
  const loose = balls.filter(b => b.state === 'field' && !b.held && !b.inFlight && !b.inHub && !b.hubFresh
    && b.pos.y < 0.22 && side * (b.pos.x - line) > 0.08 && side * (b.pos.x - line) < 3.35);
  let best = null, value = 0;
  for (const z of [bump - 0.14, bump + 0.23, -bump + 0.14, -bump - 0.23]) {
    const pile = loose.filter(b => Math.abs(b.pos.z - z) < halfWidth);
    if (pile.length < 8) continue;
    const extent = Math.max(...pile.map(b => side * (b.pos.x - line)));
    const x = line + side * (extent + halfL + cfg.intake.reach + 0.08);
    const homeX = line - side * 0.93;
    if (side * (pos.x - x) < -0.4 && Math.abs(pos.z - z) < halfWidth + 0.58) continue;
    if (others.some(o => Math.abs(o.pos.z - z) < 1.05 && side * (o.pos.x - homeX) > -0.95
        && side * (o.pos.x - x) < 1.15)) continue;
    if (!nav.los(x, z, homeX, z)) continue;
    const approach = nav.distance(pos.x, pos.z, x, z);
    const duration = 1.15 + approach / 2.7 + Math.abs(x - homeX) / 1.65;
    const rate = pile.length / duration;
    if (duration + 0.65 < seconds && rate > value) {
      best = { x, z, homeX, pile, duration };
      value = rate;
    }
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

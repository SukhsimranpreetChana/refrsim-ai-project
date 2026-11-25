// A robot in play built of its physical mechanisms (js/mech/mechanism.js): the FUEL it takes in
// stay bodies on the FIELD the whole way, moved only by its rollers, wheels and the surfaces of its
// CAD (Mechanisms on the robot's own body, so it drives off with them, and every push on them
// pushes back on it), until its shooter flings them. What every such robot shares: its frame, which
// FUEL it has hold of, what got in, and what got shot. Each robot (js/mech/phys8793.js,
// js/mech/phys2910.js) adds its mechanisms, where its ball path is, and its code's controls.
import { FUEL } from '../constants.js';
import { BUMPER_T, BUMPER_Y0, BUMPER_Y1 } from '../robotConfigs.js';
import { Block, Wheel } from './mechanism.js';
import { mechDamage } from '../fuelDamage.js';

const R = FUEL.radius;
// A robot whose hopper is full when its intake can't put more in (naturalFull: 2910's and 1678's;
// the rest are full at their rated count), from what its mechanisms are doing, its rollers
// running on as its code runs them:
//  - packed: its rollers running inward with a FUEL in its mouth pressed against the load, and
//    the load up against the hopper's top over the half the intake feeds (topN of the FUEL there
//    pressed against the lid or net from below: about two thirds of a layer, naturalFull.topN),
//    for PACKED_T. Every FUEL that gets in past that squeezes the load (2910's 120 A rollers can
//    cram ~20 more into the NEUTRAL ZONE's FUEL, and the squeezed load pushes them back out of the
//    mouth when they let go: tools/mechlab2910.mjs intakefull).
//  - stuck: FUEL waiting in its mouth pressed against the load and fewer than 2 more getting in,
//    for STUCK_T of that (packed or not: an intake that can't put more in, or only one now and
//    then: 1678's last few creep in over seconds, a FUEL every half second or so, its mouth
//    jamming for up to a second or two with room left, tools/intake-test.mjs).
// Then it's full until FULL_DROP of them have gone (shot, or spilled back out of the mouth); full
// when stuck, also once FULL_DROP more get in after all.
export const PACKED_T = 0.4, STUCK_T = 2.0, FULL_DROP = 3;
export class FullWatch {
  constructor() { Object.assign(this, { full: false, by: null, base: 0, waitT: 0, packT: 0, fullAt: 0 }); }
  // n: how many it holds; waiting: its rollers running inward with a FUEL in its mouth pressed
  // against the load; packed: the load up against the top over the intake's half
  step(dt, n, waiting, packed = false) {
    // (2 more in than when it last started waiting: getting in; FUEL gone, shot or spilled: the
    // count to beat comes down with them)
    if (n >= this.base + 2 || n < this.base - FULL_DROP) { this.base = n; this.waitT = 0; }
    if (this.full && (n <= this.fullAt - FULL_DROP || (this.by === 'stuck' && n >= this.fullAt + FULL_DROP))) this.full = false;
    this.packT = packed ? this.packT + (waiting ? dt : 0) : 0;
    if (waiting && !this.full) this.waitT += dt;
    const by = this.packT >= PACKED_T ? 'packed' : this.waitT >= STUCK_T ? 'stuck' : null;
    if (!this.full && by) Object.assign(this, { full: true, by, fullAt: n, base: n, waitT: 0, packT: 0 });
    return this.full;
  }
}
// A pass from out of reach asks a flywheel for its table's last row (or more) when its motors may
// not get it there: a velocity loop that never comes within its code's tolerance would never feed.
// So, passing, it goes anyway once it's about as fast as it'll go: short of what it's told, and its
// speed has all but stopped climbing (gaining under 5% of the target a second, smoothed over 0.1 s,
// for 0.25 s; 2910's drum and brass flywheel on their 35 A supply limits creep the last few hundred
// RPM up over many seconds, toward ~5650 RPM). Its FUEL then come down as short as physics has them.
// step() each step with the flywheel's speed and the target (any one unit); true: flat out.
const HOODSUB_OFF = globalThis.process?.env?.HOODSUB === '0';
export class FlatOut {
  constructor() { this.t = 0; this.rate = 0; this.last = null; }
  step(dt, speed, target) {
    const rate = this.last === null ? 0 : (speed - this.last) / dt;
    this.last = speed;
    this.rate += (rate - this.rate) * (1 - Math.exp(-dt / 0.1));
    this.t = target > 0 && speed < target && speed > 0.5 * target && this.rate < 0.05 * target ? this.t + dt : 0;
    return this.t >= 0.25;
  }
}
// any FUEL in the mouth (centers, robot frame) pressed against one of the load's
export function mouthPressed(mouth, load) {
  return mouth.some(([x, y, z]) => load.some(([u, v, w]) => (u - x) ** 2 + (v - y) ** 2 + (w - z) ** 2 < (2 * R + 0.01) ** 2));
}
// how many of the load's FUEL forward of x0 (robot frame) something above presses down on (a
// surface's contact, not a roller's, pushing it down: the lid, the net, the hopper's top).
// contacts: a Mechanism's; up: the robot's up (world); held(body), x(body): one of the load, and
// where it is along the robot
export function topCount(contacts, up, held, x, x0) {
  const pressed = new Set();
  for (const c of contacts) {
    if (c.wheel instanceof Wheel) continue; // (a roller)
    if (c.n[0] * up[0] + c.n[1] * up[1] + c.n[2] * up[2] > -0.5 || !held(c.ball)) continue;
    if (x(c.ball) > x0) pressed.add(c.ball);
  }
  return pressed.size;
}

export class PhysicalRobot {
  // path: the Mechanism of its ball path (FUEL in it touch each other there, foam on foam);
  // shooter: the Mechanism whose wheels shoot (a FUEL leaving them fast and upward is a shot);
  // preload: where its preload sits (robot frame); naturalFull: full when its intake can't take
  // more (watchFull), not at its rated count: { topX, topN }, the load up against the top forward
  // of topX (robot frame) is topN FUEL pressed against it
  constructor(robot, { path, shooter, preload, naturalFull = null }) {
    Object.assign(this, { r: robot, path, shooter, preload, naturalFull });
  }

  reset() {
    this.held = [];           // FUEL in its ball path
    this.near = [];           // FUEL its mechanisms might touch this step
    this.inShooter = new Set();
    this.wheeled = new Set();  // (of those, the ones a shooter's wheel has had hold of)
    this.owned = new Set();   // FUEL its ball path (or intake) has hold of
    this.shot = new Map();    // FUEL it's just shot -> when (on their way out: not its to hold)
    this.counted = new Set(); // FUEL counted as intaked, until shot or gone from around it
    for (const b of this.squashed || []) b.squash = null;
    this.squashed = new Set(); // FUEL drawn flattened where it presses them (_squash)
    this.full = false;
    this.fullWatch = new FullWatch();
  }

  // full yet? (naturalFull; once a step, after account; intaking: its rollers running inward)
  watchFull(dt, intaking) {
    const waiting = intaking && this._mouthPressed();
    this.full = this.fullWatch.step(dt, this.held.length, waiting, waiting && this._packed());
    return this.full;
  }
  // the load up against the top over the intake's half
  _packed() {
    const { topX, topN } = this.naturalFull, q = this.r.body.rotation();
    // (the robot's up in the world)
    const up = [2 * (q.x * q.y - q.w * q.z), 1 - 2 * (q.x * q.x + q.z * q.z), 2 * (q.y * q.z + q.w * q.x)];
    const byBody = new Map(this.held.map((b) => [b.body, b]));
    return topCount(this.path.contacts, up, (body) => byBody.has(body), (body) => this._local(byBody.get(body).pos)[0], topX) >= topN;
  }
  // a FUEL in the intake's mouth (its, not yet in) pressed against one in the load
  _mouthPressed() {
    const held = new Set(this.held);
    return mouthPressed([...this.owned].filter((b) => !held.has(b)).map((b) => this._local(b.pos)), this.held.map((b) => this._local(b.pos)));
  }

  // the robot's frame <-> the world (x forward, y up, z right, origin on the carpet at its center)
  _pose() { const b = this.r.body; this.pose = { t: b.translation(), q: b.rotation() }; return this.pose; }
  _local(p) {
    const { t, q } = this.pose || this._pose();
    const dx = p.x - t.x, dy = p.y - t.y, dz = p.z - t.z;
    // rotate by the inverse of q
    const x = -q.x, y = -q.y, z = -q.z, w = q.w;
    const ix = w * dx + y * dz - z * dy, iy = w * dy + z * dx - x * dz, iz = w * dz + x * dy - y * dx, iw = -x * dx - y * dy - z * dz;
    return [ix * w + iw * -x + iy * -z - iz * -y, iy * w + iw * -y + iz * -x - ix * -z, iz * w + iw * -z + ix * -y - iy * -x];
  }
  // the FUEL it holds, in its frame ({ p }), for what's drawn over them: a net drapes over them
  netLoad() { return this.held.map((b) => { const [x, y, z] = this._local(b.pos); return { p: { x, y, z } }; }); }
  _world(l) {
    const { t, q } = this._pose();
    const [x, y, z] = l, qx = q.x, qy = q.y, qz = q.z, qw = q.w;
    const ix = qw * x + qy * z - qz * y, iy = qw * y + qz * x - qx * z, iz = qw * z + qx * y - qy * x, iw = -qx * x - qy * y - qz * z;
    return { x: t.x + ix * qw + iw * -qx + iy * -qz - iz * -qy, y: t.y + iy * qw + iw * -qy + iz * -qx - ix * -qz, z: t.z + iz * qw + iw * -qz + ix * -qy - iy * -qx };
  }

  // the preload: into its slots (what doesn't fit goes to its alliance's human player)
  load(balls) {
    const fuel = this.r.fuel;
    balls.forEach((b, i) => {
      if (i >= this.preload.length) { fuel.addToChute(this.r.alliance, b); return; }
      const p = this._world(this.preload[i]);
      fuel.launch(b, p, { x: 0, y: 0, z: 0 }, {});
      b.inFlight = false;
      fuel.own(b, 0);
      this.held.push(b);
      this.owned.add(b);
      this.counted.add(b); // (a preload isn't intaked)
    });
    this.r.stored = this.held.slice();
  }

  // where a FUEL at (x, y, z) in the robot's frame is: { own: its ball path or intake has hold of
  // it, held: it's in (not one the intake's still reaching for), near: something of the robot
  // could touch it } (each robot's own)
  where() { return { own: false, held: false, near: false }; }
  // the FUEL near it that the shooter's wheels might touch (each robot's own)
  shooterBalls(near) { return near; }

  // the bumpers' bottom edge (robot frame): its ball path's own bumper's (a solid Block, from its CAD
  // where it has one: 1114's 0.048 m, 341's 0.041, 604's and 7769's 0.038), or the generic. (Below
  // that, owned, the Block pushed a FUEL out the nearest way, its bottom, under the frame: 1114's)
  _bumperY0() {
    if (this.bumperY0 === undefined) {
      const ys = this.path.surfaces.filter((s) => s instanceof Block && s.name.startsWith('bumper')).map((b) => b.c[1] - b.h[1] - b.r);
      this.bumperY0 = Math.max(BUMPER_Y0, ...(ys.length ? [Math.min(...ys)] : []));
    }
    return this.bumperY0;
  }

  // Before the world's step: its own preSteps (each robot's: posing its moving parts, then at its
  // yield the mechanisms, then what follows from them). In parts for the game's step (game.js), which
  // runs a robot no other is near in three: preStepBegin (up to and including picking its FUEL),
  // mechanisms (with the other such robots' ones), preStepEnd.
  preStep(dt, t) {
    const g = this.preSteps(dt, t);
    if (!g.next().done) { this.stepMechanisms(dt, t); g.next(); }
  }
  preStepBegin(dt, t) {
    this._g = this.preSteps(dt, t);
    this._mechs = !this._g.next().done;
    if (this._mechs) this.mechPrepare(dt, t);
  }
  preStepEnd() {
    if (this._mechs) { this.mechFinish(); this._g.next(); }
    this._g = null;
  }
  // which FUEL are its, run the mechanisms on them, then what they did to the FUEL's skins
  stepMechanisms(dt, t) {
    this.mechPrepare(dt, t);
    this.mechRun(dt);
    this.mechFinish();
  }
  mechPrepare(dt, t) {
    const r = this.r;
    this._pose();
    // the FUEL near enough to touch anything of it; the ones in its ball path (or on its intake)
    // don't hit its own colliders: its CAD's surfaces are what they touch there
    const pos = r.body.translation();
    const near = [], held = [], owned = new Set();
    for (const b of r.fuel.balls) {
      if (b.state !== 'field') continue;
      const p = b.pos;
      if (Math.abs(p.x - pos.x) > 1.0 || Math.abs(p.z - pos.z) > 1.0 || p.y > 1.0) continue;
      if (this.shot.has(b)) {
        if (t - this.shot.get(b) < 0.35) continue;
        this.shot.delete(b);
      }
      // (not one under the bumpers, its center inside their outline in plan and below their bottom
      // edge: the robot's nose, pitched up coming off a BUMP, is coming down on it, and the robot's
      // own collider has to meet it. Owned, it went through the bumper's foot and lay under the
      // frame, the robot carrying it about for up to two minutes (341, 8793, 1678, 1690, 2056...:
      // tools/under-frame.mjs). One out in front of the bumpers stays the intake's, the robot
      // pitched or not: all of the front's, 2056 rode up onto the FUEL in its mouth at a wall,
      // each one it lifted its nose on no longer the intake's, and scored a sixth less)
      const l = this._local(p), f = r.cfg.frame;
      const under = l[1] < this._bumperY0() && Math.abs(l[0]) < f.length / 2 + BUMPER_T && Math.abs(l[2]) < f.width / 2 + BUMPER_T;
      const w = under ? { ...this.where(...l), own: false, held: false } : this.where(...l);
      if (w.own) {
        r.fuel.own(b, t);
        owned.add(b);
        if (w.held) held.push(b);
      }
      if (w.own || w.near) near.push(b);
    }
    // (the ones it's let go of: solid to the other FUEL again, and to robots once clear of them;
    // one let go low beside or in front of the frame, against the bumpers, at once: the bumpers
    // push it off as they would have. Not solid to them until it was clear, one the intake let go
    // of at the side of its mouth as the robot drove on into it went through the bumper's corner
    // and lay under the frame: 1678, 1114, tools/under-frame.mjs)
    const f = r.cfg.frame;
    for (const b of this.owned) {
      if (owned.has(b) || b.state !== 'field') continue;
      const [x, y, z] = this._local(b.pos);
      r.fuel.unown(b, y < BUMPER_Y1 && (Math.abs(x) >= f.length / 2 || Math.abs(z) >= f.width / 2));
    }
    this.owned = owned;
    this.near = near;
    this.held = held;
    // (FUEL it holds pressing on each other: foam on foam, worked out with its wheels)
    // (the shooter's FUEL: the surfaces it carries that the ball path has too, its hood, are its
    // alone for them, met at each of its sub-steps: Mechanism.step's skip)
    const sb = this.shooter ? this.shooterBalls(near).map((b) => b.body) : [];
    // (HOODSUB=0: as it was, those surfaces the ball path's alone, met once a step)
    if (!this._shared) {
      this._shared = new Set(this.shooter ? this.shooter.surfaces.filter((sf) => this.path.surfaces.includes(sf)) : []);
      if (HOODSUB_OFF && this._shared.size) { this.shooter.surfaces = this.shooter.surfaces.filter((sf) => !this._shared.has(sf)); this._shared.clear(); }
    }
    const skip = this._shared.size && sb.length ? { surfaces: this._shared, balls: new Set(sb) } : null;
    this._job = { near: near.map((b) => b.body), owned: [...owned].map((b) => b.body), skip, sb };
  }
  // its mechanisms' step (all they touch: their own shafts, its body, the FUEL in _job)
  mechRun(dt) {
    const j = this._job;
    this.path.step(dt, j.near, j.owned, j.skip);
    if (this.shooter) this.shooter.step(dt, j.sb);
  }
  mechFinish() {
    this._squash(this.near);
    this._wear(this.near);
    this._job = null;
  }

  // what its mechanisms did to the skins of the FUEL they touched (drawn wear only: fuelDamage.js);
  // those FUEL's change of velocity this step is the mechanisms', not an impact (fuel.js postStep)
  _wear(near) {
    for (const b of near) b.mechTouched = true;
    for (const m of [this.path, this.shooter]) {
      if (!m || !m.wear.size) continue;
      for (const b of near) { const w = m.wear.get(b.body); if (w) mechDamage(b, w); }
    }
  }

  // the FUEL its mechanisms press, drawn flattened where they're pressed (fuel.js: foam, not pushed
  // through a wall or a floor), the four deepest; the rest round again. b.squash: [nx, ny, nz, w]
  // per patch, the normal (world) from the FUEL's center toward the contact and the patch's
  // distance from it: the FUEL's own dent is all of the squeeze against something hard, part of it
  // against a tread that gives (a roller's, the net's: half, about)
  _squash(near) {
    const byBody = new Map(near.map((b) => [b.body, b])), R = FUEL.radius, now = new Set();
    for (const c of [...this.path.dents, ...(this.shooter ? this.shooter.dents : [])]) {
      const b = byBody.get(c.ball);
      if (!b || c.wheel.name === 'FUEL' || !(c.depth > 0.0005)) continue;
      const d = Math.min(R * 0.6, c.wheel.tread < Infinity ? c.depth / 2 : c.depth);
      if (!now.has(b)) { now.add(b); b.squash = []; }
      b.squash.push([-c.n[0], -c.n[1], -c.n[2], R - d - 0.001]); // (a hair short of the face, so the flat doesn't flicker through it)
    }
    for (const b of now) if (b.squash.length > 4) b.squash = b.squash.sort((p, q) => p[3] - q[3]).slice(0, 4);
    for (const b of this.squashed || []) if (!now.has(b)) b.squash = null;
    this.squashed = now;
  }

  // after the world's step: what got in, and what got shot (mode: what the shot's for)
  account(t, mode) {
    const r = this.r;
    this.pose = null;
    r.stored = this.held.slice();
    // intaked: once a FUEL's in, however it jostles in and out of the frame's line on its way
    const around = new Set(this.near);
    for (const b of this.counted) if (!around.has(b)) this.counted.delete(b);
    for (const b of r.stored) {
      if (b.teamPass) r.fuel.receivePass(b, r);
      if (!this.counted.has(b)) { this.counted.add(b); r.stats.intaked++; }
    }
    // shot: through the shooter's wheels and out
    for (const [b, ts] of this.shot) if (t - ts > 0.35) this.shot.delete(b);
    if (!this.shooter) return;
    const byBody = new Map(this.near.map((b) => [b.body, b]));
    const touching = new Set(this.shooter.contacts.map((c) => byBody.get(c.ball)).filter(Boolean));
    for (const b of touching) this.inShooter.add(b);
    // (a shot goes through the shooter's wheels: one that only brushed its surfaces, the turret's
    // or the hood's, and was flung off by something else isn't one. 4414's Dye Rotor threw a FUEL
    // along the turret's side 4 m/s: read as shot, let go, it fell through the hopper's floor and lay
    // under the frame, tools/under-frame.mjs)
    for (const c of this.shooter.contacts) if (c.wheel instanceof Wheel) { const b = byBody.get(c.ball); if (b) this.wheeled.add(b); }
    for (const b of [...this.inShooter]) {
      if (touching.has(b)) continue;
      this.inShooter.delete(b);
      const wheeled = this.wheeled.delete(b);
      if (!wheeled) continue;
      // (how fast it leaves the robot: its velocity less the robot's there. Its own alone, a FUEL in
      // the hopper of a robot driving 3 m/s up a BUMP that brushed the shooter's surfaces read as
      // shot: let go, it fell through the floor and lay under the frame, 4414's, tools/under-frame.mjs)
      const u = b.body.linvel(), rb = r.body, rv = rb.linvel(), w = rb.angvel(), c = rb.worldCom(), p = b.body.translation();
      const d = [p.x - c.x, p.y - c.y, p.z - c.z];
      const v = { x: u.x - rv.x - (w.y * d[2] - w.z * d[1]), y: u.y - rv.y - (w.z * d[0] - w.x * d[2]), z: u.z - rv.z - (w.x * d[1] - w.y * d[0]) };
      if (Math.hypot(v.x, v.y, v.z) < 3 || v.y < 0) continue; // dropped back down, not shot
      this.counted.delete(b);
      this.owned.delete(b);
      this.shot.set(b, t);
      r.fuel.release(b, { by: 'robot', robot: r, mode, alliance: r.alliance, legal: r.lastInZone, t, ignoreRobot: 0.35 });
      r.stats.shots++;
      if (mode === 'pass') r.stats.passes++;
    }
  }
}

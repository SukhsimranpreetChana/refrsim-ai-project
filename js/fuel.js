// All 504 FUEL. Each ball is a Rapier rigid body while it is on the FIELD (including while an
// intake is pulling it in); FUEL held by a ROBOT (simulated by the robot's Hopper), inside a
// HUB, in an OUTPOST CHUTE or waiting to be returned by field staff has its body disabled and
// is drawn (or hidden) separately.
import * as THREE from 'three';
import { RAPIER } from './physics.js';
import { FUEL, HUB, HALF_L, HALF_W, BLUE, RED, GROUP, groups, PHYSICS_DT } from './constants.js';
import { Field } from './field.js';
import { rand, clamp } from './util.js';
import { fuelMaterial, squashable, contactShadows } from './fuelSkin.js';
import { impactDamage, wearSlot } from './fuelDamage.js';
import { magnus } from './ballistics.js';

const R = FUEL.radius;
const NORMAL_GROUPS = groups(GROUP.BALL, GROUP.STATIC | GROUP.TERRAIN | GROUP.BALL | GROUP.HELD | GROUP.ROBOT | GROUP.INTAKE | GROUP.WHEEL);
const NO_ROBOT_GROUPS = groups(GROUP.BALL, GROUP.STATIC | GROUP.TERRAIN | GROUP.BALL | GROUP.HELD);
const HELD_GROUPS = groups(GROUP.HELD, GROUP.STATIC | GROUP.TERRAIN | GROUP.BALL);
const IN_ROBOT_QUERY = groups(GROUP.BALL, GROUP.ROBOT);
const HIDDEN = new THREE.Matrix4().makeScale(0, 0, 0);
const LIFT = { x: 0, y: 0, z: 0 };

export class FuelManager {
  constructor(physics, scene, field) {
    this.physics = physics;
    this.scene = scene;
    this.field = field;
    this.match = null;
    this.balls = [];
    this.outQueue = [];
    this.chute = { blue: [], red: [] };
    this.hubExitScale = 1; // (FUEL's speed across the carpet as it leaves a HUB, scaled: update)
    this.hubExitSpread = 0; // (and its direction turned by up to this many radians either way: update)

    const geo = new THREE.SphereGeometry(R, 16, 12);
    // (its glossy skin, and the foam under it where it's worn through: fuelSkin.js)
    const mat = fuelMaterial();
    // (FUEL a physical robot's mechanisms press are drawn flattened there: b.squash, physical.js;
    // each one's wear, b.dmg, drawn as torn patches where it was worn: dmg [damage, x, y, z] per
    // instance, fuelDamage.js wearSlot)
    const sk = squashable(geo, mat, FUEL.total, R, true);
    this.touch = sk.touch;
    this.dmgAttr = sk.dmg;
    this.carryWear = null; // (each FUEL's wear to start the next match with, by id: js/wearStore.js; none: new FUEL)
    this.squashed = new Set();
    this.mesh = new THREE.InstancedMesh(geo, mat, FUEL.total);
    this.mesh.castShadow = true;
    this.mesh.receiveShadow = true;
    this.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.mesh.frustumCulled = false;
    scene.add(this.mesh);
    // a soft dark spot on the carpet under each FUEL near it (fuelSkin.js contactShadows): one
    // draw call for all of them
    this.blobs = contactShadows(FUEL.total, R);
    scene.add(this.blobs);

    const { world } = physics;
    for (let i = 0; i < FUEL.total; i++) {
      const body = world.createRigidBody(
        RAPIER.RigidBodyDesc.dynamic()
          .setTranslation(0, -10 - i * 0.2, 0)
          .setCcdEnabled(true)
          .setAngularDamping(FUEL.angularDamping)
          .setCanSleep(true),
      );
      const col = world.createCollider(
        RAPIER.ColliderDesc.ball(R)
          .setMass(FUEL.mass)
          .setRestitution(FUEL.restitution)
          .setFriction(FUEL.friction)
          .setCollisionGroups(NORMAL_GROUPS),
        body,
      );
      body.setEnabled(false);
      this.balls.push({
        id: i, body, col, state: 'off',
        pos: new THREE.Vector3(0, -10, 0), quat: new THREE.Quaternion(),
        prevVel: { x: 0, y: 0, z: 0 },
        inFlight: false, launch: null, hubFresh: false, ignoreUntil: 0, ignoring: false, held: false, inCorral: null, inHub: null, hubT: 0,
        dmg: 0, dmgDirty: false, mechTouched: false,
      });
    }
  }

  // FUEL b's wear from the last match (this.carryWear: [damage, x, y, z] by id), or none
  _carry(b) {
    const c = this.carryWear, i = 4 * b.id;
    b.dmg = c?.[i] || 0;
    b.wv = b.dmg > 0 ? [c[i + 1] * b.dmg, c[i + 2] * b.dmg, c[i + 3] * b.dmg, b.dmg] : null;
    b.dmgDirty = true;
  }

  // ------------------------------------------------------------------ staging
  // preload: FUEL preloaded in the player's robot (0..8). Remaining FUEL goes to the NEUTRAL ZONE.
  stage(preload) {
    this.outQueue = [];
    for (const b of this.balls) { this._disable(b, 'off'); b.captor = null; b.hop = null; this._carry(b); }
    let i = 0;
    const next = () => this.balls[i++];
    const neutralCount = Math.min(FUEL.neutralMax, FUEL.total - 2 * FUEL.perDepot - 2 * FUEL.perChute - preload);
    for (const s of this.field.neutralSlots(neutralCount)) this._place(next(), s.x, s.y, s.z);
    for (const a of [BLUE, RED]) for (const s of this.field.depotSlots(a)) this._place(next(), s.x, s.y, s.z);
    this.chute = { blue: [], red: [] };
    for (const a of [BLUE, RED]) {
      for (let k = 0; k < FUEL.perChute; k++) {
        const b = next();
        b.state = 'chute';
        b.chuteAlliance = a;
        this.chute[a].push(b);
      }
    }
    const pre = [];
    for (let k = 0; k < preload; k++) {
      const b = next();
      b.state = 'robot';
      pre.push(b);
    }
    // any leftovers (only if counts change) go to the NEUTRAL ZONE edges
    while (i < this.balls.length) this._place(next(), rand(-0.5, 0.5), R + 0.01, rand(-3.4, 3.4));
    this._chuteWorld = null;
    return pre;
  }

  _place(b, x, y, z) {
    b.state = 'field';
    b.inFlight = false;
    b.launch = null;
    b.hubFresh = false;
    b.inCorral = null;
    if (b.inHub) { b.inHub = null; b.col.setFriction(FUEL.friction); }
    b.body.setEnabled(true);
    b.body.setTranslation({ x, y, z }, false);
    b.body.setLinvel({ x: 0, y: 0, z: 0 }, false);
    b.body.setAngvel({ x: 0, y: 0, z: 0 }, false);
    b.body.setRotation({ x: 0, y: 0, z: 0, w: 1 }, false);
    b.col.setCollisionGroups(NORMAL_GROUPS);
    b.held = false;
    b.ignoring = false;
    b.body.sleep();
    b.pos.set(x, y, z);
    b.prevVel = { x: 0, y: 0, z: 0 };
  }

  _disable(b, state) {
    b.state = state;
    if (state !== 'robot') b.teamPass = null;
    b.body.setLinvel({ x: 0, y: 0, z: 0 }, false);
    b.body.setEnabled(false);
    b.inFlight = false;
    b.inCorral = null;
    if (b.inHub) { b.inHub = null; b.col.setFriction(FUEL.friction); }
  }

  toRobot(b, robot = null) {
    this._disable(b, 'robot');
    b.hubFresh = false;
    b.launch = null;
    if (robot) this.receivePass(b, robot);
    else b.teamPass = null;
  }

  receivePass(b, robot) {
    const pass = b.teamPass;
    if (!pass || pass.receiver === robot) return;
    if (pass.receiver || pass.sender === robot || pass.sender.alliance !== robot.alliance) {
      b.teamPass = null;
      return;
    }
    pass.receiver = robot;
    robot.stats.receivedPasses++;
  }

  _setLaunch(b, info) {
    const receiver = b.teamPass?.receiver;
    const passReceiver = receiver && receiver === info.robot && info.mode === 'hub' ? receiver : null;
    b.launch = info.by ? { by: info.by, alliance: info.alliance, legal: info.legal, t: info.t, passReceiver } : null;
    b.teamPass = info.mode === 'pass' && info.robot ? { sender: info.robot, receiver: null } : null;
  }

  // Put a ball into play at pos with velocity vel
  launch(b, pos, vel, info = {}) {
    b.state = 'field';
    b.body.setEnabled(true);
    b.body.setTranslation({ x: pos.x, y: pos.y, z: pos.z }, true);
    b.body.setLinvel({ x: vel.x, y: vel.y, z: vel.z }, true);
    b.body.setAngvel({ x: 0, y: 0, z: 0 }, true);
    b.body.wakeUp();
    b.pos.set(pos.x, pos.y, pos.z);
    b.prevVel = { x: vel.x, y: vel.y, z: vel.z };
    b.inFlight = true;
    b.hubFresh = !!info.hubFresh;
    b.inCorral = null;
    if (b.inHub) { b.inHub = null; b.col.setFriction(FUEL.friction); }
    this._setLaunch(b, info);
    // thrown in from the OUTPOST AREA (behind the ALLIANCE WALL): not "out" until it has entered
    b.fromOutside = info.fromOutside ? (info.t ?? 0) : null;
    if (info.ignoreRobot) {
      b.col.setCollisionGroups(NO_ROBOT_GROUPS);
      b.held = false;
      b.ignoring = true;
      b.ignoreUntil = (info.t ?? 0) + info.ignoreRobot;
    } else {
      b.col.setCollisionGroups(NORMAL_GROUPS);
      b.held = false;
      b.ignoring = false;
    }
  }

  // A FUEL a robot's physical ball path (js/mech/phys8793.js) has hold of: it stays a body on the
  // FIELD, moved by that robot's wheels and surfaces, and doesn't hit the robot's own colliders,
  // nor (the mechanism working that out) the other FUEL it holds (re-asked every step; once it
  // isn't, unown(): it's solid to FUEL again, and to robots as soon as it's clear of them)
  own(b, t) {
    if (!b.held) b.col.setCollisionGroups(HELD_GROUPS);
    b.held = true;
    b.ignoring = true;
    b.ignoreUntil = t + 0.05;
    b.inFlight = false;
    b.launch = null;
    b.hubFresh = false;
  }
  // (solid: to robots too, at once, where the robot's colliders push it off it: one let go against
  // its bumpers, not inside it)
  unown(b, solid = false) {
    if (!b.held) return;
    b.held = false;
    if (solid) {
      b.col.setCollisionGroups(NORMAL_GROUPS);
      b.ignoring = false;
    } else b.col.setCollisionGroups(NO_ROBOT_GROUPS);
  }
  // ...and one it has just shot out: in flight from where it is, as a launch
  release(b, info) {
    this.unown(b);
    const v = b.body.linvel();
    b.prevVel = { x: v.x, y: v.y, z: v.z };
    b.inFlight = true;
    this._setLaunch(b, info);
    b.ignoreUntil = (info.t ?? 0) + (info.ignoreRobot ?? 0.35);
  }

  // ------------------------------------------------------------------ per physics step
  preStep(dt) {
    const k = FUEL.dragK;
    for (const b of this.balls) {
      if (b.state !== 'field') continue;
      const body = b.body;
      if (body.isSleeping()) continue;
      const v = body.linvel();
      let vx = v.x, vy = v.y, vz = v.z;
      const sp = Math.hypot(vx, vy, vz);
      if (sp > 0.3) {
        // (the Magnus lift of its spin, from the velocity before the drag's step: ballistics.js
        // magnus; not on one a robot's mechanisms have hold of, which move it themselves)
        if (!b.held) {
          const A = magnus(v, body.angvel(), LIFT);
          vx += A.x * dt; vy += A.y * dt; vz += A.z * dt;
        }
        const f = Math.max(0, 1 - k * sp * dt);
        vx *= f; vy *= f; vz *= f;
      }
      // inside the HUB the load is pressed down harder (HUB.extraGravity), so it keeps moving
      if (b.inHub) vy -= HUB.extraGravity * dt;
      const grounded = b.pos.y < R + 0.012 && Math.abs(vy) < 0.35;
      if (grounded) {
        // carpet rolling resistance: slow the roll and the spin together. (Forcing the spin to
        // v/R here would fight the contact solver, which rolls the ball about its slightly
        // sunken contact point, and bleed off speed every step.)
        const hs = Math.hypot(vx, vz);
        const dec = FUEL.rollDecel * dt;
        const f = hs <= dec + 0.01 ? 0 : (hs - dec) / hs;
        vx *= f; vz *= f;
        const w = body.angvel();
        body.setAngvel({ x: w.x * f, y: w.y * f, z: w.z * f }, false);
      }
      body.setLinvel({ x: vx, y: vy, z: vz }, false);
    }
  }

  postStep(dt, t) {
    for (const b of this.balls) {
      if (b.state !== 'field') continue;
      const body = b.body;
      if (body.isSleeping()) continue;
      const p = body.translation();
      b.pos.set(p.x, p.y, p.z);
      const v = body.linvel();
      const ex = b.prevVel.x, ey = b.prevVel.y - 9.81 * dt, ez = b.prevVel.z;
      // (a hard knock wears its skin: drawn only, fuelDamage.js. Not one a robot's mechanisms or
      // intake moved this step: they set its velocity, and wear it themselves)
      if (b.mechTouched) b.mechTouched = false;
      else if (!b.held && !b.captor) impactDamage(b, v.x - ex, v.y - ey, v.z - ez);
      if (b.inFlight || b.hubFresh) {
        // detect contact with anything: velocity deviating from free flight
        const dev = Math.hypot(v.x - ex, v.y - ey, v.z - ez);
        const sp = Math.hypot(v.x, v.y, v.z);
        if (dev > 0.35 + 0.03 * sp * sp * dt * 60 || p.y < R + 0.015) {
          b.inFlight = false;
          b.hubFresh = false;
        }
      }
      b.prevVel = { x: v.x, y: v.y, z: v.z };
      // (one let go, coming down, is solid to robots again as soon as it's clear of them, its time
      // up or not: a weak shot from 4414 that fell back beside it within the 0.35 s went in through
      // its side under the hopper and lay under the frame, tools/under-frame.mjs)
      if (b.ignoring && (t >= b.ignoreUntil || (!b.held && v.y < -0.5))) {
        // (not while it's still inside a robot: solid again there, it would be stuck in it)
        if (this._inRobot(p)) b.ignoreUntil = t + 0.1;
        else {
          b.col.setCollisionGroups(NORMAL_GROUPS);
          b.held = false;
          b.ignoring = false;
        }
      }
    }
  }

  // whether a FUEL at p is well inside a robot's bumpers or frame (more than ~3 cm in)
  _inRobot(p) {
    this._core ||= new RAPIER.Ball(0.6 * R);
    let hit = false;
    this.physics.world.intersectionsWithShape(p, { x: 0, y: 0, z: 0, w: 1 }, this._core, () => { hit = true; return false; },
      undefined, IN_ROBOT_QUERY);
    return hit;
  }

  // whether a FUEL put down at (x, z) would be clear of every robot: 0.45 m from its bumpers (an
  // intake reaches 0.33 m past them)
  _clearOfRobots({ x, z }) {
    this._clear ||= new RAPIER.Ball(R + 0.45);
    let hit = false;
    this.physics.world.intersectionsWithShape({ x, y: R + 0.02, z }, { x: 0, y: 0, z: 0, w: 1 }, this._clear, () => { hit = true; return false; },
      undefined, IN_ROBOT_QUERY);
    return !hit;
  }

  // ------------------------------------------------------------------ per frame
  update(dt, t) {
    const m = this.match;
    for (const b of this.balls) {
      if (b.state !== 'field') continue;
      const p = b.pos;
      // The HUB: FUEL that drops out of the bottom of the funnel is scored (it falls past the
      // HUB's sensors), then rolls down the ramp inside and out through the exit in the NEUTRAL
      // ZONE face. Once it's off the exit lip it's "released by the HUB" (hubFresh) until it
      // touches the carpet.
      if (b.inHub) {
        const c = Field.hubCenter(b.inHub), s = b.inHub === BLUE ? 1 : -1;
        const u = s * (p.x - c.x);
        if (u > HUB.size / 2 + 0.1 + R * 0.6 || p.y < HUB.exitHeight - 0.25) {
          b.inHub = null;
          b.hubFresh = true;
          b.col.setFriction(FUEL.friction);
          const v = b.body.linvel();
          // (a calibration can slow it across the carpet as it leaves: hubExitScale, 1 here. The
          // FRSim benchmark, tools/nn/frsim-transfer.mjs, matches FRSim REBUILT's HUB, whose FUEL
          // come to rest about 3 m past the HUB's centre rather than 4.2 m)
          if (this.hubExitScale !== 1) {
            v.x *= this.hubExitScale;
            v.z *= this.hubExitScale;
            b.body.setLinvel(v, true);
          }
          // (and can turn it either way, as FRSim's HUB spreads FUEL wider: hubExitSpread, 0 here)
          if (this.hubExitSpread > 0) {
            const turn = rand(-this.hubExitSpread, this.hubExitSpread), c = Math.cos(turn), sn = Math.sin(turn);
            const vx = v.x * c - v.z * sn, vz = v.x * sn + v.z * c;
            v.x = vx;
            v.z = vz;
            b.body.setLinvel(v, true);
          }
          b.prevVel = { x: v.x, y: v.y, z: v.z };
        } else {
          b.body.wakeUp(); // never parked inside: the load keeps flowing out
          continue;
        }
      } else if (p.y < HUB.funnelBottomY && p.y > HUB.exitHeight - 0.05 && !b.captor) {
        for (const a of [BLUE, RED]) {
          const c = Field.hubCenter(a);
          if (Math.abs(p.x - c.x) < HUB.size / 2 - 0.05 && Math.abs(p.z - c.z) < HUB.size / 2 - 0.05) {
            this._enterHub(b, a, t);
            break;
          }
        }
        if (b.inHub) continue;
      }
      // Corral (behind the OUTPOST base opening) — still on the carpet but off the FIELD
      b.inCorral = null;
      if (Math.abs(p.x) > HALF_L + 0.02) {
        for (const a of [BLUE, RED]) {
          const c = this.field.outposts[a].corral;
          if (p.x > c.x0 - 0.05 && p.x < c.x1 + 0.05 && p.z > c.z0 - 0.05 && p.z < c.z1 + 0.05 && p.y < 0.5) b.inCorral = a;
        }
      }
      if (b.inCorral) continue;
      if (b.fromOutside !== null && b.fromOutside !== undefined) {
        const inside = Math.abs(p.x) < HALF_L && Math.abs(p.z) < HALF_W;
        if (inside) b.fromOutside = null;
        else if (t - b.fromOutside < 3) continue;
      }
      // left the FIELD
      const out = Math.abs(p.x) > HALF_L + 0.08 || Math.abs(p.z) > HALF_W + 0.08 || p.y < -0.5;
      // (no G405 for it: referees only call FUEL launched out on purpose, which nothing here does)
      if (out) {
        const rx = clamp(p.x, -HALF_L + 0.35, HALF_L - 0.35);
        const rz = clamp(p.z, -HALF_W + 0.35, HALF_W - 0.35);
        this._disable(b, 'out');
        this.outQueue.push({ b, at: t + rand(3, 6), x: rx, z: rz });
      }
    }

    // field staff returning FUEL that left the FIELD
    for (let i = this.outQueue.length - 1; i >= 0; i--) {
      const q = this.outQueue[i];
      if (t < q.at) continue;
      // (where no robot is: along the edge to the nearest spot clear of their bumpers and intakes,
      // or a moment later. Put down where one stood, it came back inside its bumper or under its
      // intake, and lay under the frame: 2056 and 341 waiting at the OUTPOST, tools/under-frame.mjs)
      const at = [0, 0.5, -0.5, 1, -1, 1.5, -1.5, 2, -2].map((d) => ({ x: q.x, z: clamp(q.z + d, -HALF_W + 0.35, HALF_W - 0.35) })).find((c) => this._clearOfRobots(c));
      if (!at) { q.at = t + 0.5; continue; }
      this.outQueue.splice(i, 1);
      this.launch(q.b, { x: at.x, y: R + 0.02, z: at.z }, { x: 0, y: 0, z: 0 }, {});
      q.b.inFlight = false;
    }
  }

  _enterHub(b, alliance, t) {
    if (this.match) this.match.fuelEnteredHub(alliance, b, t);
    b.teamPass = null;
    b.inHub = alliance;
    b.hubT = t;
    // tumbling through the slick inside, it barely grips the FUEL round it, so the load slides
    // out rather than locking into an arch over the exit
    b.col.setFriction(HUB.fuelFriction);
    b.launch = null;
    b.inFlight = false;
  }

  // ------------------------------------------------------------------ chute helpers
  chuteCount(a) { return this.chute[a].length; }

  takeFromChute(a) { return this.chute[a].shift() || null; }

  addToChute(a, b) {
    this._disable(b, 'chute');
    b.chuteAlliance = a;
    this.chute[a].push(b);
  }

  corralBalls(a) { return this.balls.filter((b) => b.state === 'field' && b.inCorral === a); }

  // ------------------------------------------------------------------ rendering
  sync() {
    const mesh = this.mesh;
    const m = new THREE.Matrix4();
    const one = new THREE.Vector3(1, 1, 1);
    for (const b of this.balls) {
      if (b.state === 'field') {
        if (!b.body.isSleeping()) {
          const r = b.body.rotation();
          b.quat.set(r.x, r.y, r.z, r.w);
        }
        m.compose(b.pos, b.quat, one);
        mesh.setMatrixAt(b.id, m);
      } else if (b.state !== 'chute') {
        mesh.setMatrixAt(b.id, HIDDEN);
      }
    }
    // the squeezed ones flattened where they're pressed (each patch's normal into the ball's own
    // frame, as it's drawn turned), the rest round again
    const tc = this.touch, qi = new THREE.Quaternion(), nv = new THREE.Vector3();
    let dirty = false;
    for (const b of this.squashed) if (!b.squash || b.state !== 'field') {
      for (const a of tc) a.array.set([0, 1, 0, 1], 4 * b.id);
      this.squashed.delete(b);
      dirty = true;
    }
    for (const b of this.balls) {
      if (!b.squash || b.state !== 'field') continue;
      qi.copy(b.quat).invert();
      tc.forEach((a, j) => {
        const p = b.squash[j];
        if (!p) { a.array.set([0, 1, 0, 1], 4 * b.id); return; }
        nv.set(p[0], p[1], p[2]).applyQuaternion(qi);
        a.array.set([nv.x, nv.y, nv.z, p[3]], 4 * b.id);
      });
      this.squashed.add(b);
      dirty = true;
    }
    if (dirty) for (const a of tc) a.needsUpdate = true;
    // wear (b.dmg): only the ones that changed
    const da = this.dmgAttr.array;
    let dd = false;
    for (const b of this.balls) if (b.dmgDirty) { wearSlot(b, da, 4 * b.id); b.dmgDirty = false; dd = true; }
    if (dd) this.dmgAttr.needsUpdate = true;
    // FUEL waiting in the OUTPOST CHUTES
    for (const a of [BLUE, RED]) {
      const slots = this.field.outposts[a].chuteSlots;
      const list = this.chute[a];
      for (let k = 0; k < list.length; k++) {
        const sl = slots[k % slots.length];
        const w = sl.chute.localToWorld(sl.local.clone());
        m.makeTranslation(w.x, w.y, w.z);
        mesh.setMatrixAt(list[k].id, m);
      }
    }
    mesh.instanceMatrix.needsUpdate = true;
  }

  // the contact shadows from where the FUEL are drawn (after sync, or the physics thread's state)
  drawShadows() {
    this.blobs.place(this.mesh.instanceMatrix.array);
  }

  // how many are worn (b.dmg over 0.1), badly (over 0.5) and broken
  damageCounts() {
    const c = { scuffed: 0, torn: 0, broken: 0, max: 0 };
    for (const b of this.balls) {
      if (b.dmg > 0.1) c.scuffed++;
      if (b.dmg > 0.5) c.torn++;
      if (b.dmg >= 1) c.broken++;
      c.max = Math.max(c.max, b.dmg);
    }
    return c;
  }

  counts() {
    const c = { field: 0, robot: 0, hub: 0, chute: 0, out: 0, off: 0, corral: 0 };
    for (const b of this.balls) {
      c[b.inHub ? 'hub' : b.state] = (c[b.inHub ? 'hub' : b.state] || 0) + 1;
      if (b.inCorral) c.corral++;
    }
    return c;
  }
}

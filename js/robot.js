import * as THREE from 'three';
import { RAPIER, yawQuat } from './physics.js';
import {
  BLUE, RED, HALF_L, HALF_W, HUB, FUEL, TOWER, TRENCH, GROUP, groups, IN,
} from './constants.js';
import { BUMPER_T, BUMPER_Y0, BUMPER_Y1, fitsTrench, fixedExit, foldTop, frameShape, offsetShape, modulePoints } from './robotConfigs.js';
import { buildRobotModel, addClimberVisual, BUMP_Y1 } from './robotModels.js';
import { Hopper, measureCapacity, intakePush, fuelForce } from './hopper.js';
import { ShotTable, solveMovingShot, trajectoryPoints, spinFor } from './ballistics.js';
import { Field } from './field.js';
import { TRENCH_ARMS, underTrench } from './nav.js';
import { Drivetrain, SwerveDrive } from './drivetrain.js';
import { Localizer } from './localize.js';
import { Physical8793 } from './mech/phys8793.js';
import { Physical2910 } from './mech/phys2910.js';
import { Physical1678 } from './mech/phys1678.js';
import { Physical341 } from './mech/phys341.js';
import { Physical581 } from './mech/phys581.js';
import { Physical604 } from './mech/phys604.js';
import { Physical4414 } from './mech/phys4414.js';
import { Physical1114 } from './mech/phys1114.js';
import { Physical1706 } from './mech/phys1706.js';
import { Physical2056 } from './mech/phys2056.js';
import { Physical7769 } from './mech/phys7769.js';
import { Physical1690 } from './mech/phys1690.js';
import { Physical6328 } from './mech/phys6328.js';
const PHYSICAL = { 8793: Physical8793, 2910: Physical2910, 1678: Physical1678, 341: Physical341, 581: Physical581, 604: Physical604, 4414: Physical4414, 1114: Physical1114, 1706: Physical1706, 1690: Physical1690, 6328: Physical6328 };
import { clamp, wrapAngle, approach, approachAngle, gauss, DEG, rand } from './util.js';
import { wearSlot } from './fuelDamage.js';
import { spinBlurBegin, spinBlurEnd } from './spinBlur.js';
PHYSICAL[2056] = Physical2056; // (2056's physical mechanisms: js/mech/phys2056.js)
PHYSICAL[7769] = Physical7769; // (7769's physical mechanisms: js/mech/phys7769.js)

const WHEEL_R = 0.05;
const TIP_RATE = 2.5; // rad/s: the most a robot pitches or rolls (see preStep)
const TIP_DAMP = 4;   // 1/s: how fast pitching and rolling die down (tires, frame flex)
// The velocity a moving shot is aimed with (aimVel): the chassis' own, smoothed over AIM_VEL_TAU
// (s). From one step to the next the chassis jitters by 1-2 cm/s (a dumping load pushing on it,
// the tires' contact while driving), which has no bearing on where a FUEL goes. Aimed with each
// step's velocity, a chassis-aimed shot flickered 0.35-0.75 deg a step and the heading's feed-
// forward (the aim's rate) 1.4 rad/s either way, so the heading loop turned the chassis back and
// forth at 60 Hz as hard as its drive turns it (~40 rad/s^2). The 10-15 kg load isn't part of the
// chassis' body (FUEL resting on its surfaces): swung back and forth by the hopper's walls, it
// pushed the chassis 1-2 cm/s sideways every step, the next step's aim flickered as much again,
// and the heading drifted 3.5 deg off through a dump standing still (1114's), 9-12 deg weaving
// (2910's, 1678's, 581's). 0.05 s cuts a step-to-step flicker 11x (that loop's gain to ~0.4),
// and lags a 2.4 m/s^2 weave by 0.12 m/s (0.12 m at a second's flight, inside the HUB's opening),
// about the time a FUEL takes up the feed path anyway. Turrets aim with velocityAt (unchanged:
// their aim doesn't turn the chassis)
const AIM_VEL_TAU = 0.05;
// The chassis heading loop's gain near the aim (1/s; a chassis-aimed shooter's, Robot._shooter). The
// swerve follows a yaw-rate command within a step or two (its modules' velocity loops), up to what
// its tires turn it at (maxAlpha, ~40 rad/s^2), so the loop can be stiff: at 14/s its time constant is
// 0.07 s (8.6 steps) and it asks no more than maxAlpha to stop within 11 deg; past 16 deg the time-optimal
// profile takes over. (It was 7/s: linear to 65 deg, so the profile hardly ever ran, and with the
// aim's feed-forward a 40 deg turn in took 0.42 s; now 0.28 s, without overshoot.)
const AIM_GAIN = 14;
// what the wheels drive on: the floor, and a FUEL a wheel stands on (pressed into the carpet by the
// robot's weight, it doesn't roll away under the tread). Wheels sit inside the bumpers, so one only
// stands on a FUEL when the robot is up on FUEL: without it, a robot landing off a BUMP onto FUEL, or
// riding up onto the NEUTRAL ZONE's, was stranded there for the rest of the match, its wheels turning
// in the air (2056 in 1 of 6 matches once FUEL under its nose met its bumper, tools/under-frame.mjs);
// a real one crawls off. (A FUEL in a robot's ball path is HELD, not BALL: no wheel stands on it.)
const FLOOR_QUERY = groups(GROUP.WHEEL, GROUP.STATIC | GROUP.TERRAIN | GROUP.BALL);
const R = FUEL.radius;
// FUEL the intake has grabbed is held by the rollers: it still hits field structures, but not
// this robot, other FUEL, or the floor features the robot is driving over
const CAPTURED_GROUPS = groups(GROUP.BALL, GROUP.STATIC);
const INTAKE_SPEED = 3.5; // m/s the rollers pull FUEL in (cfg.intake.pull overrides)
// A FUEL goes in only once the one before it is out of the way: while one is within BLOCK_D of
// the entry, the next waits in the mouth HOLD_GAP out from it and pushes it on in. The rollers
// stall once one has waited STALL_T (the hopper is full, for now), and it stays jammed in the
// mouth, behind the rollers, until the load gives way.
const BLOCK_D = 2 * R * 0.85;
const HOLD_GAP = 2 * R * 0.9;
// The intake's front roller (where it is when deployed: its front edge at intake.reach past the
// bumper, about level with the middle of the FUEL it scoops off the carpet, the height of the
// intake's collider that pushes what it can't take): FUEL is grabbed only when it touches it,
// within how far the roller squeezes it (intake.squeeze, in)
const ROLLER_R = 0.032;
const ROLLER_Y = 0.1;
const STALL_T = 0.35;
const FULL_T = 0.75; // s stalled: full
const FEED_SPEED = 7;     // m/s up the feed path into the shooter
const D_LANE = 2 * R;    // a lane's indexer takes the next FUEL once the last one is this far along
const CLIMB_LIFT = [0, 0.16, 0.74, 1.2]; // body lift to satisfy LEVEL 1/2/3 criteria

let robotCount = 0;

const _q = new THREE.Quaternion(), _v = new THREE.Vector3(), _v2 = new THREE.Vector3();

// Where a turret goes (rad from the middle of its travel, hard stops at +-lim): rel, the target's
// bearing from that middle; cur, where it is. While it shoots it stays on the side it's on: past a
// stop (up to HOLD past it) it holds there and says how far over (over: the chassis turns the rest) instead of unwinding
// most of a turn to the same bearing the other way round, not shooting the whole way. Not shooting,
// it moves over to the way round nearest the middle once it's within UNWIND of a stop, so the next
// shot starts with room both ways.
const TENV = globalThis.process?.env ?? {};
// (off by default: in matches, 4414, 2056 and 8793 against 2910, champs, seeds 1-2, holding at a
// stop while shooting launched less than swinging round (4414 901 -> 728-808, 2056 632 -> 483-520,
// 8793 435 -> 320-423 FUEL a match, with or without the chassis turning), and unwinding toward the
// middle between shots alone came out even (563/415/189 points from 558/428/195): the turret swings
// to the nearest way round, as before. TURRET_HOLD=60 TURRET_UNWIND=30 to try them)
const UNWIND = Number(TENV.TURRET_UNWIND ?? -1) * DEG, HOLD = Number(TENV.TURRET_HOLD ?? 0) * DEG, TURRET_ASSIST = Number(TENV.TURRET_ASSIST ?? 1) > 0;
export function turretGoal(rel, cur, lim, shooting) {
  const b = cur + wrapAngle(rel - cur); // (the target's bearing the way round it's turned now)
  const cands = [rel, rel + 2 * Math.PI, rel - 2 * Math.PI].filter((a) => Math.abs(a) <= lim);
  if (shooting) {
    if (Math.abs(b) <= lim) return { goal: b, over: 0, reach: true };
    // (just past the stop: hold and let the chassis turn; far past it, as when the target jumps,
    // the turret's quicker the other way round)
    const g = clamp(b, -lim, lim);
    if (Math.abs(b - g) < HOLD || !cands.length) return { goal: g, over: b - g, reach: false };
    return { goal: cands.reduce((a, c) => (Math.abs(c - cur) < Math.abs(a - cur) ? c : a)), over: 0, reach: true };
  }
  if (!cands.length) return { goal: clamp(rel, -lim, lim), over: 0, reach: false };
  const mid = cands.reduce((a, c) => (Math.abs(c) < Math.abs(a) ? c : a));
  const goal = Math.abs(b) <= lim && Math.abs(b) < lim - UNWIND ? b : mid;
  return { goal, over: 0, reach: true };
}

export class Robot {
  constructor({ cfg, alliance, physics, scene, field, fuel, match, climber }) {
    this.cfg = cfg;
    this.alliance = alliance;
    this.physics = physics;
    this.scene = scene;
    this.field = field;
    this.fuel = fuel;
    this.match = match;
    this.climberCfg = climber;

    const T = BUMPER_T;
    this.uid = ++robotCount; // tells robots apart (two can share an alliance and a model)
    this.halfL = cfg.frame.length / 2 + T;
    this.halfW = cfg.frame.width / 2 + T;
    this.height = cfg.height;

    // ---- model
    this.model = buildRobotModel(cfg, alliance);
    if (climber && !cfg.climber) addClimberVisual(this.model, cfg); // a built-in climber is in the model
    this.visual = new THREE.Group();
    this.visual.add(this.model.root);
    scene.add(this.visual);

    // ---- shot tables (hub + pass), built from the drag model
    const sh = cfg.shooter;
    // a fixed shooter fires along the robot's heading, or straight out the back (2910)
    this.aimOffset = sh.type === 'fixed' && sh.facing === 'back' ? Math.PI : 0;
    const h0 = sh.type === 'fixed' ? (sh.hood ? (deg) => fixedExit(sh, deg).y : sh.exit.y) : sh.exitY;
    // (spin: the backspin its FUEL leave with, R w / v, where its shooter is simulated and spins
    // them: the Magnus lift is in their flight; a generic robot's leave without)
    const spin = sh.spin ?? 0;
    this.hubTable = new ShotTable({
      h0, Ht: HUB.targetHeight, hoodMin: sh.hoodMin, hoodMax: sh.hoodMax, speedMax: sh.speedMax, mode: 'hub',
      clearDist: HUB.size / 2 + FUEL.radius + 0.02, clearHeight: HUB.rimFront + FUEL.radius + 0.04, spin,
    });
    // (passes: a 55 deg lob where that reaches, flatter past it; out to the FIELD's diagonal and past,
    // where beyond its reach its longest throw goes anyway and falls short: ballistics.js ShotTable)
    this.passTable = new ShotTable({ h0, Ht: FUEL.radius + 0.02, hoodMin: sh.hoodMin, hoodMax: sh.hoodMax, speedMax: sh.speedMax, mode: 'pass', passTheta: 55, dMax: 22, spin });

    // turret shooters: one or more turrets (971 has two), each aiming itself
    this.turrets = sh.type === 'turret' ? (sh.turrets || [sh.turretPos]) : [];
    this.hopper = new Hopper(cfg.bay);
    // the drivetrain: force vs speed from its motors, gearing, battery and tires
    const [mx, mz] = modulePoints(cfg)[0];
    this.drivetrain = new Drivetrain(cfg.drive, cfg.mass, cfg.frame.length, cfg.frame.width, Math.hypot(mx, mz));
    // the four modules that actually drive it (drivetrain.js): steering, motors, tires
    this.swerve = new SwerveDrive(this.drivetrain, modulePoints(cfg));
    // what its code knows of its pose, which its aim works from (js/localize.js; game.js inits it)
    this.loc = new Localizer(this);
    const ext = cfg.storage.extLen || 0;
    // retracted: hopper in and any lid (1678's, on the climber) down
    this.intakePush = intakePush(cfg); // N: how hard the intake shoves FUEL into the hopper
    this.geoCap = { retracted: measureCapacity(cfg.bay, cfg.bay.x1, 0, this.intakePush), extended: measureCapacity(cfg.bay, cfg.bay.x1 + ext, 1, this.intakePush) };
    // a compacting intake folding in crams the load harder than the roller packs it (compactPush):
    // what the hopper holds without its extension, packed that hard
    if (cfg.intake.compacts) this.geoCap.compacted = Math.max(this.geoCap.retracted, measureCapacity(cfg.bay, cfg.bay.x1, 0, cfg.intake.compactPush ?? this.intakePush));
    // the team's own capacity (storage.capacity, where it's known) caps what the modeled hopper
    // holds: the intake stops taking FUEL at it (_settleCaptured), and the hopper retracted, or
    // compacted, holds as much less in proportion (or the team's retracted number)
    const real = cfg.storage.capacity;
    this.capLimited = !!real && real < this.geoCap.extended;
    if (this.capLimited) {
      const k = real / this.geoCap.extended, g = this.geoCap;
      g.retracted = Math.min(g.retracted, cfg.storage.retracted ?? Math.round(g.retracted * k));
      if (g.compacted !== undefined) g.compacted = Math.min(g.compacted, Math.max(g.retracted, Math.round(g.compacted * k)));
      g.extended = real;
    }
    this._createBody();
    // a robot built of its physical mechanisms (8793's, js/mech/phys8793.js): its FUEL stay bodies
    // moved by its rollers and wheels, instead of the Hopper's held FUEL
    this.phys = cfg.physical ? new PHYSICAL[cfg.physical](this) : null;
    this.reset();
  }

  _createBody() {
    const { world } = this.physics;
    const cfg = this.cfg;
    // free to pitch and roll: it rides up BUMPS, over DEPOT barriers and onto jammed FUEL on
    // its wheels (the drive only commands the horizontal velocity and the yaw rate)
    const desc = RAPIER.RigidBodyDesc.dynamic()
      .setCcdEnabled(true)
      .setCanSleep(false)
      .setLinearDamping(0)
      .setAngularDamping(0); // (pitch and roll are damped in preStep: the yaw is the drive's)
    this.body = world.createRigidBody(desc);
    const robotGroups = groups(GROUP.ROBOT, GROUP.STATIC | GROUP.TERRAIN | GROUP.BALL | GROUP.ROBOT_BARRIER | GROUP.ROBOT | GROUP.INTAKE);
    const y0 = BUMPER_Y0, y1 = BUMPER_Y1;
    // Bumpers: straight up and down, so two robots meet face to face and push level (a fully
    // rounded top lets one ride up the other and lever it over); the bottom edge is chamfered, so a
    // pile of FUEL can still lift it rather than stop it dead, and the top edge a little (the pool
    // noodles are round), so a robot that lands on another's bumper slides off rather than
    // perching there. Rounded corners in plan.
    // The hull follows the frame's own shape (frameShape: 4414's cut corners, 4946's round back),
    // BUMPER_T out, with rounded corners in plan.
    const bc = 0.03, cr = 0.04, pts = [];
    const shape = frameShape(cfg);
    for (const [y, inset] of [[y0, bc], [y0 + bc, 0], [y1 - 0.025, 0], [y1, 0.025]]) {
      for (const [x, z] of offsetShape(shape, BUMPER_T - inset - cr)) {
        for (let k = 0; k < 8; k++) { const a = (k / 8) * Math.PI * 2; pts.push(x + cr * Math.cos(a), y, z + cr * Math.sin(a)); }
      }
    }
    const bumper = RAPIER.ColliderDesc.convexHull(new Float32Array(pts))
      .setMass(cfg.mass * 0.15)
      .setFriction(0.05).setFrictionCombineRule(RAPIER.CoefficientCombineRule.Min)
      .setRestitution(0.1)
      .setCollisionGroups(robotGroups);
    this.bumperCollider = world.createCollider(bumper, this.body);
    const sL = cfg.frame.length / 2, sW = cfg.frame.width / 2;
    // the frame and superstructure above the bumpers: solid to the field and to other robots (a
    // robot coming down off a BUMP onto another lands on it, not through it); level robots only
    // meet bumper to bumper, since the frame sits inside the bumpers
    // (its lower edge chamfered, so a frame that ends up on another robot's bumper slides off)
    const up = [];
    for (const [x, z] of offsetShape(shape, -0.05)) up.push(x, y1, z);
    for (const [x, z] of shape) up.push(x, y1 + 0.05, z, x, this.height, z);
    const upper = RAPIER.ColliderDesc.convexHull(new Float32Array(up))
      .setMass(cfg.mass * 0.3)
      .setFriction(0.05).setFrictionCombineRule(RAPIER.CoefficientCombineRule.Min)
      .setRestitution(0.1)
      .setCollisionGroups(groups(GROUP.ROBOT, GROUP.STATIC | GROUP.TERRAIN | GROUP.BALL | GROUP.ROBOT_BARRIER | GROUP.ROBOT | GROUP.INTAKE));
    const frame = this.frameCollider = world.createCollider(upper, this.body);
    // a TRENCH arm stops the frame only if it reaches the arm: its highest corner, where it is now
    // or rising to by the end of the step, up to the arm's underside (js/physics.js underArm:
    // without this, driving in under the arm with a few mm to spare caught on its edge)
    {
      const body = this.body, dt = world.timestep, n = up.length / 3;
      this.physics.passesUnder(frame, () => {
        const p = body.translation(), q = body.rotation(), v = body.linvel(), w = body.angvel(), c = body.worldCom();
        // (the body's rotation, as rows)
        const rx = [1 - 2 * (q.y * q.y + q.z * q.z), 2 * (q.x * q.y - q.w * q.z), 2 * (q.x * q.z + q.w * q.y)];
        const ry = [2 * (q.x * q.y + q.w * q.z), 1 - 2 * (q.x * q.x + q.z * q.z), 2 * (q.y * q.z - q.w * q.x)];
        const rz = [2 * (q.x * q.z - q.w * q.y), 2 * (q.y * q.z + q.w * q.x), 1 - 2 * (q.x * q.x + q.y * q.y)];
        let top = -Infinity;
        for (let i = 0; i < n; i++) {
          const x = up[3 * i], y = up[3 * i + 1], z = up[3 * i + 2];
          const wx = p.x + rx[0] * x + rx[1] * y + rx[2] * z, wy = p.y + ry[0] * x + ry[1] * y + ry[2] * z, wz = p.z + rz[0] * x + rz[1] * y + rz[2] * z;
          // (the corner's own velocity: the body's at its center of mass plus its turning)
          const vy = v.y + w.z * (wx - c.x) - w.x * (wz - c.z);
          top = Math.max(top, wy + Math.max(0, vy) * dt);
        }
        return top;
      });
    }
    // most of a robot's weight is low (drivetrain, battery, motors): mass only, it touches nothing
    world.createCollider(RAPIER.ColliderDesc.cuboid(sL, 0.03, sW).setTranslation(0, 0.05, 0).setMass(cfg.mass * 0.5).setCollisionGroups(0), this.body);
    this.wheelPts = [];
    for (const [mx, mz] of modulePoints(cfg)) {
      {
        this.wheelPts.push({ x: mx, z: mz });
        const w = RAPIER.ColliderDesc.ball(WHEEL_R)
          .setTranslation(mx, WHEEL_R, mz)
          .setMass(cfg.mass * 0.0125)
          .setFriction(0).setFrictionCombineRule(RAPIER.CoefficientCombineRule.Min)
          .setRestitution(0)
          .setCollisionGroups(groups(GROUP.WHEEL, GROUP.STATIC | GROUP.TERRAIN | GROUP.ROBOT_BARRIER | GROUP.BALL));
        world.createCollider(w, this.body);
      }
    }
    // extending hopper section: a real collider that slides out with the hopper
    const st = this.cfg.storage;
    this.hopperCollider = null;
    // (not where the extension is the space over a folding intake, 8793's and 341's: the arm is
    // its own collider; storage.box: where the sliding section's extents are known, from its CAD,
    // { y0, y1, hw }: 604's box over its arm is a real one; false where the intake's own collider
    // is the sliding section, 581's, whose side panels and front plate are the hopper's front)
    const box = st.box;
    if (st.extLen && box !== false && (!cfg.intake.fold || box)) {
      const y0 = box ? box.y0 : 0.17, y1 = box ? box.y1 : this.height;
      this.hopperHalfH = (y1 - y0) / 2;
      this.hopperY = y0 + this.hopperHalfH;
      const hx = st.extLen / 2, hy = this.hopperHalfH, hz = box ? box.hw : cfg.frame.width / 2 - 0.02;
      // (storage.lip: [x, y], robot frame with it all the way out: its front's bottom edge cut back
      // from x along its bottom to y up its front, where its CAD's front comes down only to y over
      // the intake's roller (1114's crossbar, 1706's front plate) and loose FUEL the roller was
      // lifting into the mouth caught on the box's corner there; tools/fuel-contacts.mjs)
      let shape = RAPIER.ColliderDesc.cuboid(hx, hy, hz);
      if (st.lip) {
        const cx = cfg.frame.length / 2 + hx, pts = [];
        for (const z of [-hz, hz]) {
          for (const [x, y] of [[-hx, -hy], [-hx, hy], [hx, hy], [hx, st.lip[1] - this.hopperY], [st.lip[0] - cx, -hy]]) pts.push(x, y, z);
        }
        shape = RAPIER.ColliderDesc.convexHull(new Float32Array(pts));
      }
      this.hopperCollider = world.createCollider(
        shape
          .setTranslation(cfg.frame.length / 2 - st.extLen / 2, this.hopperY, 0)
          // (a box whose CAD gives it: its weight's in cfg.mass already, 604's BOM)
          .setMass(box ? 0 : 0.5)
          .setFriction(0.05).setRestitution(0.1)
          .setCollisionGroups(0),
        this.body,
      );
      // what of it meets the field's walls: its twin, slick against them (the Min rule, 0.1: it
      // slides along a wall rather than dragging on it; as an intake arm's), so that FUEL still meet the
      // box itself at its own friction (FUEL take the Average rule: the Min rule on the box itself
      // would make it slicker to FUEL too)
      this.hopperWall = world.createCollider(
        shape.setMass(0).setDensity(0).setFriction(0.1).setFrictionCombineRule(RAPIER.CoefficientCombineRule.Min),
        this.body,
      );
    }
    // What sticks up out of the top is solid too, where it really is (no invisible slabs): 1678's
    // lid and 8793's folding intake arm (rigid: they stop the robot at a TRENCH arm), and the FUEL
    // a load pushes up under a net (the net lies over it; a sphere per FUEL above the frame's top,
    // moved with it each step, for other robots). A TRENCH arm meets that FUEL in the hopper
    // instead, where it's soft: pushed hard enough, the load squashes down and goes under.
    this.topY = this.topLoad = this.topStowed = this.height;
    this.growTop = this.loadTop = this.loadHighT = 0;
    const bay = cfg.bay;
    const solid = groups(GROUP.ROBOT, GROUP.STATIC | GROUP.ROBOT | GROUP.INTAKE);
    this.loadBalls = [];
    // the FUEL under a net meets robots here; a TRENCH arm it meets in the hopper, where the load
    // gives (FUEL is soft): Hopper.step pushes it down out of the arm and the robot feels that
    this.loadBallGroups = groups(GROUP.ROBOT, GROUP.ROBOT | GROUP.INTAKE);
    this.lidCollider = null;
    if (bay.lift) {
      const x1 = bay.slope ? bay.slope.x : bay.x1;
      this.lid = { x: (bay.x0 + x1) / 2 };
      this.lidCollider = world.createCollider(
        RAPIER.ColliderDesc.cuboid((x1 - bay.x0) / 2, 0.006, bay.hw).setTranslation(this.lid.x, bay.top, 0)
          .setDensity(0).setFriction(0.05).setRestitution(0.1).setCollisionGroups(solid),
        this.body,
      );
      // as the frame: a TRENCH arm stops the lid only if it reaches the arm (its top, tipped with
      // the robot, where it is now or rising to by the end of the step). Down, 1678's lid is 1.6 cm
      // under the arm, and its edge was caught on the arm's edge from 3 m/s.
      const lid = this.lidCollider, body = this.body, dt = world.timestep, hl = (x1 - bay.x0) / 2, hw = bay.hw;
      this.physics.passesUnder(lid, () => {
        const t = lid.translation(), q = body.rotation(), v = body.linvel(), w = body.angvel();
        // (the plate's corners rise by its half sizes times the sines of the robot's pitch and roll)
        const tip = Math.abs(2 * (q.w * q.z + q.x * q.y)) * hl + Math.abs(2 * (q.w * q.x - q.y * q.z)) * hw;
        return t.y + 0.006 + tip + Math.max(0, v.y + Math.abs(w.z) * hl + Math.abs(w.x) * hw) * dt;
      });
    }
    const ic = this.cfg.intake;
    // Intakes are solid to the field and other robots as they come out, so one deployed against a
    // wall or a robot pushes this robot back rather than going through. 8793's arm is its own
    // shape (its side outline across its width), turning about its pivot; an intake on racks
    // whose shape its CAD gives (intake.slide, 581's) is that shape, sliding along them; the
    // others are a block from the bumper out to the roller that slides out as they deploy.
    const intakeGroups = groups(GROUP.INTAKE, GROUP.STATIC | GROUP.ROBOT | GROUP.INTAKE | GROUP.ROBOT_BARRIER);
    if (ic.fold) {
      const pts = [];
      // (fold.hw: the arm's half width where its CAD gives it, 604's side plates; else the rollers')
      const hw = ic.fold.hw ?? ic.width / 2 + 0.01;
      for (const [x, y] of ic.fold.hull) for (const z of [-hw, hw]) pts.push(x, y, z);
      // (an arm on a pivot the TRENCH arm can push it down on, 8793's: fold.yields, it passes
      // through the TRENCH arm here, and its mechanisms work out what the TRENCH arm does to it,
      // putting it back in the TRENCH arm's way only where it can't give: js/mech/phys8793.js)
      this.armGroupsRigid = intakeGroups;
      this.armGroups = ic.fold.yields ? intakeGroups & ~GROUP.TRENCH_ARM : intakeGroups;
      this.armCollider = world.createCollider(
        RAPIER.ColliderDesc.convexHull(new Float32Array(pts)).setTranslation(ic.fold.pivot[0], ic.fold.pivot[1], 0)
          // (slick against walls and robots, the Min rule: an arm deployed against a wall slides
          // along it; 0.1, not the bumpers' 0.05: an arm reaching the wall higher up than a bumper
          // does, 8793's, slid up it as the drive shoved it in, and the robot stood up on its tail
          // against the wall, 22 cm up; tools/depot-test.mjs 2.5. It meets no FUEL, those meet its
          // mechanism's own surfaces)
          .setDensity(0).setFriction(0.1).setFrictionCombineRule(RAPIER.CoefficientCombineRule.Min)
          .setRestitution(0.05).setCollisionGroups(this.armGroups),
        this.body,
      );
    } else if (ic.slide) {
      // its side outline all the way out (robot frame) across its width (slide.hw, or a point's
      // own [x, y, hw]), moved back along its racks by (1 - deploy) x slide.back (all the way in),
      // as the intake is (js/mech/r581.js slideOffset). FUEL meet its outside, as they met the
      // sliding hopper section's collider it stands in for (its side panels and front plate are
      // the hopper's front; without that 581 took 10% less down the NEUTRAL ZONE's FUEL line,
      // tools/intake-test.mjs 1.5 --along, over 16 runs)
      // (the field's walls it meets through its twin, slick against them, the Min rule, 0.1 as an
      // intake arm's, so that FUEL still meet it at its own friction: FUEL take the Average rule)
      this.slideGroups = groups(GROUP.INTAKE, GROUP.ROBOT | GROUP.INTAKE | GROUP.BALL);
      this.slideWallGroups = groups(GROUP.INTAKE, GROUP.STATIC | GROUP.ROBOT_BARRIER);
      const pts = [];
      for (const [x, y, hw = ic.slide.hw] of ic.slide.hull) for (const z of [-hw, hw]) pts.push(x, y, z);
      this.armCollider = world.createCollider(
        // (the 0.5 kg the generic sliding hopper section carries, as it's that too)
        RAPIER.ColliderDesc.convexHull(new Float32Array(pts)).setTranslation(ic.slide.back[0], ic.slide.back[1], 0)
          .setMass(0.5).setFriction(0.1).setRestitution(0.05).setCollisionGroups(0),
        this.body,
      );
      this.armWall = world.createCollider(
        RAPIER.ColliderDesc.convexHull(new Float32Array(pts)).setTranslation(ic.slide.back[0], ic.slide.back[1], 0)
          .setDensity(0).setFriction(0.1).setFrictionCombineRule(RAPIER.CoefficientCombineRule.Min)
          .setRestitution(0.05).setCollisionGroups(0),
        this.body,
      );
    } else {
      this.intakeBlock = { hx: ic.reach / 2 + 0.02, y0: 0.03, y1: 0.19 };
      this.armCollider = world.createCollider(
        RAPIER.ColliderDesc.cuboid(this.intakeBlock.hx, (this.intakeBlock.y1 - this.intakeBlock.y0) / 2, ic.width / 2)
          .setTranslation(this.halfL - this.intakeBlock.hx, (this.intakeBlock.y0 + this.intakeBlock.y1) / 2, 0)
          // (slick against walls and robots as the bumpers are, the Min rule; it meets no FUEL)
          .setDensity(0).setFriction(0.05).setFrictionCombineRule(RAPIER.CoefficientCombineRule.Min)
          .setRestitution(0.05).setCollisionGroups(0),
        this.body,
      );
    }
    // deployed intake roller (pushes FUEL it cannot swallow)
    this.intakeCollider = world.createCollider(
      RAPIER.ColliderDesc.cuboid(0.03, 0.05, ic.width / 2)
        .setTranslation(this.halfL + ic.reach - 0.05, 0.1, 0)
        .setMass(0.1)
        .setFriction(0.1).setRestitution(0.05)
        .setCollisionGroups(0),
      this.body,
    );
    // and its side plates, from the bumper out to the roller: FUEL gets in over the roller at the
    // front, not in from the sides under the intake (where no roller would touch it)
    this.sidePlates = [-1, 1].map((sz) => world.createCollider(
      RAPIER.ColliderDesc.cuboid(ic.reach / 2, 0.08, 0.006)
        .setTranslation(this.halfL + ic.reach / 2, 0.11, sz * (ic.width / 2 + 0.006))
        .setDensity(0).setFriction(0.1).setRestitution(0.05)
        .setCollisionGroups(0),
      this.body,
    ));
  }

  reset() {
    this.stored = [];
    if (this.phys) this.phys.reset();
    this.hopper.clear();
    this.captured = [];
    this.lastT = 0;
    this.prevVel = null;
    this.prevOmega = 0;
    this.intakeDeploy = 0;
    this.pivotLoad = 0;
    this.pivotMoving = false;
    this.hopperDeploy = 0;
    this.intakeSpeed = 0;
    this.flywheel = 0;
    this.hoodDeg = this.cfg.shooter.hood ? this.cfg.shooter.hood.stowDeg : this.cfg.shooter.hoodMin;
    this.turretYaw = 0;
    // each turret starts at the middle of its travel (971's point back and out to their sides)
    this.turretYaws = this.turrets.map((t) => (t.start ?? t.center ?? 0) * DEG);
    this.turretYaw = this.turretYaws[0] ?? 0;
    // more than one turret: each has its own flywheel and hood (and knows whether it's on target)
    this.tws = this.turrets.length > 1 ? this.turrets.map(() => ({ fly: 0, hood: this.cfg.shooter.hoodMin, holdV: 0, holdT: 0, ok: false, sol: null })) : [];
    this.feedTimer = 0;
    this.lane = 0;
    this.intakeTokens = 0;
    this.full = false; // the intake has stalled against the load
    this.stalled = false;
    this.rollerSpeed = 1;
    this.wallPush = 0; // N: something outside pushing FUEL in the mouth on in (a wall)
    this.outtakeTimer = 0;
    this.enabled = false;
    this.cmd = { vx: 0, vz: 0, omega: 0, intake: false, outtake: false, shoot: false, pass: false };
    this.aimOverride = null;
    this.aimVel = { x: 0, z: 0 };
    this.passTarget = null;
    this.shot = null;
    this.status = 'Idle';
    this.feeding = 0;
    this.climbState = 'none'; // none | aligning | climbing | hanging | descending
    this.climbLift = 0;
    this.climbTarget = this.climberCfg ? this.climberCfg.maxLevel : 0;
    this.climbLevel = 0;
    this.climbTime = 0;
    this.climbClaim = false; // an AI has picked this robot to climb for its alliance
    // (a climber a person works by hand: up or down as they last asked, how far out it is (0-1),
    // its hooks over the RUNG: _manualClimb)
    this.climberUp = false; this.climberExt = 0; this.hooked = false; this._manual = false;
    this.stats = { shots: 0, intaked: 0, passes: 0, dropped: 0, receivedPasses: 0, assistedFuel: 0 };
    this.lastInZone = false;
    this.preview = null;
  }

  spawn(x, z, yaw) {
    this.body.setBodyType(RAPIER.RigidBodyType.Dynamic, true);
    this.body.setTranslation({ x, y: 0.003, z }, true);
    this.body.setRotation(yawQuat(yaw), true);
    this.body.setLinvel({ x: 0, y: 0, z: 0 }, true);
    this.body.setAngvel({ x: 0, y: 0, z: 0 }, true);
    this.yaw = yaw;
    this.quat = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), yaw);
    this.pos = new THREE.Vector3(x, 0, z);
    this.vel = new THREE.Vector3();
    this.omega = 0;
    this.aimVel = { x: 0, z: 0 };
    this.swerve.reset();
    this.loc.reset();
    this.update(0);
  }

  destroy() {
    this.hopper.clear();
    this.physics.forget(this.frameCollider);
    if (this.lidCollider) this.physics.forget(this.lidCollider);
    this.physics.world.removeRigidBody(this.body);
    this.scene.remove(this.visual);
  }

  // ------------------------------------------------------------------ geometry helpers
  forward() { return new THREE.Vector3(Math.cos(this.yaw), 0, -Math.sin(this.yaw)); }
  right() { return new THREE.Vector3(Math.sin(this.yaw), 0, Math.cos(this.yaw)); }

  localToWorld(lx, ly, lz) {
    const c = Math.cos(this.yaw), s = Math.sin(this.yaw);
    return new THREE.Vector3(this.pos.x + lx * c + lz * s, this.pos.y + ly, this.pos.z - lx * s + lz * c);
  }

  worldToLocal(x, z) {
    const dx = x - this.pos.x, dz = z - this.pos.z;
    const c = Math.cos(this.yaw), s = Math.sin(this.yaw);
    return { x: dx * c - dz * s, z: dx * s + dz * c };
  }

  corners() {
    return [[1, 1], [1, -1], [-1, 1], [-1, -1]].map(([a, b]) => this.localToWorld(a * this.halfL, 0, b * this.halfW));
  }

  // G407: BUMPERS partially or fully within the ALLIANCE ZONE
  inAllianceZone(alliance = this.alliance) {
    return this.corners().some((c) => Field.inAllianceZone(alliance, c.x));
  }

  velocityAt(p) {
    return { x: this.vel.x + this.omega * (p.z - this.pos.z), z: this.vel.z - this.omega * (p.x - this.pos.x) };
  }

  // What the aims work from (js/localize.js): a world point where the robot's pose estimate puts it
  // (as seen from its true pose), and the chassis velocity and yaw rate as its wheels and gyro
  // measure them. With AIMTRUTH=1, the truth.
  aimPt(p) { return this.loc.aimPt(p); }
  aimHub() { return this.loc.aimPt(Field.hubCenter(this.alliance)); }
  estVel() { return this.loc.vel() ?? this.body.linvel(); }
  estOmega() { return this.loc.omega() ?? this.body.angvel().y; }
  estVelAt(p) {
    const v = this.loc.vel();
    if (!v) return this.velocityAt(p);
    const w = this.loc.omega();
    return { x: v.x + w * (p.z - this.pos.z), z: v.z - w * (p.x - this.pos.x) };
  }

  // how much FUEL fits right now: what the modeled hopper holds (measured from its geometry),
  // up to the team's own number where it's known, more once an extending hopper is out
  capacity() {
    if (this.phys) return this.phys.capacity();
    const g = this.geoCap;
    return Math.floor(g.retracted + (g.extended - g.retracted) * this.hopperDeploy + 1e-6);
  }

  maxCapacity() { return this.phys ? this.phys.capacity() : this.geoCap.extended; }

  // how far forward the retracting intake arm reaches into the hopper (its roller), at a deploy
  // fraction; a compacting intake only sweeps FUEL back as far as intake.compactMin. While the
  // roller is still down below the hopper floor (out on the carpet, under a box pushed out over
  // it) it isn't in the FUEL's way at all
  _compactorX(dep = this.intakeDeploy) {
    const a = this.cfg.intake.arm;
    const deg = a.stowDeg + (a.deployDeg - a.stowDeg) * dep;
    const x = a.x + a.len * Math.cos(deg * DEG), y = a.y + a.len * Math.sin(deg * DEG);
    if (y < this.hopper.floorAt(Math.min(x, this.hopper.front - 0.01), 0)) return Infinity;
    return Math.max(x, this.cfg.intake.compactMin ?? -Infinity);
  }

  // How much FUEL fits behind a compacting intake whose roller is at x: all of it up to the
  // hopper's front; between the fixed front (x1) and there, from the compacted capacity up; past
  // x1 (2910's arm stows inside the hopper), in proportion to the room left
  _capBehind(x) {
    const b = this.cfg.bay, g = this.geoCap, front = this.bayFront(), full = this.capacity();
    const c = Math.min(full, g.compacted ?? g.retracted);
    if (x >= front) return full;
    if (x >= b.x1) return c + ((full - c) * (x - b.x1)) / Math.max(0.01, front - b.x1);
    return (c * Math.max(0, x - b.x0)) / Math.max(0.01, b.x1 - b.x0);
  }

  // front of the hopper right now (an extending hopper moves it forward)
  bayFront() { return this.cfg.bay.x1 + (this.cfg.storage.extLen || 0) * this.hopperDeploy; }

  // preloaded FUEL, dropped loosely into the hopper
  loadFuel(balls) {
    if (this.phys) { this.phys.load(balls); return; }
    this.hopper.front = this.bayFront();
    for (const b of balls) { this.fuel.toRobot(b); this.stored.push(b); }
    this.hopper.fill(balls);
  }

  worldToLocal3(p) {
    const l = this.worldToLocal(p.x, p.z);
    return new THREE.Vector3(l.x, p.y - this.pos.y, l.z);
  }

  localToWorldVec(x, z) {
    const c = Math.cos(this.yaw), s = Math.sin(this.yaw);
    return { x: x * c + z * s, z: -x * s + z * c };
  }

  _hopper(dt, on) {
    const st = this.cfg.storage;
    if (!st.extLen) return;
    // (a physical robot's extension goes where its mechanism puts it: 1678's rides on its intake arm)
    if (this.phys?.extNow) this.hopperDeploy = clamp(this.phys.extNow() / st.extLen, 0, 1);
    else {
      // 'latched' hoppers come out with the intake at the start and stay out; 'intake' hoppers
      // follow the intake. Either way the hopper can't close on FUEL that needs the room.
      let want = st.extend === 'latched' ? (this.hopperDeploy > 0.02 || this.intakeDeploy > 0.3 ? 1 : 0) : this.intakeDeploy;
      const gc = this.geoCap;
      // (a compacting intake crams the load into the fixed part harder: gc.compacted)
      const inFixed = gc.compacted ?? gc.retracted;
      const need = Math.min(1, Math.max(0, (this.stored.length - inFixed) / Math.max(1, gc.extended - inFixed)));
      want = Math.max(want, need);
      if (on || want < this.hopperDeploy) this.hopperDeploy = approach(this.hopperDeploy, want, dt / 0.45);
    }
    if (!this.hopperCollider) return;
    // collider follows the sliding section
    const out = this.hopperDeploy * st.extLen;
    const fx = this.cfg.frame.length / 2 - st.extLen / 2 + out;
    this.hopperCollider.setTranslationWrtParent({ x: fx, y: this.hopperY, z: 0 });
    this.hopperWall.setTranslationWrtParent({ x: fx, y: this.hopperY, z: 0 });
    // solid to the field and to robots once it's out (out against a wall, it pushes the robot back)
    // (a box from its CAD, storage.box, is a physical robot's: what FUEL meet of it is its ball
    // path's surfaces, js/mech/physical.js, as for its arm's collider; 604 takes as many either
    // way, tools/intake-test.mjs 1.5 --along --settle 1)
    const ball = st.box ? 0 : GROUP.BALL;
    const isOut = this.hopperDeploy > 0.05;
    this.hopperCollider.setCollisionGroups(isOut ? groups(GROUP.ROBOT, ball | GROUP.ROBOT | GROUP.INTAKE) : 0);
    this.hopperWall.setCollisionGroups(isOut ? groups(GROUP.ROBOT, GROUP.ROBOT_BARRIER | GROUP.STATIC) : 0);
  }

  // ------------------------------------------------------------------ fixed-step control (before world.step)
  preStep(dt) {
    const guide = this._preStepDrive(dt);
    if (this.phys) this.phys.preStep(dt, this.lastT);
    if (guide) this._guideCaptured(dt);
  }
  // (preStep in two, its mechanisms between: game.js steps those of robots no other is near together)
  preStepBegin(dt) {
    this._guide = this._preStepDrive(dt);
    if (this.phys) this.phys.preStepBegin(dt, this.lastT);
  }
  preStepEnd(dt) {
    if (this.phys) this.phys.preStepEnd();
    if (this._guide) this._guideCaptured(dt);
  }
  // the drive (or the climb): true unless climbing (then nothing guides its captured FUEL)
  _preStepDrive(dt) {
    // (the drive's push is a force on the body until this step's replaces it)
    this.body.resetForces(true);
    this.body.resetTorques(true);
    // (a climber a person works: their button raises it and lowers it, and its hooks do the climb)
    if (this.driverClimb) this._manualClimb(dt); else this._manual = false;
    if (this.climbState === 'climbing' || this.climbState === 'hanging' || this.climbState === 'descending') {
      if (!this.driverClimb) this._climbStep(dt);
      // (a physical robot's mechanisms go on holding what's in it as it climbs: its FUEL pass through
      // its own colliders, and without its floors under them 1678's whole load fell out through the
      // bottom onto the carpet under it as it climbed, tools/under-frame.mjs: preStep)
      return false;
    }
    const d = this.cfg.drive;
    let tvx = 0, tvz = 0, tw = 0;
    if (this.enabled) {
      tvx = this.cmd.vx;
      tvz = this.cmd.vz;
      tw = this.cmd.omega;
      [tvx, tvz] = this._alongWalls(tvx, tvz);
      if (this.climbState === 'aligning') {
        const a = this._alignCommand();
        tvx = a.vx; tvz = a.vz; tw = a.omega;
      } else if (this.aimOverride !== null) {
        tw = this.aimOverride;
      }
    }
    const sp = Math.hypot(tvx, tvz);
    if (sp > d.maxSpeed) { tvx *= d.maxSpeed / sp; tvz *= d.maxSpeed / sp; }
    tw = clamp(tw, -d.maxOmega, d.maxOmega);
    // driving and turning share the wheels (swerve desaturation): a wheel can't go faster than
    // the top speed, so turning hard at full speed takes some of the speed
    const wheel = Math.hypot(tvx, tvz) + Math.abs(tw) * this.drivetrain.r;
    if (wheel > d.maxSpeed) { const k = d.maxSpeed / wheel; tvx *= k; tvz *= k; tw *= k; }
    // the wheels only push on what they're touching: the drive has as much grip as the share of
    // wheels on the floor (carpet, BUMPS, DEPOT barriers) or standing on a FUEL. Up on another
    // robot, it coasts instead of climbing further.
    const down = this._wheelsDown();
    const grip = this.traction = down.filter(Boolean).length / this.wheelPts.length;
    // Tires and frame flex soak up the kick from a sharp edge (a DEPOT barrier at full speed, a
    // bumper hit), which rigid wheels in the physics don't: pitching and rolling are capped at
    // TIP_RATE, and the angular damping bleeds them off, so a hit rocks a robot but doesn't flip it.
    {
      const av = this.body.angvel();
      const k = 1 / (1 + TIP_DAMP * dt);
      let ax = av.x * k, az = av.z * k;
      const h = Math.hypot(ax, az);
      if (h > TIP_RATE) { ax *= TIP_RATE / h; az *= TIP_RATE / h; }
      this.body.setAngvel({ x: ax, y: av.y, z: az }, true);
    }
    // the swerve modules steer, drive and push on the carpet through their tires (drivetrain.js):
    // speeding up, the motors' torque falls off with speed (back-EMF, battery sag, current
    // limits); slowing down, they brake; changing direction, the modules turn first; pushing a
    // robot, the motors and the tires' grip hold or give
    const q = this.body.rotation();
    const yaw = Math.atan2(2 * (q.w * q.y + q.x * q.z), 1 - 2 * (q.y * q.y + q.z * q.z));
    this.drivetrain.limitsFor(!!this.match?.isTeleop);
    this.swerve.step(this.body, yaw, tvx, tvz, tw, down, dt);
    return true;
  }

  // Driver assist (playability; many real swerve teams' drive code does the same): a command
  // pushing into a wall the robot is touching (its bumpers, frame, intake or hopper against the
  // field's walls, the HUB, a TOWER upright...) has the part of it that goes into the wall taken
  // out (all but a gentle 0.05 m/s that keeps it against the wall), so that its wheels point along
  // the wall instead of into it. Pointed into a wall and sliding along it, a wheel's tire scrubs
  // sideways: the sim's tires hold sideways as a friction circle (drivetrain.js), and that took
  // nearly all the grip the motors didn't, so a robot shoved diagonally into the guardrail at full
  // stick crept along it at 4-6% of the command's part along it (tools/walldrive.mjs). A command
  // mostly into the wall (within 15 degrees of square to it) is left alone, to push on it. Only the
  // driver's and the AI's drive commands (this.cmd), not the climb's alignment.
  _alongWalls(vx, vz) {
    const sp = Math.hypot(vx, vz);
    if (sp < 0.05) return [vx, vz];
    const w = this.physics.world, fixed = this.physics.fixedBody, walls = [];
    const WALL = GROUP.STATIC | GROUP.ROBOT_BARRIER;
    for (const c of [this.bumperCollider, this.frameCollider, this.armWall ?? this.armCollider, this.hopperWall]) {
      if (!c || !c.collisionGroups()) continue;
      w.contactPairsWith(c, (o) => {
        if (o.parent() !== fixed || !((o.collisionGroups() >>> 16) & WALL)) return;
        w.contactPair(c, o, (m, flipped) => {
          if (!m.numContacts() || m.contactDist(0) > 0.02) return;
          const n = m.normal(), k = flipped ? -1 : 1, h = Math.hypot(n.x, n.z);
          if (h < 0.7) return; // (a floor, a ledge it's on: not a wall)
          walls.push([(k * n.x) / h, (k * n.z) / h]);
        });
      });
    }
    for (const [nx, nz] of walls) {
      const into = vx * nx + vz * nz;
      // (into it, and not mostly square to it: cos 15deg)
      if (into <= 0.05 || into > 0.966 * Math.hypot(vx, vz)) continue;
      vx -= (into - 0.05) * nx; vz -= (into - 0.05) * nz;
    }
    return [vx, vz];
  }

  // Which wheels touch the floor: a short ray down from each wheel's center finds the carpet,
  // a BUMP, a DEPOT barrier or a FUEL it stands on (not robots) within its radius (plus a little give)
  _wheelsDown() {
    const world = this.physics.world;
    const q = this.body.rotation(), p = this.body.translation();
    const qv = new THREE.Quaternion(q.x, q.y, q.z, q.w);
    const v = new THREE.Vector3();
    return this.wheelPts.map((w) => {
      v.set(w.x, WHEEL_R, w.z).applyQuaternion(qv);
      const ray = new RAPIER.Ray({ x: p.x + v.x, y: p.y + v.y, z: p.z + v.z }, { x: 0, y: -1, z: 0 });
      return !!world.castRay(ray, WHEEL_R + 0.02, true, undefined, FLOOR_QUERY, undefined, this.body);
    });
  }

  // Where FUEL crosses into the hopper: over the bumper, then in at the front of the hopper
  _intakePath(z) {
    const front = this.bayFront();
    // in at the front of the hopper (a hopper pushed out over the intake takes it in at its front)
    const lip = this.cfg.intake.lip;
    const entryX = front - R - 0.02;
    // it goes in at the bottom, on the hopper floor at the front: under whatever FUEL is already
    // there, which it has to push back and lift (the rollers push it in under the pile)
    const entryY = this.hopper.floorAt(entryX, z) + R + 0.005;
    const lipX = lip ? lip.x : this.halfL + 0.04, lipY = lip ? lip.y : BUMP_Y1 + R + 0.025;
    return { lipX, lipY, entryX, entryY, liftY: Math.max(entryY, lipY) };
  }

  // The front roller's axis (robot frame, deployed) and radius
  _frontRoller() {
    const ic = this.cfg.intake, r = ic.rollerR ?? ROLLER_R;
    return { x: this.halfL + ic.reach - r, y: ic.rollerY ?? ROLLER_Y, r, grip: (ic.squeeze ?? 0.75) * 0.0254 };
  }

  // whether a grabbed FUEL (robot frame) has come away from the rollers lifting it: off the front
  // roller and off the way they drive it up over the bumper, by more than the foam's squeeze
  _offRollers(l, path) {
    const rol = this._frontRoller();
    const ax = rol.x, ay = rol.y, bx = path.lipX, by = path.liftY;
    const ex = bx - ax, ey = by - ay, len2 = ex * ex + ey * ey || 1;
    const u = clamp(((l.x - ax) * ex + (l.y - ay) * ey) / len2, 0, 1);
    const d = Math.hypot(l.x - ax - u * ex, l.y - ay - u * ey);
    return d > R + rol.r + rol.grip + 0.04;
  }

  // Where a FUEL that can't get in yet waits, and the way it goes in from there: in the mouth, a
  // ball's width out from the entry toward the lip (or at the lip, if that's farther), behind the
  // rollers, pushing on what's in the way. (It stays there when the rollers stall: jammed in the
  // intake, not held out in front of it.)
  _holdPoint(path) {
    let dx = path.lipX - path.entryX, dy = path.liftY - path.entryY;
    const len = Math.hypot(dx, dy);
    if (len > 0.01) { dx /= len; dy /= len; } else { dx = 1; dy = 0; }
    const k = Math.max(len, HOLD_GAP);
    const x = path.entryX + dx * k, y = path.entryY + dy * k;
    return { x, y, ix: -dx, iy: -dy };
  }

  // The intake rollers drag grabbed FUEL up over the bumper and into the hopper
  _guideCaptured(dt) {
    if (!this.captured.length) return;
    const tr = this.body.translation(), lv = this.body.linvel(), w = this.body.angvel().y;
    const c = Math.cos(this.yaw), sn = Math.sin(this.yaw);
    for (const cap of this.captured) {
      const b = cap.b;
      const p = b.body.translation();
      const dx = p.x - tr.x, dz = p.z - tr.z;
      const lx = dx * c - dz * sn, lz = dx * sn + dz * c, ly = p.y - tr.y;
      const path = this._intakePath(cap.z);
      // up the intake arm to just over the bumper, then into the hopper; while the way in is
      // blocked, the rollers hold it in the mouth (cap.wait, the hold point)
      const pull = this.cfg.intake.pull ?? INTAKE_SPEED;
      if (!cap.over && ly >= path.liftY - 0.03) { cap.over = true; cap.coast = pull; cap.yPrev = ly; }
      const up = !cap.over;
      let tx = up ? path.lipX : path.entryX, ty = up ? path.liftY : path.entryY;
      // the rollers drive it up over the bumper; past the lip nothing does: it carries on into the
      // hopper on the speed they gave it, gaining speed as it drops (a little lost rubbing the sides)
      let speed = pull;
      if (cap.over && !cap.wait) {
        cap.coast = Math.sqrt(Math.max(0.25, cap.coast * cap.coast + 2 * 9.81 * (cap.yPrev - ly))) * (1 - 1.5 * dt);
        cap.yPrev = ly;
        speed = cap.coast;
      }
      if (cap.wait) {
        const h = this._holdPoint(path);
        tx = h.x; ty = h.y;
      }
      let vx = tx - lx, vy = ty - ly, vz = cap.z - lz;
      const dist = Math.hypot(vx, vy, vz) || 1;
      const sp = Math.min(speed, dist / (2 * dt));
      vx *= sp / dist; vy *= sp / dist; vz *= sp / dist;
      // robot point velocity + the pull, in world axes
      cap.vs = {
        x: lv.x + w * dz + vx * c + vz * sn,
        y: vy + 9.81 * dt,
        z: lv.z - w * dx - vx * sn + vz * c,
      };
      b.body.setLinvel(cap.vs, true);
    }
  }

  // ------------------------------------------------------------------ after world.step
  postStep(dt, t) {
    const tr = this.body.translation();
    const q = this.body.rotation();
    this.pos.set(tr.x, tr.y, tr.z);
    this.quat.set(q.x, q.y, q.z, q.w);
    // heading of the (possibly tilted) body's forward axis
    const fx = 1 - 2 * (q.y * q.y + q.z * q.z), fz = 2 * (q.x * q.z - q.w * q.y);
    this.yaw = Math.atan2(-fz, fx);
    const lv = this.body.linvel();
    this.vel.set(lv.x, 0, lv.z);
    this.omega = this.body.angvel().y;
    // (its pose estimate: odometry, gyro, vision)
    this.loc.step(dt, t);
    // (what a moving shot is aimed with: AIM_VEL_TAU; the velocity its wheels measure)
    const ka = 1 - Math.exp(-dt / AIM_VEL_TAU), mv = this.loc.vel() ?? lv;
    this.aimVel.x += ka * (mv.x - this.aimVel.x);
    this.aimVel.z += ka * (mv.z - this.aimVel.z);

    const on = this.enabled && this.climbState === 'none';
    this.lastT = t;
    if (this.phys) this._intakePhys(dt, on); else this._intake(dt, t, on);
    this._shooter(dt, t, on);
    this._stepHopper(dt);
    if (this.phys) {
      this.phys.postStep(dt, t, {
        on, feeding: this.wantShoot,
        outtake: on && this.cmd.outtake, setpoint: this.shotSetpoint, mode: this.shot ? this.shot.mode : this.lastMode,
      });
      // full: at its rated count; or (naturalFull: 2910, 1678) once its intake can't put more in,
      // its rollers running on as its code runs them (js/mech/physical.js watchFull)
      this.full = this.phys.naturalFull ? this.phys.watchFull(dt, on && !!this.cmd.intake) : this.stored.length >= this.capacity();
    }
  }

  // A physical robot's intake (8793's): only the arm going down and up. What it takes in, its
  // rollers do (js/mech/phys8793.js). It stays down while FUEL is up on it.
  _intakePhys(dt, on) {
    const ic = this.cfg.intake;
    // (2910's: its pivot is a motor in its mechanisms, js/mech/phys2910.js; its hopper still
    // slides out with the first deploy)
    if (this.phys.ownsIntake) { this._hopper(dt, on); return; }
    let want = on && (this.cmd.intake || this.cmd.lower || this.cmd.outtake);
    if (ic.latched && this.intakeDeploy >= 1) want = true;
    if (this.forceDeploy) want = true;
    if (this.stored.some((b) => this.worldToLocal(b.pos.x, b.pos.z).x > this.cfg.frame.length / 2)) want = true;
    // (8793's: its arm's pivot is a motor in its mechanisms, js/mech/phys8793.js, that swings it
    // toward what's wanted and sets intakeDeploy from where it is)
    this.intakeWant = want;
    if (!this.phys.ownsArm) this.intakeDeploy = approach(this.intakeDeploy, want ? 1 : 0, dt / (want ? ic.deployTime : ic.retractTime ?? ic.deployTime));
    this.pivotLoad = 0;
    this.pivotMoving = false;
  }

  // TRENCH arms near the robot, as oriented boxes in its frame, for the FUEL it holds
  _armsNear() {
    const out = [];
    const inv = _q.set(-this.quat.x, -this.quat.y, -this.quat.z, this.quat.w);
    for (const a of TRENCH_ARMS) {
      if (Math.abs(a.x - this.pos.x) > a.hx + 1 || Math.abs(a.z - this.pos.z) > a.hz + 1) continue;
      out.push({
        c: new THREE.Vector3(a.x - this.pos.x, a.y - this.pos.y, a.z - this.pos.z).applyQuaternion(inv),
        ax: [new THREE.Vector3(1, 0, 0).applyQuaternion(inv), new THREE.Vector3(0, 1, 0).applyQuaternion(inv), new THREE.Vector3(0, 0, 1).applyQuaternion(inv)],
        h: [a.hx, a.hy, a.hz],
        // the arm's velocity seen from the robot (it's the robot that moves)
        v: new THREE.Vector3(-this.vel.x, 0, -this.vel.z).applyQuaternion(inv),
      });
    }
    return out;
  }

  // the push a TRENCH arm gave the FUEL (squashing it down into the load) comes back on the robot
  _applyBoxForce(dt) {
    const f = this.hopper.boxForce;
    if (!f.lengthSq()) return;
    const w = _v.copy(f).applyQuaternion(this.quat).multiplyScalar(dt);
    const at = _v2.copy(this.hopper.boxAt).applyQuaternion(this.quat).add(this.pos);
    this.body.applyImpulseAtPoint({ x: w.x, y: w.y, z: w.z }, { x: at.x, y: at.y, z: at.z }, true);
  }

  // Move the colliders for what sticks up out of the top to where it is now (see _createBody)
  _stepTopColliders() {
    const bay = this.cfg.bay, ic = this.cfg.intake;
    // a sphere (FUEL plus the net over it) for each held FUEL above the frame's top
    let n = 0;
    for (const e of this.hopper.list) {
      if (e.tr || e.p.y + R < this.height - 0.01) continue;
      let c = this.loadBalls[n];
      if (!c) {
        c = this.physics.world.createCollider(RAPIER.ColliderDesc.ball(R + 0.004).setDensity(0).setFriction(0.05).setRestitution(0.1).setCollisionGroups(0), this.body);
        this.loadBalls.push(c);
      }
      c.setTranslationWrtParent({ x: e.p.x, y: e.p.y, z: e.p.z });
      c.setCollisionGroups(this.loadBallGroups);
      n++;
    }
    for (let k = n; k < this.loadBalls.length; k++) this.loadBalls[k].setCollisionGroups(0);
    if (this.lidCollider) this.lidCollider.setTranslationWrtParent({ x: this.lid.x, y: bay.top + bay.lift.h * this.hopper.liftScale + 0.006, z: 0 });
    if (ic.fold) {
      const a = (1 - this.intakeDeploy) * ic.fold.stowDeg * DEG;
      this.armCollider.setRotationWrtParent({ x: 0, y: 0, z: Math.sin(a / 2), w: Math.cos(a / 2) });
    } else if (ic.slide) {
      const k = 1 - this.intakeDeploy, [bx, by] = ic.slide.back;
      this.armCollider.setTranslationWrtParent({ x: k * bx, y: k * by, z: 0 });
      this.armWall.setTranslationWrtParent({ x: k * bx, y: k * by, z: 0 });
      this.armCollider.setCollisionGroups(this.intakeDeploy > 0.05 ? this.slideGroups : 0);
      this.armWall.setCollisionGroups(this.intakeDeploy > 0.05 ? this.slideWallGroups : 0);
    } else {
      // the block slides out from inside the bumper to the roller as the intake deploys
      // (ic.front: where its front really is, down, from the CAD)
      const b = this.intakeBlock, out = this.intakeDeploy * (ic.reach + 0.04);
      const x = ic.front ? this.halfL + this.intakeDeploy * (ic.front - this.halfL) - b.hx : this.halfL - b.hx + out - 0.02;
      this.armCollider.setTranslationWrtParent({ x, y: (b.y0 + b.y1) / 2, z: 0 });
      this.armCollider.setCollisionGroups(this.intakeDeploy > 0.05 ? groups(GROUP.INTAKE, GROUP.STATIC | GROUP.ROBOT | GROUP.INTAKE | GROUP.ROBOT_BARRIER) : 0);
    }
  }

  _stepHopper(dt) {
    // A stretchy net over the top bulges as far as the load pushes it; nothing presses it back
    // down (a TRENCH arm stops the robot instead). A lid that rises with the hopper (1678's, on
    // the climber) comes down with it, but not onto FUEL that's piled up under it.
    const bay = this.cfg.bay, lift = bay.lift;
    let loadTop = 0;
    for (const e of this.hopper.list) if (!e.tr) loadTop = Math.max(loadTop, e.p.y + R);
    // (a physical robot's load is its FUEL bodies: js/mech/phys1678.js)
    if (this.phys?.loadTop) loadTop = Math.max(loadTop, this.phys.loadTop());
    // (the lid rides up with the intake, 1678's: its climber lifts it while the intake is down, at
    // the climber's pace)
    if (lift) this.hopper.liftScale = this.phys?.liftNow ? this.phys.liftNow() : Math.max(this.intakeDeploy, clamp((loadTop - 0.01 - bay.top) / lift.h, 0, 1));
    // topLoad: the top with the intake down; topY: the true top, with a folded intake as it is now
    // growTop: the part that grows with the load (a net it bulges up, a lid it holds up), 0 if none
    this.growTop = lift ? bay.top + lift.h * this.hopper.liftScale + 0.01 : bay.dome ? loadTop + 0.005 : 0;
    this.topLoad = Math.max(this.height, this.growTop);
    // loadTop: the top of the FUEL itself; topStowed: the top once the intake (and a hopper that
    // rides out with it) is back in, so a lid that lifts with the hopper (1678's) is down on
    // whatever FUEL holds it up: what has to fit under a TRENCH arm
    this.loadTop = loadTop;
    this.loadHighT = (bay.dome || lift) && loadTop > TRENCH.clearHeight - 0.035 ? (this.loadHighT || 0) + dt : 0;
    const held = lift ? bay.top + lift.h * clamp((loadTop - 0.01 - bay.top) / lift.h, 0, 1) + 0.01 : this.growTop;
    this.topStowed = Math.max(this.height, held);
    const fold = foldTop(this.cfg.intake, this.intakeDeploy);
    this.topY = Math.max(this.topLoad, fold);
    this._stepTopColliders();
    // the robot's acceleration and turn rate, felt by the FUEL inside
    let ax = 0, az = 0, alpha = 0;
    if (this.prevVel) {
      ax = clamp((this.vel.x - this.prevVel.x) / dt, -25, 25);
      az = clamp((this.vel.z - this.prevVel.z) / dt, -25, 25);
      alpha = clamp((this.omega - this.prevOmega) / dt, -60, 60);
    }
    this.prevVel = { x: this.vel.x, z: this.vel.z };
    this.prevOmega = this.omega;
    // the robot's acceleration and gravity, in the (tilted) robot frame
    const qi = this.quat.clone().invert();
    const acc = new THREE.Vector3(ax, 0, az).applyQuaternion(qi);
    const g = new THREE.Vector3(0, -9.81, 0).applyQuaternion(qi);
    const f = this.cfg.bay.feed;
    this.hopper.front = this.bayFront();
    this.hopper.step(dt, {
      acc, g, w: this.omega, alpha,
      feeding: this.feeding > 0,
      intaking: this.intakeSpeed > 0,
      feedPoint: this._feedAt(f.x, 0, f.z ?? 0),
      feedConverge: this.cfg.shooter.type !== 'fixed', // (a dumper's indexer spans the hopper)
      boxes: this._armsNear(),
    });
    this._applyBoxForce(dt);
  }

  _intake(dt, t, on) {
    const ic = this.cfg.intake;
    let want = on && this.cmd.intake;
    if (ic.latched && this.intakeDeploy >= 1) want = true; // latched down for the whole match
    if (this.forceDeploy) want = true;
    if (on && this.cmd.lower) want = true; // down without running (to get under the TRENCH)
    // Re•Blitz retracts the intake while shooting to compact FUEL into the indexer
    if (ic.compacts && on && (this.cmd.shoot || this.cmd.pass) && !this.cmd.intake) want = false;
    if (on && this.cmd.outtake) want = true;
    // a folding intake whose rollers hold FUEL (8793's, 341's: the space over the deployed arm is
    // part of the ball path) stays down while that FUEL has nowhere else to go
    if (ic.fold && !ic.compacts && this.cfg.storage.extend === 'intake' && this.stored.length > this.geoCap.retracted) want = true;
    const next = approach(this.intakeDeploy, want ? 1 : 0, dt / (want ? ic.deployTime : ic.retractTime ?? ic.deployTime));
    // a compacting intake pushes on the load as it comes in, and stalls while it can't squeeze more
    // folding in, it pushes the FUEL in front of it back into the hopper; it stalls where the load
    // behind it is packed as hard as it can squeeze (compactPush)
    // and it can't push harder than its motor allows: once the packed load pushes back on it
    // that hard (Hopper.wallPressure), it stalls where it is instead of crushing the FUEL
    const squeezing = ic.compacts && next < this.intakeDeploy;
    const limit = ic.compactPush ?? this.intakePush;
    const full = squeezing && this.stored.length > this._capBehind(this._compactorX(next));
    const hard = squeezing && this.hopper.wallPressure > limit;
    // how hard the intake's pivot motor works (0 idle .. 1 stalled against the load), for its sound
    this.pivotLoad = squeezing ? (full || hard ? 1 : Math.min(1, this.hopper.wallPressure / limit)) : 0;
    this.pivotMoving = Math.abs(next - this.intakeDeploy) > 1e-6 && !(full || hard);
    if (!(full || hard)) this.intakeDeploy = next;
    this.hopper.wall = ic.compacts ? this._compactorX() : Infinity;
    this._hopper(dt, on);
    const deployed = this.intakeDeploy > 0.85;
    // the roller only pushes FUEL (the intake's own collider meets walls and robots)
    const groupsNow = deployed ? groups(GROUP.INTAKE, GROUP.BALL | GROUP.ROBOT_BARRIER) : 0;
    this.intakeCollider.setCollisionGroups(groupsNow);
    for (const c of this.sidePlates) c.setCollisionGroups(deployed ? groups(GROUP.INTAKE, GROUP.BALL) : 0);

    const running = on && this.cmd.intake && deployed;
    this.intakeSpeed = on && this.cmd.outtake ? -1 : running ? 1 : 0;
    // full: the rollers have stalled against the load (nothing more gets in until it gives way);
    // there's no count limit, so a load packed harder (a wall shoving FUEL in) holds more
    // (stalled for a while: a moment's stall while the load shifts isn't full)
    this.full = this.stallT > FULL_T;
    // the rollers hold about a row of FUEL across
    const row = Math.max(2, Math.floor(ic.width / (2 * R)));
    if (ic.zone) this._takeFromZone(ic.zone, running, dt);
    else if (running && !this.stalled && this.captured.length < row && this.stored.length < this.maxCapacity() * 2 + 10) {
      this.intakeTokens = Math.min(Math.max(4, 2 * ic.rate * dt), this.intakeTokens + ic.rate * dt);
      const rol = this._frontRoller();
      const touch = R + rol.r + rol.grip;
      const hw = ic.width / 2 + 0.3 * R; // (a FUEL a little past the end of the roller still bears on it)
      const balls = this.fuel.balls;
      for (let i = 0; i < balls.length && this.intakeTokens >= 1 && this.captured.length < row; i++) {
        const b = balls[i];
        if (b.state !== 'field' || b.captor) continue;
        const p = b.pos;
        if (Math.abs(p.x - this.pos.x) > 1.3 || Math.abs(p.z - this.pos.z) > 1.3) continue;
        if (p.y - this.pos.y > 0.33) continue;
        // only FUEL touching the spinning roller, on its front (the side that turns up and in),
        // across its width
        const l = this.worldToLocal3(p);
        const dx = l.x - rol.x, dy = l.y - rol.y;
        if (dx * dx + dy * dy > touch * touch || dx < -0.2 * R || Math.abs(l.z) > hw) continue;
        if (b.hubFresh) this.match.addFoul(this.alliance, 'minor', 'G408', 'Caught FUEL released by the HUB before it touched the carpet');
        // grabbed by the rollers: it stops colliding with this robot and gets pulled in
        b.captor = this;
        b.hubFresh = false;
        b.inFlight = false;
        b.launch = null;
        b.ignoring = false;
        b.col.setCollisionGroups(CAPTURED_GROUPS);
        b.body.wakeUp();
        const hz = this.cfg.bay.hw - R - 0.01;
        this.captured.push({ b, t0: t, z: clamp(l.z, -Math.min(hz, ic.width / 2 - R), Math.min(hz, ic.width / 2 - R)) });
        this.intakeTokens -= 1;
      }
    } else {
      this.intakeTokens = 0;
    }
    this._settleCaptured(t, dt, running);
    // outtake: FUEL goes back out over the intake
    if (on && this.cmd.outtake && this.stored.length) {
      this.outtakeTimer += dt;
      while (this.outtakeTimer >= 0.08) {
        this.outtakeTimer -= 0.08;
        if (!this._startOuttake()) break;
      }
    } else this.outtakeTimer = 0;
  }

  // An intake that takes whatever FUEL is inside a box in front of it, nearest first, straight into the hopper
  // (FRSim's rule: tools/nn/frsim-4414-model.mjs; no robot of this game has one). zone: how far ahead of the
  // robot's center and to either side a FUEL's center can be, how high, and how many it takes a second.
  _takeFromZone(zone, running, dt) {
    if (!running) { this.intakeTokens = 0; return; }
    this.intakeTokens = Math.min(Math.max(1, zone.rate * dt), (this.intakeTokens || 0) + zone.rate * dt);
    while (this.intakeTokens >= 1 && this.stored.length < this.cfg.storage.capacity) {
      let best = null, at = null, near = Infinity;
      for (const b of this.fuel.balls) {
        if (b.state !== 'field' || b.captor || b.inFlight && b.ignoring) continue;
        const dx = b.pos.x - this.pos.x, dz = b.pos.z - this.pos.z;
        if (Math.abs(dx) > 1 || Math.abs(dz) > 1 || b.pos.y - this.pos.y > zone.height) continue;
        const l = this.worldToLocal3(b.pos);
        if (l.x < 0 || l.x > zone.ahead || Math.abs(l.z) > zone.side || l.x >= near) continue;
        near = l.x; best = b; at = l;
      }
      if (!best) return;
      this.intakeTokens -= 1;
      const hz = this.cfg.bay.hw - R - 0.01, z = clamp(at.z, -hz, hz), path = this._intakePath(z);
      best.hubFresh = best.inFlight = best.ignoring = false;
      best.launch = null;
      this.fuel.toRobot(best, this);
      this.stored.push(best);
      this.stats.intaked++;
      const e = this.hopper.add(best, new THREE.Vector3(path.entryX, path.entryY, z), new THREE.Vector3(-1.5, 0, 0));
      e.push = this.intakePush;
      e.pushT = 0.4;
    }
  }

  // Grabbed FUEL that reached the hopper joins it; FUEL the intake lets go of is released.
  // A FUEL only goes in once the entry is clear. Until then the rollers hold it in the mouth and
  // push it into the FUEL in the way, as hard as they can grip (intakePush), and that one into the
  // load: it goes in if the load gives way, and the rollers stall if it doesn't. Something outside
  // pushing the held FUEL in (driving it into a wall) adds its push, as hard as the FUEL is squashed.
  _settleCaptured(t, dt, running) {
    const deployed = this.intakeDeploy > 0.85;
    let waited = 0, outside = 0;
    const pushed = new Set(); // a FUEL in the way takes one roller's push, however many FUEL wait behind it
    for (let i = this.captured.length - 1; i >= 0; i--) {
      const cap = this.captured[i];
      const b = cap.b;
      const l = this.worldToLocal3(b.pos);
      const path = this._intakePath(cap.z);
      // what's in the way at the entry
      const block = [];
      for (const e of this.hopper.list) {
        if (e.tr) continue;
        const dx = e.p.x - path.entryX, dy = e.p.y - path.entryY, dz = e.p.z - cap.z;
        if (dx * dx + dy * dy + dz * dz < BLOCK_D * BLOCK_D) block.push(e);
      }
      // (8793's single-file ball path isn't packed by pushing: it holds what its path fits)
      const shut = (this.cfg.bay.pack === false || this.capLimited) && this.stored.length >= this.capacity();
      // (it comes off the rollers before they've lifted it over: something held it back)
      const off = !cap.over && !cap.waitT && this._offRollers(l, path);
      const lost = b.state !== 'field' || (!cap.waitT && t - cap.t0 > 0.8) || (cap.waitT && !deployed) || off;
      if (!lost && !block.length && !shut && l.x <= path.entryX + 0.02 && l.y >= path.entryY - 0.04) {
        this.captured.splice(i, 1);
        const v = b.body.linvel();
        const pv = this.velocityAt(b.pos);
        const lv = this.worldToLocalVec(v.x - pv.x, v.z - pv.z);
        this.fuel.toRobot(b, this);
        b.captor = null;
        this.stored.push(b);
        this.stats.intaked++;
        const e = this.hopper.add(b, l, new THREE.Vector3(lv.x, v.y, lv.z));
        e.push = this.intakePush; // the roller shoves it on into the load
        e.pushT = 0.4;
      } else if (lost || (!running && !cap.over && !cap.waitT)) {
        // not over the bumper yet (or let go of): it drops back onto the carpet
        this.captured.splice(i, 1);
        b.captor = null;
        this.stats.dropped++;
        if (b.state === 'field') {
          b.ignoring = true; b.ignoreUntil = t + 0.25;
          // let go of inside the frame (waiting in the mouth when the intake folded up): it falls
          // back out over the bumper, not into the robot's body (where it would be stuck, dragging)
          if (l.x < this.halfL + R && Math.abs(l.z) < this.halfW + R) this._dropInFront(b, l.z);
        }
      } else if (block.length || shut) {
        // waiting, pushing on what's in the way
        cap.wait = true;
        cap.t0 = t;
        cap.waitT = (cap.waitT || 0) + dt;
        const h = this._holdPoint(path);
        const hx = l.x - h.x, hy = l.y - h.y;
        if (Math.hypot(hx, hy, l.z - cap.z) < 0.02) cap.held = true;
        // pushed in past where it's held by something outside (it didn't move back out as fast as
        // the rollers moved it: something's in the way): it's squashed that much, and pushes on
        // the FUEL ahead of it (and back on the robot) as hard
        const c = Math.cos(this.yaw), sn = Math.sin(this.yaw);
        const v = b.body.linvel(), vs = cap.vs || v;
        const blocked = (vs.x - v.x) * -h.ix * c + (vs.z - v.z) * h.ix * sn + (vs.y - v.y) * -h.iy > 0.15;
        const into = hx * h.ix + hy * h.iy; // (along the way in)
        const sq = cap.held && blocked ? Math.max(0, into - 0.005) : 0;
        const f = fuelForce(sq);
        if (f > 0) {
          outside += f;
          const J = f * dt;
          this.body.applyImpulse({ x: (h.ix * c) * J, y: 0, z: (-h.ix * sn) * J }, true);
        }
        // it pushes what's in the way out of the entry (back into the load, and up under the
        // weight of the pile over it), as hard as the rollers grip it plus whatever's pushing it
        // in from outside
        const F = (running ? this.intakePush : 0) + f;
        // (it comes in from the front and below: what's in its way goes back and up)
        for (const e of block) {
          if (pushed.has(e)) continue;
          pushed.add(e);
          const dx = e.p.x - path.entryX - R, dy = e.p.y - path.entryY + 0.5 * R, dz = e.p.z - cap.z;
          const d = Math.hypot(dx, dy, dz) || 1;
          const k = F / block.length / d;
          e.ext = e.ext || new THREE.Vector3();
          e.ext.x += dx * k; e.ext.y += dy * k; e.ext.z += dz * k;
        }
        waited = Math.max(waited, cap.waitT);
      } else {
        // the way in just opened: it heads in (still counting as waiting until it's in, so a load
        // that keeps pushing back into the way still stalls the rollers)
        cap.wait = false;
        if (cap.waitT) { cap.waitT += dt; waited = Math.max(waited, cap.waitT); }
      }
    }
    this.wallPush = outside;
    this.stalled = waited > STALL_T;
    this.stallT = this.stalled ? (this.stallT || 0) + dt : 0;
    // the rollers slow while FUEL waits in them, and stop when they've stalled
    this.rollerSpeed = this.stalled ? 0 : waited > 0 ? 0.35 : 1;
  }

  // A FUEL the intake let go of inside the frame: out onto the carpet in front of the bumper,
  // moving with the robot
  _dropInFront(b, lz) {
    const w = this.halfW - R;
    const p = this.localToWorld(this.halfL + R + 0.01, R + 0.01, clamp(lz, -w, w));
    const v = this.velocityAt(p), f = this.forward();
    b.body.setTranslation({ x: p.x, y: p.y, z: p.z }, true);
    b.body.setLinvel({ x: v.x + 0.3 * f.x, y: 0, z: v.z + 0.3 * f.z }, true);
    b.body.setAngvel({ x: 0, y: 0, z: 0 }, true);
    b.pos.set(p.x, p.y, p.z);
  }

  _startOuttake() {
    const front = this.bayFront();
    let best = null, bd = Infinity;
    for (const e of this.hopper.list) {
      if (e.tr) continue;
      const d = (front - e.p.x) + 0.5 * e.p.y;
      if (d < bd) { bd = d; best = e; }
    }
    if (!best) return false;
    const z = clamp(best.p.z, -this.cfg.intake.width / 2 + 0.08, this.cfg.intake.width / 2 - 0.08);
    const path = this._intakePath(z);
    const out = new THREE.Vector3(Math.max(this.halfL, front) + 0.2, 0.18, z);
    this.hopper.startTransit(best, [new THREE.Vector3(path.entryX, path.entryY, z), new THREE.Vector3(path.lipX, path.liftY, z)], () => out, 5, (e) => {
      this.hopper.remove(e);
      this._unstore(e.b);
      const p = this.localToWorld(e.p.x, e.p.y, e.p.z);
      const f = this.forward();
      const v = this.velocityAt(p);
      this.fuel.launch(e.b, p, { x: v.x + f.x * 2.8, y: 0.6, z: v.z + f.z * 2.8 }, { by: 'robot', alliance: this.alliance, legal: this.inAllianceZone(), t: this.lastT, ignoreRobot: 0.3 });
    });
    return true;
  }

  _unstore(b) {
    const i = this.stored.indexOf(b);
    if (i >= 0) this.stored.splice(i, 1);
  }

  // Target selection: HUB when legal (in own ALLIANCE ZONE), otherwise pass into own ALLIANCE ZONE
  _target() {
    const inZone = this.inAllianceZone();
    const passMode = this.cmd.pass || !inZone;
    // (where its pose estimate puts the target: Robot.aimPt)
    if (!passMode) {
      const c = this.aimHub();
      return { mode: 'hub', x: c.x, z: c.z, table: this.hubTable, inZone };
    }
    // a physical robot passes where its code does (2910's: FieldConstants' points to pass to)
    const own = this.phys?.passTarget?.();
    if (own) { const a = this.aimPt(own); return { mode: 'pass', x: a.x, z: a.z, table: this.passTable, inZone }; }
    // an AI can pick where its passes land (feeding its own zone); otherwise the nearest
    // corner of our ALLIANCE ZONE (away from the HUB)
    if (this.passTarget) { const a = this.aimPt(this.passTarget); return { mode: 'pass', x: a.x, z: a.z, table: this.passTable, inZone }; }
    const s = this.alliance === BLUE ? 1 : -1;
    // aimed well inside the corner so long lobs that scatter or bounce stay on the FIELD (G405)
    const x = s * (-HALF_L + 1.7);
    const zc = [HALF_W - 1.8, -HALF_W + 1.8];
    const z = Math.abs(this.pos.z - zc[0]) < Math.abs(this.pos.z - zc[1]) ? zc[0] : zc[1];
    const a = this.aimPt({ x, z });
    return { mode: 'pass', x: a.x, z: a.z, table: this.passTable, inZone };
  }

  // where a FUEL launched now would come down is on our half of the FIELD, clear of the walls,
  // and it doesn't drop into a HUB on the way (that would be a G407 from outside the zone);
  // anywhere: only that it doesn't drop into a HUB. A pass from out of reach (its shot's reach
  // false) can't get to our half: it may come down short anywhere on the FIELD (no rule says where
  // a pass lands), still clear of the walls (G405) and of both HUBs
  _passLands(ti = 0, anywhere = false) {
    const sh = this.cfg.shooter;
    const psi = sh.type === 'fixed' ? this.yaw + this.aimOffset : this.yaw + this.turretYaws[ti];
    // from where it really leaves, moving with the (maybe turning) robot
    const exit = sh.type === 'fixed'
      ? this._exitPoint(sh.lanes[this.lane % sh.lanes.length])
      : this.localToWorld(...this._turretExit(ti));
    const lv = this.velocityAt(exit);
    const w = this.tws[ti];
    const th = (w ? w.hood : this.hoodDeg) * DEG, v = w ? w.fly : this.flywheel;
    const sv = { x: Math.cos(psi) * Math.cos(th) * v, z: -Math.sin(psi) * Math.cos(th) * v };
    const pts = trajectoryPoints(exit, { x: sv.x + lv.x, y: Math.sin(th) * v, z: sv.z + lv.z }, 3, 0.05, spinFor(sv, ((sh.spin ?? 0) * v) / FUEL.radius));
    const x = pts[pts.length - 3], z = pts[pts.length - 1], s = this.alliance === BLUE ? 1 : -1;
    const short = (w ? w.sol : this.shot)?.reach === false;
    if (!anywhere && !(Math.abs(x) < HALF_L - 1.2 && Math.abs(z) < HALF_W - 1.2 && (short || s * x < -0.5))) return false;
    for (const a of [BLUE, RED]) {
      const c = Field.hubCenter(a);
      for (let i = 0; i < pts.length; i += 3) {
        if (pts[i + 1] < HUB.rimFront + 0.6 && Math.hypot(pts[i] - c.x, pts[i + 2] - c.z) < HUB.size / 2 + 0.3) return false;
      }
    }
    return true;
  }

  _exitPoint(laneZ = 0, ti = 0) {
    const sh = this.cfg.shooter;
    if (sh.type === 'fixed') { const e = fixedExit(sh, this.hoodDeg); return this.localToWorld(e.x, e.y, laneZ); }
    const t = this.turrets[ti];
    return this.localToWorld(t.x, sh.exitY, t.z);
  }

  // where FUEL leaves turret ti's hood right now (robot frame)
  _turretExit(ti) {
    const sh = this.cfg.shooter, t = this.turrets[ti], a = this.turretYaws[ti];
    return [t.x + Math.cos(a) * sh.exitRadius, sh.exitY, t.z - Math.sin(a) * sh.exitRadius];
  }

  _shooter(dt, t, on) {
    const sh = this.cfg.shooter;
    // (8793, as its code's ShooterMode: out of its zone it shuttles whatever it picks up, all the
    // time, except under a TRENCH, where it goes to its storage outputs; in its zone it scores as
    // the AI decides, like the others)
    const autoShuttle = !!this.phys?.autoShuttle && !this.inAllianceZone() && !underTrench(this.pos.x, this.pos.z, this.halfL);
    const wantShoot = on && (this.cmd.shoot || this.cmd.pass || autoShuttle);
    this.wantShoot = wantShoot;
    const has = this.stored.length > 0;
    this.aimOverride = null;
    this.feeding = 0;
    this.shot = null;
    this.preview = null;
    let setpoint = 0;
    let ready = false;
    let status = has ? 'Holding FUEL' : 'Empty';

    const tgt = this._target();
    const inZoneNow = tgt.inZone;
    this.lastInZone = inZoneNow;
    // spin up ahead of time: in our zone, or when the driver (an AI about to dump a pass) asks
    const prespin = on && has && (inZoneNow || !!this.cmd.prespin);
    const twin = this.turrets.length > 1;
    if (twin) ({ ready, status } = this._twinTurrets(dt, t, tgt, (wantShoot || prespin) && has, wantShoot, status));
    else if ((wantShoot || prespin) && has) {
      let exit, lv, exitAt = null;
      if (sh.type === 'fixed') {
        // The drum sits on the robot's centerline, so once aimed the shot line passes through the
        // robot center. Solve from a point that does not move when the chassis rotates: the exit's
        // distance along the shot line (a back-facing drum's exit is toward the target).
        const dx = tgt.x - this.pos.x, dz = tgt.z - this.pos.z;
        const dd = Math.hypot(dx, dz) || 1;
        exitAt = (deg) => {
          const e = fixedExit(sh, deg), along = this.aimOffset ? -e.x : e.x;
          return new THREE.Vector3(this.pos.x + (dx / dd) * along, this.pos.y + e.y, this.pos.z + (dz / dd) * along);
        };
        exit = exitAt(this.hoodDeg);
        // (the chassis' velocity smoothed: AIM_VEL_TAU; its heading follows this aim)
        lv = { x: this.aimVel.x, z: this.aimVel.z };
      } else {
        // FUEL leaves the hood exitRadius in front of the turret axis, along the shot line
        const c = this._exitPoint(0, 0);
        const dx = tgt.x - c.x, dz = tgt.z - c.z;
        const dd = Math.hypot(dx, dz) || 1;
        exit = new THREE.Vector3(c.x + (dx / dd) * sh.exitRadius, c.y, c.z + (dz / dd) * sh.exitRadius);
        lv = this.estVelAt(exit);
        // (a physical robot whose FUEL leave carrying a push of its own feed, along the chassis,
        // says how much for the turret's angle on it, as the last aim had it: phys.feedPush, m/s
        // forward. The aim takes it off what the shooter has to give, as the robot's motion)
        const push = this.phys?.feedPush?.(wrapAngle((this._lastPsi ?? Math.atan2(-dz, dx)) - this.yaw));
        if (push) { lv.x += push * Math.cos(this.yaw); lv.z -= push * Math.sin(this.yaw); }
      }
      let sol = solveMovingShot(tgt.table, exit, lv, tgt);
      // (where FUEL leaves moves with the hood: solve again from where it leaves at that angle)
      if (sol && sh.hood) {
        const e2 = exitAt(sol.theta / DEG), s2 = solveMovingShot(tgt.table, e2, lv, tgt);
        if (s2) { sol = s2; exit = e2; }
      }
      // (out of reach, a pass still has a solution: the pass table's longest throw, flat out at the
      // hood angle that carries farthest, toward the target: sol.reach false. A physical robot's own
      // code sets its speed and hood for it, from its own tables)
      if (sol) {
        this.shot = { ...sol, mode: tgt.mode, target: tgt, exit, lv };
        setpoint = sol.v;
        if (!this.phys?.ownsHood) this.hoodDeg = approach(this.hoodDeg, sol.theta / DEG, 260 * dt);
        let aimErr;
        if (sh.type === 'fixed') {
          aimErr = wrapAngle(sol.psi - this.yaw - this.aimOffset);
          if (wantShoot) {
            // chassis heading controller: time-optimal profile (no overshoot) + feed-forward on
            // how fast the aim direction moves while driving (smooth, as the aim is: AIM_VEL_TAU)
            const d = this.cfg.drive;
            // (the feed-forward is how fast the line to the target turns as the robot drives, from
            // its smoothed velocity: d/dt atan2(-dz, dx) = (dx vz - dz vx) / r^2. Taken as the step-
            // to-step change of the aim instead, every jump of the pose estimate (a vision update
            // moving it a few cm) read as a turn rate of up to 3 rad/s, and the loop swung the chassis
            // back and forth ~15 times a second through a dump (2910's, resetting to each frame))
            const rx = tgt.x - this.pos.x, rz = tgt.z - this.pos.z, r2 = Math.max(0.25, rx * rx + rz * rz);
            const ff = clamp((rx * lv.z - rz * lv.x) / r2, -3, 3);
            const a = Math.abs(aimErr);
            // (near the aim, linear at AIM_GAIN: the profile, slowing at 70% of what the tires turn
            // it at, takes over from 1.4 maxAlpha / AIM_GAIN^2, 16 deg)
            const w = Math.min(d.maxOmega, Math.sqrt(2 * 0.7 * d.maxAlpha * a), AIM_GAIN * a);
            this.aimOverride = clamp(Math.sign(aimErr) * w + ff, -d.maxOmega, d.maxOmega);
          }
        } else {
          // measured from the middle of the turret's travel (its hard stops are +-lim from there)
          const lim = sh.turretRange * DEG, mid = (this.turrets[0].center ?? 0) * DEG;
          // (a physical robot that aims its own way, 341's, says where: phys.aimPsi)
          const psi = this.phys?.aimPsi ?? sol.psi;
          const rel = wrapAngle(psi - this.yaw - mid);
          // (which way round: turretGoal, staying on its side while it shoots)
          const cur = this.turretYaw - mid;
          const { goal, over } = turretGoal(rel, cur, lim, wantShoot);
          // (held at a stop while it shoots: the chassis turns the rest, on its heading loop)
          if (over && wantShoot && TURRET_ASSIST) {
            const d = this.cfg.drive, a = Math.abs(over);
            this.aimOverride = Math.sign(over) * Math.min(d.maxOmega, Math.sqrt(2 * 0.7 * d.maxAlpha * a), AIM_GAIN * a);
          }
          // (a physical robot's turret on its motor, against its energy chain: phys.turretStep)
          this.turretYaw = this.turretYaws[0] = this.phys?.turretStep
            ? this.phys.turretStep(mid + cur, mid + goal, dt, t)
            : mid + approach(cur, goal, sh.turretRate * DEG * dt);
          aimErr = wrapAngle(psi - (this.yaw + this.turretYaw));
        }
        this._lastPsi = sol.psi;
        this.aimErr = aimErr;
        // a pass (shuttling FUEL back) doesn't have to be perfect: instead of waiting for a clean
        // shot at the aim point, it goes as soon as, with the flywheel, hood and heading as they
        // are right now, the FUEL would come down on our half of the FIELD (clear of the walls)
        const pass = tgt.mode === 'pass';
        const tol = pass ? 4 * DEG : Math.max(0.6 * DEG, Math.atan2(0.14, sol.dist));
        // (a pass from out of reach waits for the flywheel to be flat out and the hood at its
        // longest throw: anything less only falls shorter. A physical robot's code sets its own
        // speed and hood, and says itself when it feeds)
        const flat = pass && !sol.reach && !this.phys;
        const spinOk = pass ? this.flywheel > (flat ? 0.97 : 0.75) * sol.v : Math.abs(this.flywheel - sol.v) / sol.v < 0.025;
        const hoodOk = Math.abs(this.hoodDeg - sol.theta / DEG) < 1.5;
        const aimOk = Math.abs(aimErr) < tol;
        ready = pass ? spinOk && (!flat || hoodOk) && this._passLands() : spinOk && hoodOk && aimOk;
        this.passClear = !pass || this._passLands(0, true);
        status = !spinOk ? 'Spinning up' : !aimOk ? 'Aiming' : !hoodOk ? 'Hood' : 'READY';
        // (a physical robot whose own code says when it's ready to shoot says what it's waiting on)
        const own = this.phys?.shotStatus?.();
        if (own) status = own;
        if (tgt.mode === 'pass') status = ready ? 'PASS READY' : 'Pass: ' + status.toLowerCase();
        this.preview = { exit, lv, sol };
      } else {
        status = tgt.mode === 'hub' ? 'Out of range' : 'Pass out of range';
      }
    } else if (!inZoneNow && has) {
      status = 'Outside ALLIANCE ZONE';
    }
    if (!this.shot) this._lastPsi = undefined;
    // a hood that swings round the flywheel (2910's, 1114's) goes back to rest when it isn't
    // aiming a shot, and to go under a TRENCH (out, 2910's stands taller than the robot)
    if (sh.hood && (!((wantShoot || prespin) && has) || underTrench(this.pos.x, this.pos.z, this.halfL + 0.3))) {
      this.hoodDeg = approach(this.hoodDeg, sh.hood.stowDeg, 260 * dt);
    }
    if (!on) status = this.enabled ? status : 'Disabled';
    this.shotSetpoint = setpoint;
    if (!twin && !this.phys) this._flywheelStep(dt, t, on, setpoint);

    // feed (a physical robot's indexer feeds itself: js/mech/phys8793.js)
    if (this.phys) {
      // nothing here
    } else if (twin) {
      // twin turrets: each has its own feed and fires at its share of the robot's rate (bps is
      // both together), and only while it's on target: one turret alone fires at half the rate
      const per = this.tws.length / sh.bps;
      this.tws.forEach((w, i) => {
        w.feedT = Math.min((w.feedT || 0) + dt, per * 2);
        if (wantShoot && w.ok && has && this.shot) {
          while (w.feedT >= per && this._startFeed(i)) w.feedT -= per;
          this.feeding = 1;
        }
      });
    } else if (sh.feedPaced) {
      // no set rate: each lane's indexer takes the next FUEL the floor rollers bring within its
      // reach as soon as the one before has cleared its wheels. How fast that comes out is the
      // rollers' doing (bay.driveSpeed, bay.feed.speed and reach); sh.bps is what it measures.
      if (wantShoot && ready && has && this.shot) {
        for (let i = 0; i < sh.lanes.length; i++) this._startFeed(-1, i);
        this.feeding = 1;
      }
    } else {
      const period = 1 / sh.bps;
      // a fixed shooter's lanes each go when their FUEL gets there: the gaps vary (random, 0.5-1.5x
      // the period, the same rate on average); a single stream keeps its beat
      if (!this.nextPeriod) this.nextPeriod = period;
      this.feedTimer = Math.min(this.feedTimer + dt, period * 2);
      if (wantShoot && ready && has && this.shot) {
        // one FUEL starts up the feed path every period
        while (this.feedTimer >= this.nextPeriod && this._startFeed()) {
          this.feedTimer -= this.nextPeriod;
          this.nextPeriod = sh.type === 'fixed' ? period * (0.5 + Math.random()) : period;
        }
        this.feeding = 1;
      }
    }
    if (this.hopper.list.some((e) => e.tr && e.tr.feed && e.tr.t < e.tr.T && !e.tr.held)) this.feeding = 1;
    if (this.shot) this.lastMode = this.shot.mode;
    this.status = status;
    this.ready = ready;
  }

  // Flywheel dynamics (w: an object with fly / holdV / holdT; the robot itself for one shooter).
  // It keeps its last shot speed for a moment after the trigger is released, so stop-and-go
  // shooting (or passing) doesn't have to spin up from scratch every time. Torque-limited spin-up
  // (0 -> max in spinTau*2), fast closed-loop settle near the setpoint, slow coast-down.
  _spin(w, dt, t, on, setpoint) {
    const sh = this.cfg.shooter;
    if (setpoint > 0) { w.holdV = setpoint; w.holdT = t; }
    else if (on && w.holdV && t - w.holdT < 1.5) setpoint = w.holdV;
    const target = Math.min(setpoint, sh.speedMax);
    const err = target - w.fly;
    if (err > 0) w.fly += Math.min(err * (1 - Math.exp(-dt / 0.06)), (sh.speedMax / (2 * sh.spinTau)) * dt);
    else w.fly += Math.max(err * (1 - Math.exp(-dt / 0.06)), -(sh.speedMax / 3) * dt);
  }

  _flywheelStep(dt, t, on, setpoint) {
    const w = { fly: this.flywheel, holdV: this.spinHold, holdT: this.spinHoldT };
    this._spin(w, dt, t, on, setpoint);
    this.flywheel = w.fly; this.spinHold = w.holdV; this.spinHoldT = w.holdT;
  }

  // More than one turret (971): each is its own shooter, with its own flywheel and hood, solving
  // its own shot from where it sits and turning within its own travel. Any turret that's on target
  // can fire (the feed takes turns among them). If none can reach the target, the chassis turns
  // to bring the nearest one into range (on the chassis heading loop: AIM_GAIN, the profile); while
  // one can, the chassis is left alone.
  _twinTurrets(dt, t, tgt, active, wantShoot, status) {
    const sh = this.cfg.shooter, on = this.enabled && this.climbState === 'none';
    const lim = sh.turretRange * DEG, margin = 8 * DEG, pass = tgt.mode === 'pass';
    let need = Infinity, show = -1, anyReach = false, anySol = false, spun = false, aimed = false;
    this.turrets.forEach((tt, i) => {
      const w = this.tws[i];
      w.ok = false;
      w.sol = null;
      let setpoint = 0;
      if (active) {
        // FUEL leaves the hood exitRadius out from the turret axis, along the shot line
        const c = this._exitPoint(0, i);
        const dx = tgt.x - c.x, dz = tgt.z - c.z, dd = Math.hypot(dx, dz) || 1;
        const exit = new THREE.Vector3(c.x + (dx / dd) * sh.exitRadius, c.y, c.z + (dz / dd) * sh.exitRadius);
        const lv = this.estVelAt(exit);
        const sol = solveMovingShot(tgt.table, exit, lv, tgt);
        if (sol) {
          anySol = true;
          // measured from the middle of this turret's travel (its hard stops are +-lim from there)
          const mid = (tt.center ?? 0) * DEG;
          // (a physical robot that aims each turret its own way, 1706's, says where: phys.aimPsis)
          const psi = this.phys?.aimPsis?.[i] ?? sol.psi;
          const rel = wrapAngle(psi - this.yaw - mid);
          const cur = this.turretYaws[i] - mid;
          // (which way round: turretGoal, staying on its side while it shoots)
          const { goal, reach, over } = turretGoal(rel, cur, lim, wantShoot);
          const cands = reach ? [goal] : [];
          this.turretYaws[i] = mid + approach(cur, goal, sh.turretRate * DEG * dt);
          const o = over || rel - clamp(rel, margin - lim, lim - margin);
          if (Math.abs(o) < Math.abs(need)) need = o;
          if (cands.length) {
            anyReach = true;
            setpoint = sol.v;
            if (!this.phys?.ownsHood) w.hood = approach(w.hood, sol.theta / DEG, 260 * dt);
            w.sol = { ...sol, exit, lv };
            const err = Math.abs(wrapAngle(psi - (this.yaw + this.turretYaws[i])));
            const tol = pass ? 4 * DEG : Math.max(0.6 * DEG, Math.atan2(0.14, sol.dist));
            // (out of reach: flat out, at the longest throw's hood, as a single shooter)
            const flat = pass && !sol.reach && !this.phys;
            const spinOk = pass ? w.fly > (flat ? 0.97 : 0.75) * sol.v : Math.abs(w.fly - sol.v) / sol.v < 0.025;
            const hoodOk = Math.abs(w.hood - sol.theta / DEG) < 1.5;
            spun ||= spinOk; aimed ||= err < tol;
            w.ok = spinOk && err < tol && ((pass && !flat) || hoodOk);
            if (show < 0 || (w.ok && !this.tws[show].ok)) show = i;
          }
        }
      }
      if (!this.phys?.ownsFlywheel) this._spin(w, dt, t, on, setpoint);
    });
    if (active && wantShoot && !anyReach && Number.isFinite(need) && need) {
      const d = this.cfg.drive, a = Math.abs(need);
      this.aimOverride = Math.sign(need) * Math.min(d.maxOmega, Math.sqrt(2 * 0.7 * d.maxAlpha * a), AIM_GAIN * a);
    }
    // what the HUD, the preview and the anims show: the turret that's firing (or about to)
    const k = show >= 0 ? show : 0, w = this.tws[k];
    this.turretYaw = this.turretYaws[k];
    this.flywheel = w.fly;
    this.hoodDeg = w.hood;
    if (pass) for (let i = 0; i < this.tws.length; i++) if (this.tws[i].ok && !this._passLands(i)) this.tws[i].ok = false;
    const ready = this.tws.some((x) => x.ok);
    if (w.sol) {
      this.shot = { ...w.sol, mode: tgt.mode, target: tgt };
      this.preview = { exit: w.sol.exit, lv: w.sol.lv, sol: w.sol };
      status = ready ? 'READY' : !spun ? 'Spinning up' : !aimed ? 'Aiming' : 'Hood';
      if (pass) status = ready ? 'PASS READY' : 'Pass: ' + status.toLowerCase();
    } else if (active) status = anySol ? 'Turning to aim' : tgt.mode === 'hub' ? 'Out of range' : 'Pass out of range';
    else if (!tgt.inZone && this.stored.length) status = 'Outside ALLIANCE ZONE';
    return { ready, status };
  }

  // a point on the feed path: where it is now (feed.rotates: it's on the rotor's arm, 4946's Dye
  // Rotor, and turns with it about the rotor's center)
  _feedAt(x, y, z) {
    const v = new THREE.Vector3(x, y, z), r = this.cfg.bay.feed.rotates && this.cfg.bay.rotor;
    if (!r) return v;
    const a = this.hopper.finAngle * (r.dir ?? 1), c = Math.cos(a), s = Math.sin(a), dx = x - r.x, dz = z - r.z;
    v.x = r.x + dx * c + dz * s;
    v.z = r.z - dx * s + dz * c;
    return v;
  }

  // The FUEL nearest the feed point starts up the feed path (indexer, ramp, turret) and leaves
  // the shooter when it gets there.
  // (twin turrets: for turret `turret`, which has to be on target)
  _startFeed(turret = -1, lane = -1) {
    const sh = this.cfg.shooter, f = this.cfg.bay.feed;
    let laneZ = f.z ?? 0;
    let ti = 0;
    if (this.turrets.length > 1) {
      if (turret < 0 || !this.tws[turret].ok) return false;
      ti = turret;
      this.lane = ti;
    }
    // a fixed shooter's lanes don't take turns in a perfect order: whichever lane's FUEL gets to
    // its wheels first goes (random, never the same lane twice running)
    if (sh.type === 'fixed' && lane >= 0) {
      // (a given lane: free once the FUEL it took last is a ball's width up its path)
      const last = (this.laneLast ||= [])[lane];
      if (last && last.tr && this.hopper.traveled(last.tr) < D_LANE) return false;
      this.lane = lane;
      laneZ = sh.lanes[lane];
    } else if (sh.type === 'fixed') {
      const n = sh.lanes.length, prev = this.lane % n;
      this.lane = n > 1 ? (prev + 1 + Math.floor(Math.random() * (n - 1))) % n : 0;
      laneZ = sh.lanes[this.lane];
    }
    else if (f.zs) laneZ = f.zs[ti]; // twin turrets: each has its own side of the separator
    const fp = this._feedAt(f.x, 0, laneZ);
    fp.y = this.hopper.floorAt(fp.x, fp.z) + R;
    let best = null, bd = Infinity;
    for (const e of this.hopper.list) {
      if (e.tr) continue;
      const d = e.p.distanceToSquared(fp);
      if (d < bd) { bd = d; best = e; }
    }
    if (!best) return false;
    // a single-file indexer only takes the FUEL that's got to it (the conveyor brings the rest)
    if (f.reach && bd > f.reach * f.reach) return false;
    if (sh.type !== 'fixed') this.lane++;
    const via = (f.vias ? f.vias[ti] : f.via).map(([x, y, z]) => this._feedAt(x, y, z ?? laneZ));
    const end = sh.type === 'fixed'
      ? () => { const e = fixedExit(sh, this.hoodDeg); return new THREE.Vector3(e.x, e.y, laneZ); }
      : () => new THREE.Vector3(...this._turretExit(ti));
    // it goes into the wheels only while the shot is on (and with more than one turret, its own
    // turret is on target); otherwise it waits at their entry (the end of the feed path, inside
    // the shooter), the ones behind it queued up a ball apart. Once in the wheels it's launched.
    const gate = () => this.ready && (this.turrets.length < 2 || this.tws[ti].ok) && !!this.shot && this.enabled && (this.cmd.shoot || this.cmd.pass);
    // (f.speed: the indexer's own speed up the path, however long that takes)
    this.hopper.startTransit(best, via, end, f.speed ?? FEED_SPEED, (e) => this._fire(e, this.shot ? this.shot.mode : this.lastMode || 'hub'), { gate, queue: `${ti}:${laneZ}`, maxT: f.speed ? Infinity : 0.2 });
    best.tr.feed = true;
    best.tr.turret = ti;
    if (lane >= 0) this.laneLast[lane] = best;
    return true;
  }

  _fire(e, mode) {
    const sh = this.cfg.shooter;
    const b = e.b;
    this.hopper.remove(e);
    this._unstore(b);
    const exit = this.localToWorld(e.p.x, e.p.y, e.p.z);
    const ti = e.tr?.turret ?? 0, w = this.tws[ti]; // w: that turret's own shooter (971)
    let psi = sh.type === 'fixed' ? this.yaw + this.aimOffset : this.yaw + this.turretYaws[ti];
    const k = this.noiseScale ?? 1; // AI skill: extra scatter for weaker drivers
    psi += gauss() * sh.yawSigma * k * DEG;
    const th = (w ? w.hood : this.hoodDeg) * DEG + gauss() * sh.angleSigma * k * DEG;
    const v = (w ? w.fly : this.flywheel) * (1 + gauss() * sh.speedSigma * k);
    const lv = this.velocityAt(exit);
    const vel = {
      x: Math.cos(psi) * Math.cos(th) * v + lv.x,
      y: Math.sin(th) * v,
      z: -Math.sin(psi) * Math.cos(th) * v + lv.z,
    };
    this.fuel.launch(b, exit, vel, {
      by: 'robot', robot: this, mode, alliance: this.alliance, legal: this.lastInZone,
      t: this.lastT, ignoreRobot: 0.35, spin: true,
    });
    if (w) w.fly *= 1 - sh.shotDrop; else this.flywheel *= 1 - sh.shotDrop;
    this.stats.shots++;
    if (mode === 'pass') this.stats.passes++;
  }

  // ------------------------------------------------------------------ climbing (optional add-on)
  // The add-on climber is on the back of the robot, so it backs up to the TOWER's RUNGS
  climbPose() {
    const s = this.alliance === BLUE ? 1 : -1;
    const ladderX = -HALF_L + TOWER.uprightFx + TOWER.uprightDeep / 2;
    const x = ladderX + this.halfL + 0.03;
    const z = HALF_W - TOWER.fy;
    return { x: s * x, z: s * z, yaw: this.alliance === BLUE ? 0 : Math.PI };
  }

  canStartClimb() {
    if (!this.climberCfg || this.climbState !== 'none') return false;
    const p = this.climbPose();
    return Math.hypot(this.pos.x - p.x, this.pos.z - p.z) < 1.4;
  }

  requestClimb() {
    if (!this.climberCfg) return 'No climber installed';
    // (the robot a person drives, in TELEOP: their button works the climber by hand)
    if (this.driverClimb) return this.toggleClimber();
    if (this.climbState === 'none') {
      if (!this.canStartClimb()) return 'Drive to the front of your TOWER to climb';
      this.climbState = 'aligning';
      return null;
    }
    if (this.climbState === 'aligning') { this.climbState = 'none'; return null; }
    if (this.climbState === 'hanging' && this.climbTarget > this.climbLevel) { this.climbState = 'climbing'; return null; }
    this.climbState = 'descending';
    return null;
  }

  _alignCommand() {
    const p = this.climbPose();
    const ex = p.x - this.pos.x, ez = p.z - this.pos.z;
    const eyaw = wrapAngle(p.yaw - this.yaw);
    const dist = Math.hypot(ex, ez);
    if (dist < 0.03 && Math.abs(eyaw) < 2 * DEG && this.vel.length() < 0.12) {
      this.climbState = 'climbing';
      this.climbTime = 0;
      this.body.setRotation(yawQuat(this.yaw), true);
      this.body.setBodyType(RAPIER.RigidBodyType.KinematicPositionBased, true);
      this.climbBase = { x: this.pos.x, y: this.pos.y, z: this.pos.z };
      return { vx: 0, vz: 0, omega: 0 };
    }
    const sp = Math.min(2.2, dist * 3);
    return { vx: (ex / (dist || 1)) * sp, vz: (ez / (dist || 1)) * sp, omega: clamp(eyaw * 6, -4, 4) };
  }

  // The climber of a robot a person drives, in TELEOP: one button raises it and lowers it (no
  // automatic lining up, climbing or lid: an AI's, and an AUTO's, are requestClimb's and its
  // mechanisms' own). Raised with the robot's back at its TOWER (climbPose, within 0.3 m and 20 deg),
  // its hooks go over the RUNG; lowered then, they pull the robot up off the carpet to climbTarget's
  // LEVEL over that LEVEL's climb time, and raised again they let it back down. 1678's lid rides on its
  // climber (js/mech/phys1678.js liftScale): the same button raises and lowers it.
  get driverClimb() { return !!this.humanDriven && !!this.climberCfg && !!this.match?.isTeleop; }
  toggleClimber() {
    this.climberUp = !this.climberUp;
    if (this.climberUp) return this.climbState !== 'none' ? 'Climber up: letting the robot down' : 'Climber up';
    return this.hooked ? 'Climber down: climbing' : 'Climber down';
  }
  _manualClimb(dt) {
    const c = this.climberCfg;
    if (!this._manual) {
      // (taking over from AUTO: the climber where it is, 1678's lid where its code left it)
      this._manual = true;
      this.climberExt = this.phys?.liftNow ? this.phys.liftNow() : 0;
      this.climberUp ||= this.climberExt > 0.5;
    }
    const lvl = Math.max(1, this.climbTarget), lift = CLIMB_LIFT[lvl];
    const tUp = Math.max(0.3, c.times[1] ?? 1.6), tClimb = Math.max(0.3, c.times[lvl] ?? 2);
    if (this.climbState === 'none') {
      const p = this.climbPose();
      const atTower = Math.hypot(this.pos.x - p.x, this.pos.z - p.z) < 0.3 && Math.abs(wrapAngle(p.yaw - this.yaw)) < 20 * DEG;
      if (this.hooked && !atTower) this.hooked = false;
      if (!this.hooked && atTower && this.climberExt >= 0.98) this.hooked = true;
    }
    const rate = this.hooked ? 1 / tClimb : 1 / tUp;
    this.climberExt = clamp(this.climberExt + (this.climberUp ? rate : -rate) * dt, 0, 1);
    if (!this.hooked) return;
    const want = (1 - this.climberExt) * lift;
    if (this.climbState === 'none') {
      if (want <= 0) return;
      // (the hooks bite: from here the climber carries the robot)
      this.climbTime = 0;
      this.body.setRotation(yawQuat(this.yaw), true);
      this.body.setBodyType(RAPIER.RigidBodyType.KinematicPositionBased, true);
      this.climbBase = { x: this.pos.x, y: this.pos.y, z: this.pos.z };
    }
    this.climbLift = want;
    this.climbState = want <= 0 ? 'none' : this.climberExt <= 0 ? 'hanging' : this.climberUp ? 'descending' : 'climbing';
    this.climbLevel = this.climbState === 'none' ? 0 : this.climbLevelFromLift(want);
    if (this.climbState === 'none') {
      this.body.setBodyType(RAPIER.RigidBodyType.Dynamic, true);
      this.body.setLinvel({ x: 0, y: 0, z: 0 }, true);
    } else {
      const b = this.climbBase;
      this.body.setNextKinematicTranslation({ x: b.x, y: b.y + want, z: b.z });
    }
  }

  _climbStep(dt) {
    const c = this.climberCfg;
    const target = CLIMB_LIFT[this.climbTarget];
    if (this.climbState === 'climbing') {
      // time-based profile between levels
      const lvl = this.climbLevelFromLift(this.climbLift);
      const nextLvl = Math.min(this.climbTarget, lvl + 1);
      const segT = Math.max(0.3, (c.times[nextLvl] ?? 2) - (c.times[nextLvl - 1] ?? 0));
      const segH = CLIMB_LIFT[nextLvl] - CLIMB_LIFT[nextLvl - 1];
      this.climbLift = Math.min(target, this.climbLift + (segH / segT) * dt);
      if (this.climbLift >= target - 1e-4) this.climbState = 'hanging';
    } else if (this.climbState === 'descending') {
      this.climbLift = Math.max(0, this.climbLift - 0.45 * dt);
      if (this.climbLift <= 0) {
        this.climbState = 'none';
        this.body.setBodyType(RAPIER.RigidBodyType.Dynamic, true);
        this.body.setLinvel({ x: 0, y: 0, z: 0 }, true);
      }
    }
    this.climbLevel = this.climbState === 'hanging' || this.climbState === 'climbing' || this.climbState === 'descending'
      ? this.climbLevelFromLift(this.climbLift) : 0;
    if (this.climbState !== 'none') {
      const b = this.climbBase;
      this.body.setNextKinematicTranslation({ x: b.x, y: b.y + this.climbLift, z: b.z });
    }
  }

  climbLevelFromLift(lift) {
    let l = 0;
    for (let i = 1; i <= 3; i++) if (lift >= CLIMB_LIFT[i] - 1e-3) l = i;
    return l;
  }

  // ------------------------------------------------------------------ visuals
  update(dt) {
    this.applyVisual(this.visualState(), dt);
  }

  // What the model is drawn from, as data: where it is, its stored FUEL and how each is pressed,
  // and its mechanisms' state (the model's anim). plain: the load as plain points (the physics
  // thread sends this to the page: js/simWorker.js)
  visualState(plain = false) {
    const sh = this.cfg.shooter;
    const list = this.hopper.list;
    const n = Math.min(list.length, this.model.storedMesh.instanceMatrix.count);
    const at = new Float64Array(3 * n), k = new Uint8Array(n), patches = new Float32Array(16 * n), one = this._touch || (this._touch = new Float32Array(16));
    const dmg = new Float32Array(4 * n); // (each one's wear, drawn: js/fuelDamage.js)
    for (let i = 0; i < n; i++) {
      wearSlot(list[i].b, dmg, 4 * i);
      k[i] = this.hopper.touchPatches(list[i], one);
      patches.set(one.subarray(0, 4 * Math.min(4, k[i])), 16 * i);
      at[3 * i] = list[i].p.x; at[3 * i + 1] = list[i].p.y; at[3 * i + 2] = list[i].p.z;
    }
    return {
      pos: [this.pos.x, this.pos.y, this.pos.z], quat: [this.quat.x, this.quat.y, this.quat.z, this.quat.w],
      vel: [this.vel.x, this.vel.z], omega: this.omega, yaw: this.yaw, climbState: this.climbState, climbLift: this.climbLift,
      climberExt: this.driverClimb ? this.climberExt : null,
      stored: { n, at, k, patches, dmg },
      anim: {
      intakeDeploy: this.intakeDeploy,
      // (a physical arm's own turn from its CAD pose, rad: 1678's, 8793's)
      armTurn: this.phys?.armTurn?.(),
      floorSpin: this.phys?.floorSpin?.(),
      // (a physical floor's lift and hood's turn from their CAD poses, rad: 581's)
      floorTurn: this.phys?.floorTurn?.(),
      hoodTurn: this.phys?.hoodTurn?.(),
      // (a physical rotor's turn, rad, clockwise from above: 604's)
      rotorTurn: this.phys?.rotorTurn?.(),
      // (a physical robot's other moving parts: 1706's spindexers, hoods and wheels)
      mech: this.phys?.mechPose?.(),
      intakeSpeed: this.intakeSpeed * (this.intakeSpeed > 0 ? this.rollerSpeed ?? 1 : 1),
      hopperDeploy: this.hopperDeploy,
      flywheel: this.flywheel,
      feeding: this.feeding,
      hoodDeg: this.hoodDeg,
      turretYaw: this.turretYaw,
      turretYaws: this.turretYaws,
      climbLift: this.climbLift,
      climbState: this.climbState,
      // (a climber a person works by hand: how far out it is, 0-1; null: the automatic one's)
      climberExt: this.driverClimb ? this.climberExt : null,
      rotorAngle: this.hopper.finAngle,
      // (a physical robot's FUEL are the field's, not in its hopper's list)
      load: plain ? (this.phys?.netLoad ? this.phys.netLoad() : this.hopper.list).map((e) => ({ p: { x: e.p.x, y: e.p.y, z: e.p.z } })) : this.phys?.netLoad ? this.phys.netLoad() : this.hopper.list,
      lift: this.hopper.liftScale,
},
    };
  }

  // the model drawn from visualState()
  applyVisual(vs, dt) {
    const v = this.visual;
    // the model follows the body, tilt and all (climbing leans it back a little on the hooks)
    v.position.set(vs.pos[0], vs.pos[1], vs.pos[2]);
    v.quaternion.set(vs.quat[0], vs.quat[1], vs.quat[2], vs.quat[3]);
    if (vs.climbState !== 'none') v.rotateZ(-Math.min(0.12, vs.climbLift * 0.15));
    // stored FUEL
    const m = this.model;
    const { n, at, k: ks, patches, dmg } = vs.stored;
    if (m.storedDmg && dmg) { m.storedDmg.array.set(dmg); m.storedDmg.needsUpdate = true; }
    const mat = new THREE.Matrix4();
    // squeezed FUEL is drawn flattened where it's pressed (against other FUEL and the walls)
    const tc = m.storedTouch || [];
    for (let i = 0; i < n; i++) {
      const k = ks[i], P = 16 * i;
      for (let j = 0; j < tc.length; j++) {
        const a = tc[j].array, o = 4 * i;
        if (j < k) { a[o] = patches[P + 4 * j]; a[o + 1] = patches[P + 4 * j + 1]; a[o + 2] = patches[P + 4 * j + 2]; a[o + 3] = patches[P + 4 * j + 3]; }
        else { a[o] = 0; a[o + 1] = 1; a[o + 2] = 0; a[o + 3] = 1; } // no patch: a plane beyond the ball
      }
      mat.makeTranslation(at[3 * i], at[3 * i + 1], at[3 * i + 2]);
      m.storedMesh.setMatrixAt(i, mat);
    }
    for (const a of tc) a.needsUpdate = true;
    m.storedMesh.count = n;
    m.storedMesh.instanceMatrix.needsUpdate = true;
    // mechanisms (what spins fast is drawn motion-blurred: js/spinBlur.js)
    spinBlurBegin();
    m.anim(vs.anim, dt);
    // swerve module steering to match the motion
    const c = Math.cos(vs.yaw), sn = Math.sin(vs.yaw), lv = { x: vs.vel[0] * c - vs.vel[1] * sn, z: vs.vel[0] * sn + vs.vel[1] * c };
    for (const mod of m.modules) {
      const p = mod.pivot.parent.position;
      const vx = lv.x + vs.omega * p.z;
      const vz = lv.z - vs.omega * p.x;
      if (Math.hypot(vx, vz) > 0.05) mod.pivot.rotation.y = -Math.atan2(vz, vx);
      mod.wheel.rotation.y -= Math.hypot(vx, vz) * dt / WHEEL_R;
    }
    spinBlurEnd(m, v);
    if (m.climber) {
      m.climber.hook.position.y = 0.55 + (vs.climberExt != null ? 0.25 * vs.climberExt : vs.climbState === 'aligning' ? 0.25 : vs.climbState !== 'none' ? Math.max(0, 0.25 - vs.climbLift) : 0);
    }
  }

  // whether it fits under a TRENCH arm right now (a load bulging its net, or a raised lid, doesn't)
  fitsTrenchNow() { return fitsTrench(this.cfg) && this.topY <= TRENCH.clearHeight - 0.005; }
  // fits once a folded intake is lowered (the AI lowers it on its way under)
  fitsTrenchLowered() { return fitsTrench(this.cfg) && this.topStowed <= TRENCH.clearHeight - 0.005; }
  // the load is nearly up to a TRENCH arm: more FUEL would make it too tall to get under
  // (only where the load can push the top up: under a net or a lid; a fixed hopper top already fits)
  // (after it's stayed that high a moment: a FUEL tumbling in on top doesn't count)
  loadNearTrench() { return this.loadHighT > 0.3; }
  // deploying the intake raises the top (1678's lid rides up with the hopper extension), so it
  // stays in near a TRENCH arm. Not a physical robot's: its own controls bring the lid down near
  // a TRENCH whatever the intake's doing (1678's isNearingTrench, js/mech/phys1678.js)
  get deployRaisesTop() { return !!this.cfg.bay.lift && !this.phys; }

  worldToLocalVec(x, z) {
    const c = Math.cos(this.yaw), s = Math.sin(this.yaw);
    return { x: x * c - z * s, z: x * s + z * c };
  }

  previewPoints() {
    if (!this.preview) return null;
    const { exit, lv, sol } = this.preview;
    const psi = this.cfg.shooter.type === 'fixed' ? this.yaw + this.aimOffset : this.yaw + this.turretYaw;
    const v = this.flywheel > 0.5 ? Math.max(this.flywheel, 0) : sol.v;
    const th = this.hoodDeg * DEG;
    const sv = { x: Math.cos(psi) * Math.cos(th) * v, z: -Math.sin(psi) * Math.cos(th) * v };
    return trajectoryPoints(exit, { x: sv.x + lv.x, y: Math.sin(th) * v, z: sv.z + lv.z }, 3, 0.05, spinFor(sv, ((this.cfg.shooter.spin ?? 0) * v) / FUEL.radius));
  }
}

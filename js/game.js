// One match: robots, human players, autos, AIs and rules, independent of rendering and input.
// Used by the browser game (main.js) and by the headless self-play trainer (tools/train.mjs).
//
// Any number of ROBOTS per ALLIANCE. settings.matchMode picks how they're set up:
//   'practice' - just your robot
//   '1v1'      - you (or an AI in watch mode) against one AI opponent (settings.opponent...)
//   '3v3'      - settings.slots: six { robot, auto, start, driver, skill, brain? }, blue 1-3 then red 1-3;
//                driver is 'you', an AI strategy ('scorer', 'defense', 'hybrid') or 'empty'
// Without a matchMode (the headless tools) it's '1v1', with no opponent if opponent is 'off'.
// Neural-network drivers (js/nn): a driver / opponent of 'nn' drives with settings.driverPolicy /
// oppPolicy (a js/nn/policy.js Policy), AUTO included. In an 'nn' slot, optional `teleop`
// selects a scripted strategy after AUTO, and `scriptedAuto` runs the slot's AUTO routine.
// A driver of 'external' is driven by the caller, which sets robot.cmd every step
// (the neural-net training workers do this).
import { Robot } from './robot.js';
import { Match } from './match.js';
import { HumanPlayer } from './humanPlayer.js';
import { AutoRunner, startPose, customSelection, assignStarts, DIAGONAL_AUTO_4414 } from './auto.js';
import { OpponentAI, opponentAuto } from './opponent.js';
import { RobotRules } from './rules.js';
import { NNDriver } from './nn/driver.js';
import { ROBOTS, CLIMBER_OPTIONS } from './robotConfigs.js';
import { BLUE, RED, other } from './constants.js';

const IDLE_CMD = { vx: 0, vz: 0, omega: 0, intake: false, shoot: false, pass: false, outtake: false };

export const SLOT_DRIVERS = ['you', 'scorer', 'defense', 'hybrid', 'nn', 'empty'];
export const DEFAULT_SLOTS = [
  { robot: '2910', auto: 'best', start: 'leftTrench', driver: 'you', skill: 'champs' },
  { robot: '4414', auto: 'best', start: 'hub', driver: 'scorer', skill: 'champs' },
  { robot: '8793', auto: 'defendStage', start: 'rightBump', driver: 'defense', skill: 'champs' },
  { robot: '1678', auto: 'best', start: 'leftTrench', driver: 'scorer', skill: 'champs' },
  { robot: '971', auto: 'best', start: 'hub', driver: 'scorer', skill: 'champs' },
  { robot: '1690', auto: 'best', start: 'rightBump', driver: 'hybrid', skill: 'champs' },
];
export const slotAlliance = (i) => (i < 3 ? BLUE : RED);
const cfgOf = (e) => ROBOTS[e.robot] || ROBOTS['2910'];

export function canRunDiagonalAuto(settings) {
  return settings.matchMode === 'practice' && settings.robot === '4414' && settings.alliance === BLUE;
}

// The robots in the match: { alliance, station (0-2), robot, auto, start, customSide, driver
// ('human' or an AI strategy), skill, brain, plan, preload, you }
export function matchEntries(s) {
  const preload = s.preload ?? 8;
  if (s.matchMode === '3v3') {
    return (s.slots || DEFAULT_SLOTS).map((sl, i) => ({ sl, i })).filter(({ sl }) => sl.driver !== 'empty').map(({ sl, i }) => ({
      alliance: slotAlliance(i), station: i % 3, robot: sl.robot, auto: sl.auto, start: sl.start, customSide: 'drawn',
      driver: sl.driver === 'you' ? 'human' : sl.driver, skill: sl.skill, brain: sl.brain || (sl.skill === 'mine' ? s.mineBrain : null),
      preload, plan: sl.plan, you: sl.driver === 'you' || sl.driver === 'external', policy: sl.policy || s.slotPolicy,
      teleop: sl.teleop, scriptedAuto: sl.scriptedAuto,
    }));
  }
  const diagonal = s.auto === 'diagonal4414';
  const out = [{
    alliance: s.alliance, station: s.ds ?? 1, robot: s.robot, auto: diagonal ? 'best' : s.auto, start: s.start, customSide: s.customSide,
    driver: s.driver || 'human', skill: s.driverSkill, brain: s.driverBrain,
    plan: diagonal && canRunDiagonalAuto(s) ? DIAGONAL_AUTO_4414 : s.autoPlan, preload, you: true,
    policy: s.driverPolicy,
  }];
  if (s.matchMode !== 'practice' && s.opponent && s.opponent !== 'off') {
    const oa = opponentAuto(s.opponent);
    out.push({
      alliance: other(s.alliance), station: 1, robot: s.oppRobot || '4414', auto: oa.routine, start: oa.start,
      driver: s.opponent, skill: s.oppSkill, brain: s.oppBrain, plan: s.oppAutoPlan, preload: 8, you: false,
      policy: s.oppPolicy,
    });
  }
  return out;
}

// world: { physics, scene, field, fuel }. settings: the menu settings (see ui.js DEFAULT_SETTINGS),
// plus optional driverBrain / oppBrain overrides for training.
export function createGame(world, settings, { onEvent = () => {}, prev = null } = {}) {
  const { physics, scene, field, fuel } = world;
  if (prev) for (const r of prev.robots) r.destroy();
  const entries = matchEntries(settings);
  const youEntry = entries.find((e) => e.you) || null;
  const me = youEntry ? youEntry.alliance : entries[0] ? entries[0].alliance : BLUE; // the side the camera and HUD take
  const match = new Match({ playerAlliance: me, onEvent });
  fuel.match = match;
  const rules = new RobotRules(match);
  // starting spots, alliance by alliance, in driver station order
  for (const a of [BLUE, RED]) {
    const list = entries.filter((e) => e.alliance === a).sort((x, y) => x.station - y.station);
    assignStarts(list).forEach((st, k) => Object.assign(list[k], { startKey: st.start, plan: st.plan, team: st.team || null }));
  }
  const pre = fuel.stage(entries.reduce((n, e) => n + e.preload, 0));
  let k = 0;
  const units = entries.map((e) => {
    const robot = new Robot({ cfg: cfgOf(e), alliance: e.alliance, physics, scene, field, fuel, match, climber: (e.you && CLIMBER_OPTIONS[settings.climber]) || cfgOf(e).climber || null });
    // (the team's own auto, from its side: js/teamAutos.js)
    const custom = e.team ? { auto: e.team, mirror: false } : customSelection(e.auto, e.customSide);
    const pose = e === youEntry && settings.playerPose
      ? settings.playerPose
      : startPose(e.startKey || e.start, robot, e.alliance, custom, e.plan);
    robot.spawn(pose.x, pose.z, pose.yaw);
    robot.loadFuel(pre.slice(k, k + e.preload));
    k += e.preload;
    const auto = new AutoRunner(robot, e.auto, e.startKey || e.start, e.alliance, custom, e.plan);
    // (a robot you drive: its mechanisms don't do what an AI's emulated driver would, js/mech)
    robot.humanDriven = e.driver === 'human';
    return { robot, auto, ai: null, entry: e, human: e.driver === 'human', external: e.driver === 'external' };
  });
  const robots = units.map((u) => u.robot);
  // each robot's pose estimate (js/localize.js): its own seeded draws, by its slot
  robots.forEach((r, i) => r.loc.init(robots, i));
  for (const u of units) u.auto.foes = robots.filter((r) => r.alliance !== u.robot.alliance);
  for (const u of units) {
    if (u.human || u.external) continue;
    const a = u.robot.alliance;
    const { driver, policy, teleop, scriptedAuto, skill, brain } = u.entry;
    const context = {
      robot: u.robot, foes: robots.filter((r) => r.alliance !== a), mates: robots.filter((r) => r.alliance === a && r !== u.robot),
      match, fuel,
    };
    if (driver === 'nn') {
      const createTeleop = teleop ? () => new OpponentAI({ ...context, rules, strategy: teleop, skill, brain }) : null;
      u.ai = new NNDriver({ ...context, policy, createTeleop, scriptedAuto });
    } else {
      u.ai = new OpponentAI({ ...context, rules, strategy: driver, skill, brain });
    }
  }
  const you = units.find((u) => u.entry.you) || null;
  const lead = you || units.find((u) => u.robot.alliance === me) || units[0];
  // a human player per ALLIANCE: yours throws when you tell it to (unless set to auto-throw
  // or nobody on your ALLIANCE is driving)
  const hps = {};
  for (const a of [BLUE, RED]) {
    hps[a] = new HumanPlayer({ alliance: a, field, fuel, match });
    hps[a].auto = !(you && you.human && a === me && settings.hp !== 'auto');
  }
  const foeUnit = units.find((u) => u.robot.alliance !== me) || null;
  return {
    match, units, robots, rules, fuel, settings, me, you,
    robot: lead ? lead.robot : null, auto: lead ? lead.auto : null, hp: hps[me], hps,
    // your robot driven by an AI (watch mode); 1v1 compatibility: the first opponent
    driverAI: you && !you.human ? you.ai : null,
    opp: foeUnit ? { robot: foeUnit.robot, hp: hps[other(me)], auto: foeUnit.auto, ai: foeUnit.ai } : null,
    fieldRelative: true, slow: false, driver: null, hpControls: {},
  };
}

// The robots' steps before the world's. A physical robot whose step can reach no FUEL another
// robot's can (the ones within 1 m of it, its ball path's, the ones it's pulling in: no other
// robot's) touches nothing another robot's step does, so its step can run in three parts: up to
// its mechanisms (all such robots first, in order), the mechanisms of all of them together
// (runner(robots, dt): on other threads, js/mech/mechThreads.js; or here one after another), then
// the rest of each. The others step whole, in order, as they always have. The same steps either
// way, to the bit (tools/samecheck.mjs).
export function preStepRobots(robots, dt, runner = null) {
  if (!PHASED || robots.length < 2) { for (const r of robots) r.preStep(dt); return; }
  const balls = robots[0].fuel?.balls ?? [], claim = new Map(), shared = new Set();
  robots.forEach((r, i) => {
    const mark = (b) => { const o = claim.get(b); if (o === undefined) claim.set(b, i); else if (o !== i) { shared.add(o); shared.add(i); } };
    const p = r.body.translation(), M = 1.05;
    for (const b of balls) if (b.state === 'field' && Math.abs(b.pos.x - p.x) <= M && Math.abs(b.pos.z - p.z) <= M) mark(b);
    if (r.phys) for (const b of r.phys.owned) mark(b);
    for (const c of r.captured ?? []) mark(c.b);
  });
  const alone = robots.map((r, i) => !!r.phys && !shared.has(i));
  robots.forEach((r, i) => (alone[i] ? r.preStepBegin(dt) : r.preStep(dt)));
  const run = robots.filter((r, i) => alone[i] && r.phys._mechs);
  if (runner && run.length) runner(run, dt); else for (const r of run) r.phys.mechRun(dt);
  robots.forEach((r, i) => { if (alone[i]) r.preStepEnd(dt); });
}
const PHASED = globalThis.process?.env?.PHASED !== '0';

// One fixed physics step. probe(phase): called after each part of it, for tools that look inside
// a step (tools/native-trace.mjs); it only looks.
export function stepGame(game, world, dt, probe = null) {
  const { match, robots, units } = game;
  const prevPhase = match.phase;
  match.update(dt, robots);
  for (const r of robots) {
    if (prevPhase === 'pre' && match.phase === 'auto' && r.cfg.intake.latched) r.forceDeploy = true;
    if (r.forceDeploy && r.intakeDeploy >= 1) r.forceDeploy = false;
    r.enabled = match.robotEnabled;
  }
  probe?.('match');
  for (const u of units) {
    if (u.external) continue; // robot.cmd is set by the caller
    if (match.isAuto && u.ai && u.ai.drivesAuto) u.ai.update(dt);
    else if (match.isAuto) {
      u.auto.update(dt);
      if (u.ai) u.ai.label = 'AUTO routine';
    } else if (u === game.you && game.driverAI && u.human) {
      // a test hook put an AI in the driver's seat
      if (match.isTeleop) game.driverAI.update(dt); else Object.assign(u.robot.cmd, IDLE_CMD);
    } else if (u.ai) u.ai.update(dt);
    else if (match.isTeleop && game.driver) Object.assign(u.robot.cmd, game.driver);
    else Object.assign(u.robot.cmd, IDLE_CMD);
  }
  probe?.('drivers');
  preStepRobots(robots, dt, game.mechRunner);
  probe?.('robotsPre');
  world.fuel.preStep(dt);
  probe?.('fuelPre');
  world.physics.step();
  probe?.('physics');
  world.fuel.postStep(dt, match.t);
  probe?.('fuelPost');
  for (const r of robots) r.postStep(dt, match.t);
  probe?.('robotsPost');
  game.rules.update(dt, robots);
  probe?.('rules');
}

// Per-frame (not per physics step) updates: HUB processing, FUEL returns, human players
export function frameGame(game, dt) {
  const t = game.match.t;
  game.fuel.update(dt, t);
  for (const a of [BLUE, RED]) game.hps[a].update(dt, t, a === game.me ? game.hpControls : {});
}

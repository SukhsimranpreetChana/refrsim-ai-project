// Local, offline comparison only. No original source or weights are modified.
import fs from 'node:fs';
import path from 'node:path';
import { createWorld, mulberry32 } from './headless.mjs';
import { createGame, stepGame, frameGame } from '../js/game.js';
import { Policy } from '../js/nn/policy.js';
import { parseBrainText } from '../js/brainFile.js';
import { ROBOT_ORDER } from '../js/robotConfigs.js';
import { BLUE, RED, PHYSICS_DT } from '../js/constants.js';

const args = process.argv.slice(2);
const get = (key, fallback) => { const i = args.indexOf('--' + key); return i < 0 ? fallback : args[i+1]; };
const policyFile = get('policy', 'runs/navigation-cpu/policy/current.json');
const count = Number(get('matches', '2'));
const opp = get('opponent', 'off');
const modes = get('modes', 'trained,evolved').split(',');
const requested = get('robots', '4414,1678,2910,1114,4946,2056');
const robots = requested === 'all' ? ROBOT_ORDER.slice() : [...new Set(requested.split(','))].filter(r => {if (!ROBOT_ORDER.includes(r)) {console.warn('Skipping unavailable robot '+r);return false;} return true;});
if (!robots.length) throw new Error('No supported robots. Installed: '+ROBOT_ORDER.join(','));
console.log('Testing robots: '+robots.join(', '));
const oppSkill = get('opponent-skill', 'champs');
const brainFile = get('brain', 'runs/strategy-v4.json');
const seed0 = Number(get('seed', '60414'));
const starts = ['rightTrench', 'leftTrench', 'hub'];
const output = get('out', `benchmark-multi-${opp}-${Date.now()}.json`);
if (!Number.isInteger(count) || count < 1 || count > 100 || !Number.isInteger(seed0) || !['off','scorer','defense','hybrid'].includes(opp) || modes.some(m => !['nn','guarded','scorer','trained','hybrid','evolved','evolved-hybrid'].includes(m))) throw new Error('Invalid options. See README.');
if (!['rookie','regional','champs','trained'].includes(oppSkill)) throw new Error('Invalid opponent skill');
let evolvedBrain = null;
if (modes.some(m => m.startsWith('evolved'))) {
  const text = fs.readFileSync(brainFile, 'utf8');
  evolvedBrain = parseBrainText(text);
  if (!evolvedBrain) throw new Error('No valid strategy values in '+brainFile);
  const file = JSON.parse(text);
  if (file.evolved === false) console.warn('WARNING: this file contains a fallback strategy, not an accepted evolved strategy.');
  console.log('Loaded strategy: '+brainFile+'; validation '+JSON.stringify(file.info?.validation ?? null));
}
const policy = modes.some(m => m === 'nn' || m === 'guarded') ? new Policy(JSON.parse(fs.readFileSync(policyFile,'utf8'))) : null;
if (fs.existsSync(output)) throw new Error('Output exists; choose a new --out filename.');

function makeGuard() {
  let blocked = 0, cooldown = 0, escape = 0, dir = [0,0], n = 0;
  const stats = { recoveries: 0, recoverySeconds: 0, blockedShotsSeconds: 0 };
  return { stats, apply(game, dt) {
    const r = game.robot, cmd = r.cmd;
    if (!game.match.robotEnabled) { blocked = escape = cooldown = 0; return; }
    // G407 conservative interlock. Not a complete legal-action filter.
    if (cmd.shoot && !r.inAllianceZone()) { cmd.shoot = false; stats.blockedShotsSeconds += dt; }
    // The command is in world coordinates (m/s), as is robot velocity.
    cooldown = Math.max(0, cooldown - dt);
    const want = Math.hypot(cmd.vx, cmd.vz), speed = Math.hypot(r.vel.x, r.vel.z);
    if (escape <= 0 && cooldown === 0) {
      if (want > 1 && speed < 0.15) blocked += dt; else blocked = 0;
      if (blocked >= 1.2) {
        // Back away in the opposite direction, alternating a small lateral offset.
        const theta = Math.atan2(-cmd.vz, -cmd.vx) + (n++ % 2 ? -0.35 : 0.35);
        dir = [Math.cos(theta), Math.sin(theta)]; escape = 0.8; blocked = 0;
        stats.recoveries++;
      }
    }
    if (escape > 0) {
      const v = 0.45 * r.cfg.drive.maxSpeed;
      Object.assign(cmd, { vx: dir[0]*v, vz: dir[1]*v, omega: 0, shoot: false, pass: false, outtake: false });
      stats.recoverySeconds += dt;
      escape = Math.max(0, escape - dt);
      if (escape === 0) cooldown = 0.25;
    }
  }};
}
async function play(mode, i, robot) {
  const seed = seed0 + i, start = starts[i % starts.length];
  const world = await createWorld();
  const oldRandom = Math.random, oldSeed = globalThis.SIM_SEED;
  Math.random = mulberry32(seed); globalThis.SIM_SEED = seed;
  try {
    const nn = mode === 'nn' || mode === 'guarded';
    const game = createGame(world, { matchMode: '1v1', alliance: BLUE, robot, climber: 'none', preload: 8, hp: 'auto', auto: nn ? 'none' : 'best', start, customSide: 'drawn', driver: nn ? 'nn' : mode === 'hybrid' || mode === 'evolved-hybrid' ? 'hybrid' : 'scorer', driverSkill: mode === 'trained' ? 'trained' : 'champs', driverPolicy: nn ? policy : null, driverBrain: mode.startsWith('evolved') ? evolvedBrain : null, opponent: opp, oppRobot: robot, oppSkill });
    const guard = mode === 'guarded' ? makeGuard() : null;
    let probeCount = 0, step = 0, blockedSeconds = 0, streak = 0, distance = 0, enabledSeconds = 0;
    let last = {x: game.robot.pos.x, z: game.robot.pos.z};
    while (!game.match.over && step < 30000) {
      stepGame(game, world, PHYSICS_DT, phase => {
        if (phase === 'drivers' && guard) { probeCount++; guard.apply(game, PHYSICS_DT); }
      });
      if (guard && step === 0 && !probeCount) throw new Error('This simulator version lacks the drivers probe; guarded benchmark cannot run. No source files were changed.');
      const r = game.robot;
      if (game.match.robotEnabled) {
        enabledSeconds += PHYSICS_DT;
        distance += Math.hypot(r.pos.x-last.x,r.pos.z-last.z);
        const blocked = Math.hypot(r.cmd.vx,r.cmd.vz) > 1 && Math.hypot(r.vel.x,r.vel.z) < 0.15;
        streak = blocked ? streak + PHYSICS_DT : 0;
        if (streak >= 1.2) blockedSeconds += PHYSICS_DT;
      } else streak = 0;
      last = {x:r.pos.x,z:r.pos.z};
      if (++step % 2 === 0) frameGame(game, 2*PHYSICS_DT);
    }
    if (!game.match.over) throw new Error('Match did not finish within step limit');
    const m = game.match, r = game.robot;
    const fouls = m.score[BLUE].fouls;
    return { robot, mode, seed, start, opponent: opp, opponentSkill: oppSkill, points: m.total(BLUE), opponentPoints: m.total(RED), fuelPoints: m.fuelPoints(BLUE), autoFuel: m.score[BLUE].autoFuel, inactiveFuel: m.score[BLUE].inactiveFuel, shots: r.stats.shots, passes: r.stats.passes, intaked: r.stats.intaked, foulRules: fouls.map(f => f.rule), foulPointsGiven: fouls.reduce((s,f)=>s+f.pts,0), blockedSeconds: +blockedSeconds.toFixed(2), enabledSeconds: +enabledSeconds.toFixed(2), distanceMeters: +distance.toFixed(2), ...(guard ? { recoveries: guard.stats.recoveries, recoverySeconds: +guard.stats.recoverySeconds.toFixed(2), blockedShotsSeconds: +guard.stats.blockedShotsSeconds.toFixed(2) } : {}) };
  } finally { Math.random = oldRandom; globalThis.SIM_SEED = oldSeed; world.physics.world.free(); }
}
const results=[];
console.log(`Multi-robot offline comparison: ${count} matches per mode; opponent=${opp}/${oppSkill}; policy=${policyFile}`);
for (const robot of robots) for (let i=0; i<count; i++) for (const mode of modes) {
  console.log(`Starting ${robot} ${mode}, seed ${seed0+i}, match ${i+1}/${count}`);
  const r = await play(mode,i,robot); results.push(r);
  fs.writeFileSync(output, JSON.stringify({config:{policyFile,brainFile,count,opp,oppSkill,modes,seed0,robots},results},null,2));
  console.log(`${mode}: ${r.points}-${r.opponentPoints}; fuel ${r.fuelPoints}; shots ${r.shots}; fouls ${r.foulPointsGiven} pts; blocked ${r.blockedSeconds}s; recovery ${r.recoveries ?? '-'} `);
}
const mean=(rows,k)=>+(rows.reduce((s,r)=>s+r[k],0)/rows.length).toFixed(1);
console.table(robots.flatMap(robot=>modes.map(mode=>{const rows=results.filter(r=>r.mode===mode&&r.robot===robot);return {robot,mode,points:mean(rows,'points'),autoFuel:mean(rows,'autoFuel'),teleopFuel:+(mean(rows,'fuelPoints')-mean(rows,'autoFuel')).toFixed(1),margin:+(mean(rows,'points')-mean(rows,'opponentPoints')).toFixed(1),foulsGiven:mean(rows,'foulPointsGiven'),blockedSeconds:mean(rows,'blockedSeconds'),intaked:mean(rows,'intaked'),shots:mean(rows,'shots'),inactiveFuel:mean(rows,'inactiveFuel'),passes:mean(rows,'passes'),wins:opp==='off'?'n/a':rows.filter(r=>r.points>r.opponentPoints).length+'/'+rows.length};})));
console.log('Saved '+path.resolve(output));

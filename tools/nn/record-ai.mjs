// Record the pre-programmed AIs driving, for the neural network to learn from (imitation): full
// matches in the full simulator between the Champs-level AIs (Scorer, Defense, Hybrid),
// writing what each robot saw (the network's observation) and what it did (as network actions)
// every 0.1 s. Runs one match per CPU thread at a time until it has --samples decisions.
//   node --import ./tools/node-env.mjs tools/nn/record-ai.mjs [--out recordings-ai] [--samples 1000000]
//        [--workers N] [--skill champs] [--teams 1,3] [--robots 4414] [--strategy scorer]
// With --strategy, record only the alliance playing that strategy, against the usual mix.
// --matches-per-robot N records at least N matches for each chassis at each selected team size.
// It uses a fixed schedule instead of the sample limit, with Scorer as the default strategy.
// Then: nn-train-gpu.bat --bc recordings-ai   (or train.py --bc recordings-ai)
// Each file: a uint32 header length, a JSON header, then obs as float16 [n*obsDim] and actions as
// float32 [n*actDim].
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fork } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { ROBOT_ORDER } from '../../js/robotConfigs.js';

const args = process.argv.slice(2);
const arg = (k, d) => { const i = args.indexOf('--' + k); return i >= 0 ? args[i + 1] : d; };
const OUT = arg('out', 'recordings-ai');
const SAMPLES = +arg('samples', 1000000);
const REQUESTED_WORKERS = +arg('workers', Math.max(1, os.cpus().length - 1));
const SKILL = arg('skill', 'champs');
const TEAMS = [...new Set(arg('teams', '1,3').split(',').map(Number))];
const robotArg = arg('robots', 'all');
const ONLY = robotArg === 'all' ? null : [...new Set(robotArg.split(',').map((name) => name.trim()))];
const perRobot = arg('matches-per-robot', null);
const ROUNDS = perRobot === null ? null : Number(perRobot);
const FOCUS = arg('strategy', ROUNDS === null ? null : 'scorer');
const PARENT = +arg('parent', 0); // the trainer that started it: stop when it's gone
const alive = (pid) => { try { process.kill(pid, 0); return true; } catch (e) { return e.code === 'EPERM'; } };
if (!Number.isSafeInteger(REQUESTED_WORKERS) || REQUESTED_WORKERS < 1) throw new Error('--workers must be a positive integer');
if (TEAMS.some((size) => ![1, 2, 3].includes(size))) throw new Error('--teams accepts 1, 2, or 3');
if (ONLY?.some((model) => !ROBOT_ORDER.includes(model))) throw new Error(`--robots accepts all or a comma-separated list of ${ROBOT_ORDER.join(', ')}`);
if (ROUNDS !== null && (!Number.isSafeInteger(ROUNDS) || ROUNDS < 1)) throw new Error('--matches-per-robot must be a positive integer');
if (FOCUS !== null && !['scorer', 'hybrid', 'defense'].includes(FOCUS)) {
  console.error('--strategy must be scorer, hybrid, or defense');
  process.exit(1);
}

const jobs = [];
if (ROUNDS !== null) {
  const models = ONLY ?? ROBOT_ORDER;
  for (let round = 0; round < ROUNDS; round++) {
    for (const teams of TEAMS) {
      for (let offset = 0; offset < models.length; offset += teams) {
        const robots = Array.from({ length: teams }, (_, i) => models[(round + offset + i) % models.length]);
        jobs.push({ teams, robots });
      }
    }
  }
}
const WORKERS = ROUNDS === null ? REQUESTED_WORKERS : Math.min(REQUESTED_WORKERS, jobs.length);

// float32 -> float16 bits (round to nearest; enough for observations, which are all small numbers)
const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
function toHalf(v) {
  f32[0] = v;
  const x = u32[0], sign = (x >>> 16) & 0x8000, e = ((x >>> 23) & 0xff) - 127 + 15, m = x & 0x7fffff;
  if (e >= 31) return sign | 0x7c00;
  if (e <= 0) return e < -10 ? sign : sign | ((m | 0x800000) >> (1 - e + 13));
  return sign | (e << 10) | ((m + 0x1000) >> 13);
}

if (!args.includes('--worker')) {
  // ---------------------------------------------------------------- manager
  fs.mkdirSync(OUT, { recursive: true });
  let have = 0;
  for (const f of fs.readdirSync(OUT)) {
    if (!f.endsWith('.aidemo')) continue;
    const buf = fs.readFileSync(path.join(OUT, f));
    have += JSON.parse(buf.subarray(4, 4 + buf.readUInt32LE(0)).toString()).n;
  }
  if (ROUNDS === null) {
    console.log(`${have.toLocaleString()} decisions recorded already in ${OUT}; recording up to ${SAMPLES.toLocaleString()} with ${WORKERS} workers (Ctrl+C stops; what's saved stays).`);
    if (have >= SAMPLES) process.exit(0);
  } else {
    console.log(`Recording ${jobs.length} matches across ${(ONLY ?? ROBOT_ORDER).length} chassis with ${WORKERS} workers into ${OUT}.`);
  }
  const me = fileURLToPath(import.meta.url);
  const kids = [];
  if (PARENT) setInterval(() => { if (!alive(PARENT)) { for (const c of kids) c.kill(); process.exit(0); } }, 5000).unref();
  let matches = 0, remaining = WORKERS;
  for (let i = 0; i < WORKERS; i++) {
    const k = fork(me, [...args, '--worker', '--id', String(i)], { execArgv: process.execArgv });
    k.on('message', (m) => {
      have += m.n;
      matches++;
      const details = `${m.teams}v${m.teams} ${m.who}: ${m.score}`;
      if (ROUNDS !== null) console.log(`${matches}/${jobs.length} matches: ${m.robots.join(', ')} (${details})`);
      else {
        process.stdout.write(`\r${have.toLocaleString()} / ${SAMPLES.toLocaleString()} decisions, ${matches} matches (${details})          `);
        if (have >= SAMPLES) { for (const c of kids) c.kill(); console.log('\nDone.'); process.exit(0); }
      }
    });
    k.on('error', (error) => console.error(error.message));
    k.on('close', () => {
      if (--remaining > 0) return;
      if (ROUNDS !== null && matches === jobs.length) console.log('Done.');
      else {
        console.error(`Recording stopped after ${matches} matches.`);
        process.exitCode = 1;
      }
    });
    kids.push(k);
  }
} else {
  // ---------------------------------------------------------------- worker: one match after another
  const { createWorld } = await import('../headless.mjs');
  const { createGame, stepGame, frameGame } = await import('../../js/game.js');
  const { buildObs, cmdToAction, OBS_DIM, ACT_DIM, OBS_VERSION, DECISION_DT } = await import('../../js/nn/obs.js');
  const { PHYSICS_DT, BLUE, RED } = await import('../../js/constants.js');
  const { START_ORDER } = await import('../../js/auto.js');
  const id = Number(arg('id', 0));
  const pick = (a) => a[Math.floor(Math.random() * a.length)];
  const strategy = () => { const u = Math.random(); return u < 0.6 ? 'scorer' : u < 0.85 ? 'hybrid' : 'defense'; };
  const every = Math.round(DECISION_DT / PHYSICS_DT);
  for (let n = id; ROUNDS === null || n < jobs.length; n += WORKERS) {
    if (!alive(process.ppid) || (PARENT && !alive(PARENT))) process.exit(0);
    const job = jobs[n];
    const k = job?.teams ?? pick(TEAMS);
    const demoSide = FOCUS ? pick([BLUE, RED]) : BLUE;
    const slots = [];
    for (const a of [BLUE, RED]) {
      const st = [...START_ORDER].sort(() => Math.random() - 0.5);
      const models = ONLY && a === demoSide ? ONLY : ROBOT_ORDER;
      for (let i = 0; i < 3; i++) {
        if (i >= k) slots.push({ driver: 'empty', robot: '2910' });
        else {
          const robot = a === demoSide && job ? job.robots[i] : pick(models);
          slots.push({ driver: a === demoSide && FOCUS ? FOCUS : strategy(), robot, auto: 'best', start: st[i], skill: SKILL });
        }
      }
    }
    const world = await createWorld();
    const obs = [], act = [];
    let score = '';
    try {
      const game = createGame(world, { matchMode: '3v3', slots, alliance: BLUE, preload: 8, hp: 'auto', climber: 'none' });
      const m = game.match, robots = game.robots;
      const others = robots.map((r) => ({ foes: robots.filter((q) => q.alliance !== r.alliance), mates: robots.filter((q) => q.alliance === r.alliance && q !== r) }));
      const o = new Float32Array(OBS_DIM), a = new Float32Array(ACT_DIM);
      let step = 0;
      while (!m.over && step < 30000) {
        stepGame(game, world, PHYSICS_DT); // the AIs set their commands in here
        if (m.robotEnabled && step % every === 0) {
          robots.forEach((r, i) => {
            if (FOCUS && r.alliance !== demoSide) return;
            if (ONLY && !ONLY.includes(r.cfg.key)) return;
            buildObs(r, others[i], m, world.fuel, o);
            cmdToAction(r, r.cmd, a);
            obs.push(Uint16Array.from(o, toHalf));
            act.push(Float32Array.from(a));
          });
        }
        if (++step % 2 === 0) frameGame(game, 2 * PHYSICS_DT);
      }
      if (!m.over) throw new Error('Match did not finish within the step limit');
      score = `${m.total(BLUE)}-${m.total(RED)}`;
    } catch (e) {
      if (ROUNDS !== null) throw e;
      process.stderr.write(String((e && e.stack) || e) + '\n');
      continue;
    } finally {
      world.physics.world.free();
    }
    const N = obs.length;
    const recorded = slots.filter((s, i) => s.driver !== 'empty' && (i < 3 ? BLUE : RED) === demoSide).map((s) => s.robot);
    const head = Buffer.from(JSON.stringify({
      format: 'rebuilt-nn-aidemo', obsVersion: OBS_VERSION, obsDim: OBS_DIM, actDim: ACT_DIM, n: N, skill: SKILL, teams: k,
      ...(FOCUS ? { strategy: FOCUS, alliance: demoSide, robots: recorded } : {}),
    }));
    const len = Buffer.alloc(4);
    len.writeUInt32LE(head.length);
    const ob = Buffer.alloc(N * OBS_DIM * 2), ab = Buffer.alloc(N * ACT_DIM * 4);
    obs.forEach((x, i) => Buffer.from(x.buffer).copy(ob, i * OBS_DIM * 2));
    act.forEach((x, i) => Buffer.from(x.buffer).copy(ab, i * ACT_DIM * 4));
    const file = path.join(OUT, `ai_${Date.now()}_${id}_${n}.aidemo`);
    fs.writeFileSync(file + '.tmp', Buffer.concat([len, head, ob, ab]));
    fs.renameSync(file + '.tmp', file);
    process.send({ n: N, teams: k, who: slots.filter((s) => s.driver !== 'empty').map((s) => s.driver[0].toUpperCase()).join(''), score, robots: recorded });
  }
}

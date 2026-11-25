// Self-play training for the robot AI's strategy ("brain", see BRAIN_SPEC in js/opponent.js).
//
//   npm run train                       # 10 generations of 3v3 matches
//   npm run train -- --gens 30 --pop 12 --scenarios 8 --resume
//   npm run train -- --teams 1          # 1v1 matches (the original setup)
//   npm run train -- --profile recover-pass --teams 2 --robots 4414,4946 --hours 6
//   npm run train -- --quick            # smoke test
//   npm run train -- --from rebuilt-ai-brain.json   # continue from a brain exported in-game
//   npm run train -- --out runs/brain.json --resume  # keep the result in its own file (and go on from it)
//
// Each generation samples candidate brains around the current mean (mirrored Gaussian noise
// in normalized parameter space) and plays every candidate through the same seeded scenarios:
// full 2:40 headless matches on the real field with all 504 FUEL, against opponents from a
// league (the hand-tuned brain plus earlier snapshots of the trained one). In 3v3 a scenario is
// a random draw of robots and roles (scorer / hybrid / defense) for both ALLIANCES: all three on
// the candidate's ALLIANCE run the candidate brain, the other three a brain from the league.
// Scores are ranked per scenario so a lopsided matchup counts as much as a close one, and the
// mean moves toward the best half. At the end the trained brain and the hand-tuned brain each play the same
// held-out scenarios and the paired score difference is reported. The result is written to
// js/trainedBrain.js (the "Trained" skill level) and the history to tools/training-log.json.
import { Worker } from 'node:worker_threads';
import { writeFileSync, readFileSync, existsSync, mkdirSync, renameSync } from 'node:fs';
import { availableParallelism, cpus } from 'node:os';
import { dirname } from 'node:path';
import { BRAIN_SPEC, DEFAULT_BRAIN, SCORER_VARIANTS } from '../js/opponent.js';
import { TRAINED_BRAIN } from '../js/trainedBrain.js';
import { mulberry32 } from './headless.mjs';
import { ROBOT_ORDER } from '../js/robotConfigs.js';
import { START_ORDER } from '../js/auto.js';
import { brainFileText, parseBrainText } from '../js/brainFile.js';

// ------------------------------------------------------------------ options
const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf('--' + k); return i >= 0 ? +args[i + 1] : d; };
const flag = (k) => args.includes('--' + k);
const sarg = (k) => { const i = args.indexOf('--' + k); return i >= 0 ? args[i + 1] : null; };
if (flag('help')) {
  console.log(`npm run train -- [options]
  --teams LIST     Match sizes from 1,2,3
  --profile MODE   Tune a Scorer variant: ${Object.keys(SCORER_VARIANTS).join(', ')}
  --robots LIST    Robot pool for profile matches, or all (default: 4414,4946)
  --gens N         Maximum generations (default: 10)
  --pop N          Candidates per generation (default: 8)
  --scenarios N    Training match setups per generation
  --validate N     Fresh match setups for validation (default: 12)
  --workers N      Concurrent simulator workers
  --score-weight N Add N times our TELEOP FUEL to match margin when ranking (default: 0)
  --hours N        Time before starting a final validation, checked between generations
  --seed N         Random seed
  --out PATH       Save a validated brain (profile runs also save a generation checkpoint)
  --from PATH      Start from an existing brain or checkpoint
  --resume         Continue from the last result at --out
  --quick          Short smoke test`);
  process.exit(0);
}
const PROFILE = sarg('profile');
if (PROFILE && !Object.hasOwn(SCORER_VARIANTS, PROFILE)) throw new Error(`Unknown Scorer profile: ${PROFILE}`);
const ROBOT_LIST = sarg('robots') ?? '4414,4946';
const PROFILE_ROBOTS = ROBOT_LIST === 'all' ? ROBOT_ORDER : ROBOT_LIST.split(',');
if (PROFILE && PROFILE_ROBOTS.some((robot) => !ROBOT_ORDER.includes(robot))) throw new Error(`Unknown robot in --robots ${ROBOT_LIST}`);
const QUICK = flag('quick');
const GENS = opt('gens', QUICK ? 1 : 10);
const POP = Math.max(2, 2 * Math.round(opt('pop', QUICK ? 2 : 8) / 2)); // even (mirrored pairs)
const TEAMS = (sarg('teams') ?? (PROFILE ? '2' : '3')).split(',').map(Number);
if (TEAMS.some((n) => n !== 1 && n !== 2 && n !== 3)) throw new Error('--teams accepts 1, 2, or 3');
const SCEN = opt('scenarios', QUICK ? 2 : TEAMS.includes(3) ? 6 : 4);
const VALID = opt('validate', QUICK ? 2 : 12);
const defaultWorkers = PROFILE ? Math.min(12, availableParallelism()) : cpus().length;
const WORKERS = Math.max(1, Math.min(opt('workers', defaultWorkers), (POP + 1) * SCEN));
const SEED = opt('seed', Date.now() % 1e9);
const RESUME = flag('resume');
const HOURS = opt('hours', Infinity);
const SCORE_WEIGHT = opt('score-weight', 0);
if (!(HOURS > 0)) throw new Error('--hours must be positive');
if (!Number.isFinite(SCORE_WEIGHT) || SCORE_WEIGHT < 0) throw new Error('--score-weight must be a nonnegative number');
// --out: the result goes to this JSON file ({ brain, info, history }) instead of js/trainedBrain.js
// (a file an update leaves alone); with --resume it goes on from what's there
const OUT = sarg('out') ?? (PROFILE ? `runs/${PROFILE}-${SEED}.json` : null);
const FROM = sarg('from') || (OUT && RESUME && existsSync(OUT) ? OUT : null);
const NO_SAVE = flag('no-save');
const CHECKPOINT = PROFILE && OUT && !QUICK && !NO_SAVE ? `${OUT.replace(/\.json$/i, '')}.checkpoint.json` : null;
const rng = mulberry32(SEED);

// A full-skill Scorer shares its cycle settings across this lineup.
const KEYS = PROFILE ? [
  'stageMargin', 'topUp', 'shootSpeed', 'shootAccel', 'pushThrough', 'passBatch', 'dropFx',
  'collectSpeed', 'density', 'ownZone', 'intakeDist', 'stockpile', 'steal', 'zoneMin',
] : Object.keys(BRAIN_SPEC);
const toX = (brain) => KEYS.map((k) => (brain[k] - BRAIN_SPEC[k].min) / (BRAIN_SPEC[k].max - BRAIN_SPEC[k].min));
function toBrain(x) {
  const params = Object.fromEntries(KEYS.map((k, i) => {
    const s = BRAIN_SPEC[k];
    return [k, +(s.min + Math.min(1, Math.max(0, x[i])) * (s.max - s.min)).toFixed(3)];
  }));
  return PROFILE ? { ...start, ...params } : params;
}
const gauss = () => { let u = 0; while (!u) u = rng(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng()); };
const pick = (a) => a[Math.floor(rng() * a.length)];

// ------------------------------------------------------------------ worker pool
class Pool {
  constructor(n) {
    this.idle = [];
    this.queue = [];
    this.jobs = new Map();
    this.nextId = 1;
    this.workers = [];
    for (let i = 0; i < n; i++) {
      const w = new Worker(new URL('./worker.mjs', import.meta.url));
      w.on('message', (msg) => {
        if (msg.ready) { this.idle.push(w); this._pump(); return; }
        const job = this.jobs.get(msg.id);
        this.jobs.delete(msg.id);
        this.idle.push(w);
        if (msg.error) job.reject(new Error(msg.error)); else job.resolve(msg.result);
        this._pump();
      });
      w.on('error', (e) => { console.error('worker error', e); process.exit(1); });
      this.workers.push(w);
    }
  }
  run(task) {
    return new Promise((resolve, reject) => {
      const id = this.nextId++;
      this.jobs.set(id, { resolve, reject });
      this.queue.push({ id, ...task });
      this._pump();
    });
  }
  _pump() {
    while (this.idle.length && this.queue.length) this.idle.pop().postMessage(this.queue.shift());
  }
  close() { for (const w of this.workers) w.terminate(); }
}

// Fresh worker caches keep every candidate on the same seeded FUEL and shot streams.
function runFresh(task) {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL('./worker.mjs', import.meta.url), { workerData: task });
    let result;
    worker.once('message', (msg) => { result = msg; });
    worker.once('error', reject);
    worker.once('exit', (code) => {
      if (code === 0 && result?.result) resolve(result.result);
      else reject(new Error(result?.error ?? `Match at seed ${task.seed} exited without a result (code ${code})`));
    });
  });
}

// ------------------------------------------------------------------ scenarios
const ROBOTS = ['2910', '4414', '8793'];
const A_STRATS = ['scorer', 'hybrid', 'scorer', 'hybrid', 'defense']; // what the learner plays
const role = () => { const u = rng(); return u < 0.6 ? 'scorer' : u < 0.85 ? 'hybrid' : 'defense'; };
// 3v3: robots and roles drawn for both ALLIANCES; the candidate's brain goes in at evaluate()
function scenarioTeam(teams, league) {
  const slots = [];
  for (let a = 0; a < 2; a++) {
    const st = [...START_ORDER].sort(() => rng() - 0.5);
    const brain = a === 1 ? pick(league) : null;
    for (let i = 0; i < 3; i++) slots.push(i < teams
      ? { driver: role(), skill: 'champs', robot: pick(ROBOT_ORDER), auto: 'best', start: st[i], brain }
      : { driver: 'empty' });
  }
  return { teams, slots, allianceA: 'blue', seed: Math.floor(rng() * 1e9) };
}

function scenarioProfile(teams, league, index, random) {
  const allianceA = index % 4 < 2 ? 'blue' : 'red';
  const opponent = index % 2 === 0 ? 'scorer' : 'hybrid';
  const rotation = Math.floor(index / 4);
  const roster = Array.from({ length: teams }, (_, i) => PROFILE_ROBOTS[(rotation + i) % PROFILE_ROBOTS.length]);
  const rivalBrain = league[Math.floor(random() * league.length)];
  const slots = ['blue', 'red'].flatMap((alliance) => {
    const starts = [...START_ORDER];
    const own = alliance === allianceA;
    return Array.from({ length: 3 }, (_, i) => {
      if (i >= teams) return { driver: 'empty' };
      const [start] = starts.splice(Math.floor(random() * starts.length), 1);
      return { driver: own ? 'scorer' : opponent, skill: 'champs', robot: roster[i], auto: 'best', start, brain: own ? null : rivalBrain };
    });
  });
  return { teams, slots, allianceA, opponent, seed: Math.floor(random() * 1e9) };
}

function scenarios(n, league, offset, random = rng) {
  const out = [];
  for (let i = 0; i < n; i++) {
    const teams = TEAMS[(offset + i) % TEAMS.length];
    if (PROFILE) { out.push(scenarioProfile(teams, league, offset + i, random)); continue; }
    if (teams > 1) { out.push(scenarioTeam(teams, league)); continue; }
    const sa = A_STRATS[(offset + i) % A_STRATS.length];
    const sb = sa === 'defense' ? pick(['scorer', 'hybrid']) : pick(['scorer', 'hybrid', 'defense']);
    out.push({
      a: { strategy: sa, skill: 'champs', robot: pick(ROBOTS) },
      b: { strategy: sb, skill: 'champs', robot: pick(ROBOTS), brain: pick(league) },
      allianceA: rng() < 0.5 ? 'blue' : 'red',
      seed: Math.floor(rng() * 1e9),
    });
  }
  return out;
}

// every candidate x scenario; returns margins[candidate][scenario]
async function evaluate(pool, brains, scen) {
  const tasks = [];
  brains.forEach((brain, c) => scen.forEach((s, j) => {
    let task = { ...s, a: { ...s.a, brain } };
    if (s.slots) {
      const ownBrain = PROFILE ? { ...brain, ...SCORER_VARIANTS[PROFILE] } : brain;
      const slots = s.slots.map((sl, k) => ((k < 3 ? 'blue' : 'red') === s.allianceA ? { ...sl, brain: ownBrain } : sl));
      task = { game: { matchMode: '3v3', alliance: s.allianceA, slots }, allianceA: s.allianceA, seed: s.seed };
    }
    tasks.push({ c, j, task });
  }));
  const margins = brains.map(() => new Array(scen.length).fill(0));
  const detail = brains.map(() => []);
  async function record({ c, j, task }) {
    const r = await (pool ? pool.run(task) : runFresh(task));
    margins[c][j] = r.margin;
    detail[c][j] = r;
  }
  if (pool) await Promise.all(tasks.map(record));
  else {
    let next = 0;
    await Promise.all(Array.from({ length: Math.min(WORKERS, tasks.length) }, async () => {
      while (next < tasks.length) await record(tasks[next++]);
    }));
  }
  return { margins, detail };
}

// average per-scenario rank in [0, 1] (1 = best in every scenario)
function rankFitness(margins) {
  const n = margins.length, k = margins[0].length;
  const fit = new Array(n).fill(0);
  for (let j = 0; j < k; j++) {
    const order = [...margins.keys()].sort((p, q) => margins[p][j] - margins[q][j]);
    // ties share the average rank
    let i = 0;
    while (i < n) {
      let e = i;
      while (e + 1 < n && margins[order[e + 1]][j] === margins[order[i]][j]) e++;
      const r = (i + e) / 2 / Math.max(1, n - 1);
      for (let t = i; t <= e; t++) fit[order[t]] += r / k;
      i = e + 1;
    }
  }
  return fit;
}

const avg = (a) => a.reduce((s, v) => s + v, 0) / a.length;
const fmtBrain = (b) => KEYS.map((k) => `${k}=${b[k]}`).join(' ');
const teleopFuel = ({ a }) => a.fuel - a.autoFuel;
const objective = (result) => result.margin + SCORE_WEIGHT * teleopFuel(result);

function writeResult(path, data) {
  mkdirSync(dirname(path), { recursive: true });
  const temp = `${path}.${process.pid}.tmp`;
  writeFileSync(temp, JSON.stringify(data, null, 1) + '\n');
  renameSync(temp, path);
}

const scenarioLabel = (s) => s.slots
  ? [0, 3].map((i) => s.slots.slice(i, i + 3).filter((sl) => sl.driver !== 'empty').map((sl) => `${sl.driver[0].toUpperCase()}${sl.robot}`).join(' ')).join(' vs ')
  : `${s.a.strategy}/${s.a.robot} vs ${s.b.strategy}/${s.b.robot}`;

// ------------------------------------------------------------------ training loop
const t0 = performance.now();
const pool = PROFILE ? null : new Pool(WORKERS);
let fromBrain = null;
if (FROM) {
  fromBrain = parseBrainText(readFileSync(FROM, 'utf8'));
  if (!fromBrain) { console.error(`${FROM} has no brain values`); process.exit(1); }
}
const start = fromBrain ? { ...DEFAULT_BRAIN, ...fromBrain } : RESUME && !PROFILE ? TRAINED_BRAIN : DEFAULT_BRAIN;
const baseline = PROFILE ? { ...DEFAULT_BRAIN, ...start } : DEFAULT_BRAIN;
let mean = toX({ ...DEFAULT_BRAIN, ...start });
let sigma = opt('sigma', 0.12);
const league = [DEFAULT_BRAIN];
if (RESUME || fromBrain) league.push(start);
const history = [];
let matches = 0;
console.log(`Self-play training (${TEAMS.map((k) => `${k}v${k}`).join(" + ")}): ${GENS} generations x (${POP} candidates + mean) x ${SCEN} scenarios, ${WORKERS} workers, seed ${SEED}`);
if (PROFILE) console.log(`Scorer profile ${PROFILE}, roster ${PROFILE_ROBOTS.join(', ')}, built-in AUTO`);
if (SCORE_WEIGHT) console.log(`Ranking by match margin + ${SCORE_WEIGHT} × own TELEOP FUEL`);
if (CHECKPOINT) console.log(`Saving a checkpoint after each generation to ${CHECKPOINT}`);
console.log(`start: ${fmtBrain(toBrain(mean))}`);

for (let g = 1; g <= GENS; g++) {
  if (g > 1 && performance.now() - t0 >= HOURS * 3600000) break;
  const tg = performance.now();
  const eps = [];
  for (let i = 0; i < POP / 2; i++) { const e = KEYS.map(() => gauss()); eps.push(e, e.map((v) => -v)); }
  const xs = eps.map((e) => mean.map((m, i) => Math.min(1, Math.max(0, m + sigma * e[i]))));
  xs.push(mean.slice()); // the current mean, for progress reporting
  const brains = xs.map(toBrain);
  const scen = scenarios(SCEN, league, g * SCEN);
  const { margins, detail } = await evaluate(pool, brains, scen);
  matches += brains.length * scen.length;
  const fit = rankFitness(SCORE_WEIGHT ? detail.map((games) => games.map(objective)) : margins);
  // recombine the best half with log-rank weights
  const order = [...fit.keys()].sort((p, q) => fit[q] - fit[p]);
  const mu = Math.max(1, Math.floor(xs.length / 2));
  const w = order.slice(0, mu).map((_, i) => Math.log(mu + 0.5) - Math.log(i + 1));
  const ws = w.reduce((s, v) => s + v, 0);
  mean = mean.map((_, d) => order.slice(0, mu).reduce((s, c, i) => s + (w[i] / ws) * xs[c][d], 0));
  sigma = Math.max(0.03, sigma * 0.92);
  if (g % 3 === 0) { league.push(toBrain(mean)); if (league.length > 5) league.splice(1, 1); }
  const meanIdx = xs.length - 1;
  const rec = {
    gen: g, sigma: +sigma.toFixed(3), seconds: Math.round((performance.now() - tg) / 1000),
    scenarios: scen.map(scenarioLabel),
    meanMargin: Math.round(avg(margins[meanIdx])), bestMargin: Math.round(avg(margins[order[0]])),
    meanRank: +fit[meanIdx].toFixed(2), brain: toBrain(mean),
  };
  history.push(rec);
  if (CHECKPOINT) writeResult(CHECKPOINT, { brain: rec.brain, info: { profile: PROFILE, seed: SEED, generation: g, matches, sigma: rec.sigma }, history });
  const eta = ((performance.now() - t0) / g) * (GENS - g) / 60000;
  console.log(`gen ${g}/${GENS}  ${rec.seconds}s  old-mean margin ${rec.meanMargin}  best ${rec.bestMargin}  old-mean rank ${rec.meanRank}  sigma ${rec.sigma}  ETA ${eta.toFixed(0)} min`);
  console.log(`   ${rec.scenarios.join(' | ')}`);
}

// ------------------------------------------------------------------ validation
const trained = toBrain(mean);
console.log(`\ntrained: ${fmtBrain(trained)}`);
console.log(`validating on ${VALID} held-out scenarios (trained vs ${PROFILE ? 'starting' : 'hand-tuned'} brain, same opponent, same seed)…`);
const vscen = scenarios(VALID, [DEFAULT_BRAIN], 1000, PROFILE ? mulberry32(SEED ^ 0x9e3779b9) : rng);
const { margins: vm, detail } = await evaluate(pool, [trained, baseline], vscen);
matches += 2 * VALID;
const gains = vm[0].map((m, j) => m - vm[1][j]);
const fouls = (d) => d.reduce((s, r) => s + r.a.foulPtsGiven, 0);
const byStrat = {};
vscen.forEach((s, j) => { (byStrat[s.opponent ?? (s.slots ? `${s.teams}v${s.teams}` : s.a.strategy)] ??= []).push(gains[j]); });
const validation = {
  scenarios: VALID,
  avgGain: Math.round(avg(gains)),
  better: gains.filter((x) => x > 0).length,
  worse: gains.filter((x) => x < 0).length,
  byStrategy: Object.fromEntries(Object.entries(byStrat).map(([k, v]) => [k, Math.round(avg(v))])),
  trainedFoulPts: fouls(detail[0]),
  handTunedFoulPts: fouls(detail[1]),
};
if (PROFILE) {
  validation.trainedScore = +avg(detail[0].map((r) => r.a.total)).toFixed(1);
  validation.baselineScore = +avg(detail[1].map((r) => r.a.total)).toFixed(1);
  validation.trainedWins = vm[0].filter((v) => v > 0).length;
  validation.baselineWins = vm[1].filter((v) => v > 0).length;
  validation.pairs = vscen.map((s, j) => ({
    seed: s.seed, opponent: s.opponent, alliance: s.allianceA, slots: s.slots,
    trained: detail[0][j], baseline: detail[1][j],
  }));
  console.log(`Held-out score ${validation.baselineScore} -> ${validation.trainedScore}, wins ${validation.baselineWins}/${VALID} -> ${validation.trainedWins}/${VALID}`);
}
const objectiveGain = SCORE_WEIGHT ? avg(detail[0].map(objective)) - avg(detail[1].map(objective)) : validation.avgGain;
if (SCORE_WEIGHT) {
  validation.baselineTeleopFuel = +avg(detail[1].map(teleopFuel)).toFixed(1);
  validation.trainedTeleopFuel = +avg(detail[0].map(teleopFuel)).toFixed(1);
  validation.objectiveGain = +objectiveGain.toFixed(1);
  console.log(`Held-out TELEOP FUEL ${validation.baselineTeleopFuel} -> ${validation.trainedTeleopFuel}, objective change ${validation.objectiveGain}`);
}
console.log(`average gain over the ${PROFILE ? 'starting' : 'hand-tuned'} brain: ${validation.avgGain > 0 ? '+' : ''}${validation.avgGain} points per match (better in ${validation.better}/${VALID}, worse in ${validation.worse})`);
console.log(`by strategy: ${JSON.stringify(validation.byStrategy)} · foul points given: trained ${validation.trainedFoulPts}, hand-tuned ${validation.handTunedFoulPts}`);
pool?.close();

// ------------------------------------------------------------------ save
const minutes = Math.round((performance.now() - t0) / 60000);
const info = { source: 'tools/train.mjs self-play', teams: TEAMS, from: FROM || (RESUME ? 'shipped trained brain' : 'hand-tuned brain'), date: new Date().toISOString().slice(0, 10), generations: history.length, population: POP, scenariosPerGen: SCEN, matches, minutes, seed: SEED, resumed: RESUME, validation };
if (PROFILE) Object.assign(info, { profile: PROFILE, robots: PROFILE_ROBOTS });
if (SCORE_WEIGHT) info.scoreWeight = SCORE_WEIGHT;
if (NO_SAVE || QUICK) {
  console.log(`\n(not saved: ${QUICK ? '--quick' : '--no-save'}) ${matches} matches in ${minutes} min`);
} else if (OUT) {
  // (always written, so a pipeline doesn't evolve it again: the hand-tuned brain if the evolved one
  // didn't beat it on validation, or what was there before)
  const old = existsSync(OUT) ? JSON.parse(readFileSync(OUT, 'utf8')) : {};
  const better = objectiveGain > 0 || flag('force');
  const brain = better ? trained : old.brain || baseline;
  writeResult(OUT, { brain, evolved: better || !!old.evolved, info, history: [...(old.history || []), { ...info, history, trained }] });
  console.log(better ? `\nSaved the evolved brain to ${OUT} (${matches} matches in ${minutes} min)`
    : `\nThe evolved brain did not beat the ${PROFILE ? 'starting' : 'hand-tuned'} one on validation: ${OUT} keeps ${old.brain ? 'the brain it had' : 'the baseline brain'}.`);
} else if (objectiveGain <= 0 && !flag('force')) {
  console.log(`\nNot saved: the trained brain did not beat the hand-tuned one on validation (use --force to save anyway).`);
} else {
  writeFileSync(new URL('../js/trainedBrain.js', import.meta.url), brainFileText(trained, info));
  const logUrl = new URL('./training-log.json', import.meta.url);
  const log = existsSync(logUrl) ? JSON.parse(readFileSync(logUrl, 'utf8')) : [];
  log.push({ ...info, history, trained });
  writeFileSync(logUrl, JSON.stringify(log, null, 1) + '\n');
  console.log(`\nSaved js/trainedBrain.js and tools/training-log.json (${matches} matches in ${minutes} min)`);
}

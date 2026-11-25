// Compare NN checkpoints, AUTO routines, or TELEOP controllers in paired full-physics matches.
import fs from 'node:fs';
import { createHash } from 'node:crypto';
import { dirname } from 'node:path';
import { parseArgs } from 'node:util';
import { isMainThread, parentPort, Worker, workerData } from 'node:worker_threads';
import { runGame, mulberry32 } from '../headless.mjs';
import { START_ORDER } from '../../js/auto.js';
import { BLUE, RED, other } from '../../js/constants.js';
import { Policy } from '../../js/nn/policy.js';
import { ROBOT_ORDER } from '../../js/robotConfigs.js';
import { SCORER_VARIANTS } from '../../js/opponent.js';
import { parseBrainText } from '../../js/brainFile.js';

const DEFAULT_TEAM_SIZES = [1, 3];
const TEAM_SIZES = [1, 2, 3];
const OPPONENTS = ['scorer', 'defense', 'hybrid'];
const TELEOP = ['nn', ...OPPONENTS, ...Object.keys(SCORER_VARIANTS)];
const AUTO = ['nn', 'best'];
const POLICY_A = 'runs/desktop-gpu-v2/policy/current.json';
const POLICY_B = 'runs/desktop-from-ai-v1/policy/current.json';
const DEFAULT_ROBOTS = '4414,4946,2910';
const DEFAULT_SEED = 7201;

function selection(value, allowed, name) {
  const items = [...new Set(value.split(',').map((item) => item.trim()))];
  if (items.some((item) => !allowed.includes(item))) {
    throw new Error(`--${name} accepts a comma-separated list of ${allowed.join(', ')}`);
  }
  return items;
}

function integer(value, name, min, max = Number.MAX_SAFE_INTEGER) {
  const n = Number(value);
  if (!/^\d+$/.test(value) || !Number.isSafeInteger(n) || n < min || n > max) {
    throw new Error(`--${name} must be an integer between ${min} and ${max}`);
  }
  return n;
}

function loadPolicy(path) {
  try {
    const bytes = fs.readFileSync(path);
    const checkpoint = JSON.parse(bytes.toString('utf8'));
    const { info, version } = new Policy(checkpoint);
    return {
      checkpoint,
      identity: {
        path, run: info.run ?? null, version,
        sha256: createHash('sha256').update(bytes).digest('hex'),
      },
    };
  } catch (error) {
    throw new Error(`Cannot load policy ${path}: ${error.message}`, { cause: error });
  }
}

function loadBrain(path) {
  if (!path) return null;
  const bytes = fs.readFileSync(path);
  const values = parseBrainText(bytes.toString('utf8'));
  if (!values) throw new Error(`Cannot load strategy values from ${path}`);
  return { values, identity: { path, sha256: createHash('sha256').update(bytes).digest('hex') } };
}

function scenarioFor(round, teams, opp, robots, baseSeed) {
  const teamIndex = teams === 2 ? 2 : DEFAULT_TEAM_SIZES.indexOf(teams);
  const oppIndex = OPPONENTS.indexOf(opp);
  // Keep each scenario's seed and lineup stable when running a subset.
  // Reserve a separate seed range for 2v2 so earlier 1v1 and 3v3 benchmarks stay reproducible.
  const sequence = teams === 2 ? 0x80000000 + round * OPPONENTS.length
    : (round * DEFAULT_TEAM_SIZES.length + teamIndex) * OPPONENTS.length;
  const seed = (baseSeed + sequence + oppIndex) >>> 0;
  const alliance = (baseSeed + round + teamIndex + oppIndex) % 2 === 0 ? BLUE : RED;
  const roster = Array.from({ length: teams }, (_, i) => robots[(round + oppIndex + i) % robots.length]);
  const random = mulberry32(seed);
  const slots = [BLUE, RED].flatMap((side) => {
    const starts = [...START_ORDER];
    const driver = side === alliance ? 'nn' : opp;
    const auto = driver === 'nn' ? 'none' : 'best';
    return Array.from({ length: 3 }, (_, i) => {
      if (i >= teams) return { driver: 'empty' };
      const [start] = starts.splice(Math.floor(random() * starts.length), 1);
      return { robot: roster[i], driver, auto, start, skill: 'champs' };
    });
  });
  return { round: round + 1, teams, opp, seed, alliance, slots };
}

async function play({ alliance, slots, seed }, policy, auto, teleop, override) {
  // Use explicit slots for both team sizes so every robot has a recorded start and model.
  const roles = teleop.split(',');
  const lineup = auto === 'nn' && teleop === 'nn' ? slots : slots.map((slot, index) => {
    if (slot.driver !== 'nn') return slot;
    const role = roles[index % 3] ?? roles[0];
    const variant = SCORER_VARIANTS[role];
    const driver = variant ? 'scorer' : role;
    const brain = variant || override ? { ...slot.brain, ...override, ...variant } : slot.brain;
    if (auto === 'best') return { ...slot, auto, driver, brain, scriptedAuto: driver === 'nn' };
    return driver === 'nn' ? slot : { ...slot, teleop: driver, brain };
  });
  const game = await runGame({ matchMode: '3v3', alliance, slots: lineup, slotPolicy: policy }, { seed });
  const nn = game[alliance].total;
  const them = game[other(alliance)].total;
  return { nn, them, margin: nn - them, result: nn > them ? 'win' : nn < them ? 'loss' : 'tie', ...game };
}

function playInWorker(scenario, checkpoint, auto, teleop, override) {
  // Cold and warm game setup consume different numbers of random draws from the
  // seeded stream. A fresh worker gives both policies the same initial caches.
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL(import.meta.url), { workerData: { scenario, checkpoint, auto, teleop, override } });
    let result;
    worker.once('message', (value) => { result = value; });
    worker.once('error', reject);
    worker.once('exit', (code) => {
      if (code === 0 && result) resolve(result);
      else reject(new Error(`Match at seed ${scenario.seed} exited without a result (code ${code})`));
    });
  });
}

function summarize(pairs, tactical) {
  const mean = (value) => Number((pairs.reduce((sum, pair) => sum + value(pair), 0) / pairs.length).toFixed(1));
  const wins = (key) => pairs.filter((pair) => pair[key].result === 'win').length;
  const result = {
    Pairs: pairs.length,
    'Avg A pts': mean(({ a }) => a.nn),
    'Avg B pts': mean(({ b }) => b.nn),
    'B-A pts': mean(({ a, b }) => b.nn - a.nn),
    'B-A margin': mean(({ a, b }) => b.margin - a.margin),
    'Wins A/B': `${wins('a')}/${wins('b')}`,
  };
  if (tactical) {
    const teleopFuel = (side) => side.fuel - side.autoFuel;
    const pickups = (game, alliance) => game.robots.reduce((n, robot) => n + (robot.alliance === alliance ? robot.intaked : 0), 0);
    result['B-A opp pts'] = mean(({ a, b }) => b.them - a.them);
    result['B-A TELEOP FUEL'] = mean(({ a, b, alliance }) => teleopFuel(b[alliance]) - teleopFuel(a[alliance]));
    result['B-A pickups'] = mean(({ a, b, alliance }) => pickups(b, alliance) - pickups(a, alliance));
    if (pairs[0].auto.a !== pairs[0].auto.b) {
      result['B-A AUTO FUEL'] = mean(({ a, b, alliance }) => b[alliance].autoFuel - a[alliance].autoFuel);
    }
  }
  if (pairs.some(({ teams }) => teams > 1)) {
    const passFuel = (arm) => mean((pair) => pair[arm].robots.reduce((n, r) => n + (r.alliance === pair.alliance ? r.assistedFuel : 0), 0));
    result['Pass FUEL A/B'] = `${passFuel('a')}/${passFuel('b')}`;
  }
  return result;
}

async function main() {
  const { values } = parseArgs({
    options: {
      help: { type: 'boolean', short: 'h' },
      'policy-a': { type: 'string', default: POLICY_A },
      'policy-b': { type: 'string' },
      'brain-a': { type: 'string' },
      'brain-b': { type: 'string' },
      'auto-a': { type: 'string', default: 'nn' },
      'auto-b': { type: 'string', default: 'nn' },
      'teleop-a': { type: 'string', default: 'nn' },
      'teleop-b': { type: 'string', default: 'nn' },
      rounds: { type: 'string', default: '1' },
      robots: { type: 'string', default: DEFAULT_ROBOTS },
      teams: { type: 'string', default: DEFAULT_TEAM_SIZES.join(',') },
      opponents: { type: 'string', default: OPPONENTS.join(',') },
      seed: { type: 'string', default: String(DEFAULT_SEED) },
      out: { type: 'string' },
    },
  });
  if (values.help) {
    console.log(`node --import ./tools/node-env.mjs tools/nn/eval-paired.mjs [options]
  --policy-a PATH    First policy JSON (default: ${POLICY_A})
  --policy-b PATH    Second policy JSON (defaults to policy A in a tactical comparison, ${POLICY_B} otherwise)
  --brain-a PATH     Override scripted TELEOP strategy values for A
  --brain-b PATH     Override scripted TELEOP strategy values for B
  --auto-a MODE     AUTO routine for A: ${AUTO.join(', ')} (default: nn)
  --auto-b MODE     AUTO routine for B: ${AUTO.join(', ')} (default: nn)
                     best uses the chassis's built-in routine and can choose a different start
  --teleop-a MODES   TELEOP controller for A: ${TELEOP.join(', ')} (default: nn)
  --teleop-b MODES   TELEOP controller for B (default: nn)
                     route uses Scorer with route-aware FUEL selection
                     recover uses Scorer with wall-stall recovery
                     pass aims at teammates and recover-pass also uses wall recovery
                     assign one mode per robot with --teams 2 --teleop-b route,hybrid
  --rounds N         Pairs per team size and opponent (default: 1)
  --robots LIST      Comma-separated robot pool or all (default: ${DEFAULT_ROBOTS})
  --teams LIST       Team sizes from 1,2,3 (default: ${DEFAULT_TEAM_SIZES.join(',')})
  --opponents LIST   Champs strategies (default: ${OPPONENTS.join(',')})
  --seed N           Base seed (default: ${DEFAULT_SEED})
  --out PATH         New JSONL file (default: runs/paired-compare-<timestamp>.jsonl)`);
    return;
  }

  const rounds = integer(values.rounds, 'rounds', 1);
  const baseSeed = integer(values.seed, 'seed', 0, 0xffffffff);
  const robots = values.robots === 'all' ? ROBOT_ORDER : selection(values.robots, ROBOT_ORDER, 'robots');
  const sizes = selection(values.teams, TEAM_SIZES.map(String), 'teams').map(Number);
  const opponents = selection(values.opponents, OPPONENTS, 'opponents');
  const auto = { a: values['auto-a'], b: values['auto-b'] };
  if (!AUTO.includes(auto.a) || !AUTO.includes(auto.b)) throw new Error(`--auto-a and --auto-b accept ${AUTO.join(', ')}`);
  const teleop = { a: values['teleop-a'], b: values['teleop-b'] };
  for (const [side, value] of Object.entries(teleop)) {
    const roles = value.split(',').map((role) => role.trim());
    if (roles.some((role) => !TELEOP.includes(role))) {
      throw new Error(`--teleop-${side} accepts ${TELEOP.join(', ')}`);
    }
    if (roles.length > 1 && (sizes.length !== 1 || sizes[0] !== roles.length)) {
      throw new Error(`Use a single team size matching the number of --teleop-${side} roles`);
    }
    teleop[side] = roles.join(',');
  }
  const tactical = auto.a !== 'nn' || auto.b !== 'nn' || teleop.a !== 'nn' || teleop.b !== 'nn';
  const overrides = { a: loadBrain(values['brain-a']), b: loadBrain(values['brain-b']) };
  const brains = { a: overrides.a?.identity ?? null, b: overrides.b?.identity ?? null };
  const needsPolicy = (side) => auto[side] === 'nn' || teleop[side].split(',').includes('nn');
  const pathA = values['policy-a'];
  const pathB = values['policy-b'] ?? (tactical ? pathA : POLICY_B);
  const a = needsPolicy('a') ? loadPolicy(pathA) : null;
  const b = needsPolicy('b') ? (a && pathB === pathA ? a : loadPolicy(pathB)) : null;
  const policies = { a: a?.identity ?? null, b: b?.identity ?? null };
  const out = values.out ?? `runs/paired-compare-${Date.now()}.jsonl`;
  fs.mkdirSync(dirname(out), { recursive: true });
  const file = fs.openSync(out, 'wx');
  const pairs = [];
  const total = rounds * sizes.length * opponents.length;
  try {
    for (const side of ['a', 'b']) {
      const policy = policies[side]?.path ?? 'Scripted';
      console.log(`${side.toUpperCase()}: ${policy} (AUTO: ${auto[side]}, TELEOP: ${teleop[side]})`);
      if (brains[side]) console.log(`   strategy values from ${brains[side].path}`);
    }
    console.log(`Writing ${total} pairs to ${out}`);
    for (let round = 0; round < rounds; round++) {
      for (const teams of sizes) {
        for (const opp of opponents) {
          const scenario = scenarioFor(round, teams, opp, robots, baseSeed);
          console.log(`[${pairs.length + 1}/${total}] ${teams}v${teams} ${opp}, seed ${scenario.seed}`);
          const [first, second] = await Promise.all([
            playInWorker(scenario, a?.checkpoint, auto.a, teleop.a, overrides.a?.values),
            playInWorker(scenario, b?.checkpoint, auto.b, teleop.b, overrides.b?.values),
          ]);
          const pair = { ...scenario, policies, auto, teleop, a: first, b: second };
          if (brains.a || brains.b) pair.brains = brains;
          fs.appendFileSync(file, JSON.stringify(pair) + '\n');
          pairs.push(pair);
        }
      }
    }
  } finally {
    fs.closeSync(file);
  }
  const breakdown = sizes.flatMap((teams) => opponents.map((opp) => [
    `${teams}v${teams} ${opp}`,
    summarize(pairs.filter((pair) => pair.teams === teams && pair.opp === opp), tactical),
  ]));
  console.table(Object.fromEntries([...breakdown, ['ALL', summarize(pairs, tactical)]]));
}

if (isMainThread) {
  try {
    await main();
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
} else {
  const { scenario, checkpoint, auto, teleop, override } = workerData;
  parentPort.postMessage(await play(scenario, checkpoint ? new Policy(checkpoint) : null, auto, teleop, override));
}

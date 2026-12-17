import assert from 'node:assert/strict';
import { test } from 'node:test';
import { HALF_L, HALF_W } from '../../js/constants.js';
import { NavGrid } from '../../js/nav.js';
import { mulberry32 } from '../headless.mjs';
import { HEADINGS, SPEEDS } from './frsim-driver.mjs';
import { FuelWorld, stagedFuel } from './frsim-fuel-world.mjs';
import { LateShift, practiceField, SeekTurns, startMoment, takeMoment } from './frsim-practice.mjs';

const rows = stagedFuel().slice(0, -48);

test('a practice field holds the same FUEL in other places, none inside a structure or another FUEL', () => {
  const carpet = new NavGrid(.12), starts = new Set(), spreads = [];
  for (let seed = 1; seed <= 40; seed++) {
    const field = practiceField(mulberry32(seed), 392, rows);
    assert.ok(field.points.length >= 380 && field.points.length <= 392, `${field.points.length} FUEL`);
    assert.ok(field.points.every(([x, z]) => Math.abs(x) < HALF_L && Math.abs(z) < HALF_W && carpet.free(x, z)));
    const cells = new Set(field.points.map(([x, z]) => `${x.toFixed(2)},${z.toFixed(2)}`));
    assert.equal(cells.size, field.points.length, 'no two FUEL in one place');
    assert.ok(field.points.every(([x, z]) => Math.hypot(x - field.start[0], z - field.start[1]) > .6), 'none under the robot');
    starts.add(`${field.start[0]},${Math.sign(Math.round(field.start[1]))}`);
    spreads.push(field.points.filter(([x]) => Math.abs(x) > 1).length);
  }
  assert.ok(starts.size >= 4, 'it starts all along the line');
  assert.ok(Math.min(...spreads) < 150 && Math.max(...spreads) > 240, `from mostly the real rows to mostly piles elsewhere (${Math.min(...spreads)}-${Math.max(...spreads)})`);
  assert.deepEqual(practiceField(mulberry32(5), 392, rows), practiceField(mulberry32(5), 392, rows), 'one seed, one field');
});

test('a turn at a pile drives intake first to dense FUEL and then hands back', () => {
  const world = new FuelWorld();
  const pile = Array.from({ length: 40 }, (_, k) => [1 + (k % 8) * .1, -2 + Math.floor(k / 8) * .1]);
  world.restage(pile);
  assert.ok(Math.abs(world.total() - 40) < 1e-3, 'the world model starts from the practice layout');
  const seek = new SeekTurns(mulberry32(3), .001);
  const at = (x, z, now, fill = 0) => seek.choose(world, { x, z, yaw: 0, fill, t: now, now }, 4.3);
  at(-1, -2, 10);
  const go = at(-1, -2, 10.17);
  assert.ok(SPEEDS[go[0]] > .7 && Math.abs(SPEEDS[go[1]]) < .3, 'straight at it');
  assert.ok(Math.min(go[2], HEADINGS - go[2]) <= 2, 'facing it');
  assert.equal(at(-1, -2, 10.34, .97), null, 'not with a full hopper');
  const rare = new SeekTurns(mulberry32(4), 14);
  let frames = 0;
  for (let k = 0; k < 6 * 160 * 20; k++) if (rare.choose(world, { x: -1, z: -2, yaw: 0, fill: 0, t: 10 + k / 6, now: k / 6 }, 4.3)) frames++;
  const perMatch = rare.turns / 20;
  assert.ok(perMatch > 5 && perMatch < 14, `${perMatch} turns a match`);
  assert.ok(frames / rare.turns / 6 > 2 && frames / rare.turns / 6 < 5.2, 'each lasts 2-5 s');
});

test('a match can start from a saved moment, with its FUEL, hopper and clock, and end when told', async () => {
  const { runGame } = await import('../headless.mjs');
  const { ROBOTS } = await import('../../js/robotConfigs.js'), { frsim4414 } = await import('./frsim-4414-model.mjs');
  ROBOTS['4414'] = frsim4414(ROBOTS['4414']); // the robot training plays, as FRSim's
  const moment = { t: 57, x: -5.5, z: 1.5, yaw: 3.1, hopper: 60,
    fuel: Array.from({ length: 430 }, (_, k) => [-7.9 + (k % 40) * .17, -3.6 + Math.floor(k / 40) * .5]) };
  let first = null, later = null, again = null;
  await runGame({ alliance: 'blue', robot: '4414', matchMode: 'practice', driver: 'external', auto: 'none', start: 'leftBump',
    playerPose: { x: moment.x, z: moment.z, yaw: moment.yaw }, preload: 8 }, { seed: 1,
    configure(game) { startMoment(game, moment); },
    trace(game, step) {
      if (step === 0) first = { t: game.match.phaseTime + 23, lit: game.match.hubActive('blue'), hopper: game.robot.stored.length };
      if (step === 180) { later = { lit: game.match.hubActive('blue'), hopper: game.robot.stored.length }; again = takeMoment(game); }
      if (step === 181) game.match._go('done');
    } });
  assert.ok(Math.abs(first.t - 57) < .05 && first.lit === false, 'a second before our HUB lights');
  assert.equal(first.hopper, 60);
  assert.ok(later.lit && later.hopper >= 58, 'it lights on time, and the load stays aboard');
  assert.ok(again.fuel.length > 350 && Math.abs(again.t - 58.5) < .1, `and it can be saved again (${again.fuel.length} FUEL at ${again.t})`);
  assert.ok(again.fuel.every(([x, z]) => Math.hypot(x - moment.x, z - moment.z) > .35), 'no FUEL under the robot');
});

test('a moment just after our light went out still has its grace', () => {
  const at = t => {
    const match = { hubActive: side => side === 'red', shiftIndex: () => 1, score: { blue: {} }, lastDeactivate: { blue: -1e9, red: -1e9 } };
    const game = { match, robot: { stored: [], loadFuel() {} }, fuel: { balls: [] } };
    startMoment(game, { t, x: -6, z: 1, yaw: 0, hopper: 0, fuel: [] });
    return +(match.t - match.lastDeactivate.blue).toFixed(2);
  };
  assert.deepEqual([at(33), at(34.5), at(83.2), at(100)], [0, 1.5, .2, 17]);
});

test('AUTO can be played at home as late in shift 2, and only there', () => {
  const asked = [], late = new LateShift({ choose: obs => ({ action: [obs.t, 6, 16, 1] }) }, 15);
  const seen = as => { asked.push(as); return as; };
  assert.deepEqual(late.choose(null, { x: -6, t: 8, seen }), [66, 6, 16], 'the driver\'s own choice for then; firing stays its own for now');
  assert.deepEqual(asked, [{ phase: 'shift2', t: 66 }]);
  for (const [x, t] of [[-6, 4], [-6, 15], [-3, 8], [-6, NaN]]) assert.equal(late.choose(null, { x, t, seen }), null);
});

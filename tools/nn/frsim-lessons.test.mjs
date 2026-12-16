import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { test } from 'node:test';
import { DRIVER_OBS_DIM, HEADS, SPEEDS } from './frsim-driver.mjs';
import { lessons } from './frsim-lessons.mjs';

const replay = new URL('../../expert-replays/rebuilt-2026-11-05-0908-4414.frcreplay', import.meta.url);

test('a replay becomes steps the driver could have taken, with what came of them', { skip: !existsSync(replay) && 'no replay here' }, () => {
  const { final, cut, steps } = lessons(readFileSync(replay));
  assert.ok(final > 1200 && cut === false);
  assert.ok(steps.length > 900 && steps.length < 1000, `six a second (${steps.length})`);
  assert.ok(steps.every(s => s.obs.length === DRIVER_OBS_DIM && s.obs.every(Number.isFinite)));
  assert.ok(steps.every(s => s.action.length === HEADS.length && s.action.every((k, head) => k >= 0 && k < HEADS[head])));
  assert.ok(!JSON.stringify(steps[0]).includes('name'), 'nothing about the player is kept');
  // Played as commands, the actions retrace the player's path.
  const off = steps.slice(0, -2).map((s, k) => {
    const from = steps[k + 1].sim, to = steps[k + 2].sim;
    return Math.hypot(from.x + SPEEDS[s.action[0]] * 4.3 / 6 - to.x, from.z + SPEEDS[s.action[1]] * 4.3 / 6 - to.z);
  }).sort((a, b) => a - b);
  assert.ok(off[Math.floor(off.length / 2)] < .08, `${off[Math.floor(off.length / 2)]} m a step`);
  const lit = steps.find(s => s.match_t >= 58);
  assert.ok(lit.sim.home > 200 && lit.sim.hopper > 60, 'the stock waiting as shift 2 lights');
});

test('only the opening is also taught from the other TRENCH', { skip: !existsSync(replay) && 'no replay here' }, () => {
  const buffer = readFileSync(replay), whole = lessons(buffer), mirrored = lessons(buffer, { mirror: true });
  assert.ok(mirrored.cut && mirrored.steps.every(s => s.match_t < 20));
  assert.equal(mirrored.steps[0].sim.z, -whole.steps[0].sim.z);
  assert.equal(mirrored.steps[0].sim.x, whole.steps[0].sim.x);
  const k = mirrored.steps.findIndex((s, i) => whole.steps[i].action[1] !== 6);
  assert.equal(mirrored.steps[k].action[1], 12 - whole.steps[k].action[1], 'left is right');
});

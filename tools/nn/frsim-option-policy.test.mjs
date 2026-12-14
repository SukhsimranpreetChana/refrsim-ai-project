import assert from 'node:assert/strict';
import test from 'node:test';
import { OBS_DIM, OPTIONS, OptionPolicy, optionObservation, ROUTE_OBS_DIM, ROUTE_OPTIONS, routeObservation }
  from './frsim-option-policy.mjs';

const zeros = n => Array(n).fill(0);
const net = bias => ({ obs_dim: OBS_DIM, options: [...OPTIONS], hidden: [{ w: [zeros(OBS_DIM), zeros(OBS_DIM)], b: [0, 0] }],
  policy: { w: OPTIONS.map(() => [0, 0]), b: bias }, value: { w: [[0, 0]], b: [1.5] } });

test('the option observation has a fixed size and stays bounded', () => {
  const obs = optionObservation({ phase: 'shift2', active: true, off: false, inside: true, reserving: false, dry: false,
    left: 400, clock: 70, x: -6, z: 1, yaw: 3, fill: .4, load: 40, empty: false, full: false, homeFuel: 900,
    fieldFuel: 10, wallFuel: 3, local: null, field: null, eta: 0, rate: 4, job: 'local', sinceScore: 1 });
  assert.equal(obs.length, OBS_DIM);
  assert.ok(obs.every(v => Number.isFinite(v) && Math.abs(v) <= 3));
});

test('the policy picks its most likely valid choice greedily and never an invalid one', () => {
  const policy = new OptionPolicy(net([3, 0, 0, 5, 0, 0, 0, 0]));
  const all = OPTIONS.map(() => true);
  assert.equal(policy.choose(zeros(OBS_DIM), all).action, 3);
  const noTrip = all.map((v, i) => i !== 3);
  const pick = policy.choose(zeros(OBS_DIM), noTrip);
  assert.equal(pick.action, 0);
  assert.equal(pick.value, 1.5);
  const exploring = new OptionPolicy(net(zeros(OPTIONS.length)), { explore: true, random: () => .999 });
  assert.equal(exploring.choose(zeros(OBS_DIM), noTrip).action, OPTIONS.length - 1);
});

test('a policy trained for other options is refused', () => {
  assert.throws(() => new OptionPolicy({ ...net(zeros(6)), options: ['ai'] }), /different observations or options/);
});

test('with the route as the base, the policy chooses between the route and the AI', () => {
  const obs = routeObservation({ phase: 'auto', active: true, inside: false, left: 12, clock: 8, x: -1, z: -3, yaw: .2,
    fill: .9, empty: false, homeFuel: 24, fieldFuel: 300, wallFuel: 24, gap: 9, targetX: -5, targetZ: 1, rate: 0,
    sinceScore: 40, previous: 'ai' });
  assert.equal(obs.length, ROUTE_OBS_DIM);
  assert.ok(obs.every(v => Number.isFinite(v) && Math.abs(v) <= 3));
  const routeNet = { obs_dim: ROUTE_OBS_DIM, options: [...ROUTE_OPTIONS],
    hidden: [{ w: [zeros(ROUTE_OBS_DIM), zeros(ROUTE_OBS_DIM)], b: [0, 0] }],
    policy: { w: [[0, 0], [0, 0]], b: [2, 0] }, value: { w: [[0, 0]], b: [0] } };
  const policy = new OptionPolicy(routeNet, { options: ROUTE_OPTIONS, obsDim: ROUTE_OBS_DIM });
  assert.equal(ROUTE_OPTIONS[policy.choose(obs, [true, true]).action], 'route');
  assert.throws(() => new OptionPolicy(routeNet), /different observations or options/);
});

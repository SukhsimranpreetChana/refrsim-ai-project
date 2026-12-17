import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createWorld } from '../headless.mjs';
import { BLUE } from '../../js/constants.js';
import { Match } from '../../js/match.js';
import { Robot } from '../../js/robot.js';
import { ROBOTS } from '../../js/robotConfigs.js';
import { fireShare, FRSIM_4414, frsim4414, FrsimAim, FrsimHub } from './frsim-4414-model.mjs';

test('the FRSim 4414 swaps the physical mechanisms for FRSim rate and capacity, leaving the game config alone', () => {
  const real = ROBOTS['4414'];
  const cfg = frsim4414(real);
  assert.equal(cfg.physical, undefined);
  assert.equal(cfg.storage.capacity, 115);
  assert.equal(cfg.shooter.bps, 14);
  assert.equal(cfg.shooter.type, real.shooter.type);
  assert.equal(cfg.drive.maxSpeed, 4.3, 'FRSim\'s top speed, measured');
  assert.ok(real.drive.maxSpeed < 3.6, 'the game\'s own 4414 keeps its gearing');
  assert.equal(real.drive.brake, undefined);
  assert.equal(real.physical, '4414');
  assert.equal(real.storage.capacity, 88);
  assert.deepEqual(cfg.intake, { ...real.intake, zone: { ahead: .71, side: .52, height: .21, rate: 60 } }, 'FRSim\'s intake box, measured');
  assert.equal(real.intake.zone, undefined);
  const squeezed = frsim4414(real, { ...FRSIM_4414, intake: { squeeze: 1.5 } });
  assert.equal(squeezed.intake.squeeze, 1.5);
  assert.equal(squeezed.intake.width, real.intake.width);
  assert.equal(real.intake.squeeze, undefined);
});

test('FRSim\'s HUB counts a FUEL 2.5 s after it left the robot, and a fast robot misses some', () => {
  const counted = [], hub = new FrsimHub((alliance, ball, t) => counted.push(t), () => .5);
  hub.enter(BLUE, { launch: { by: 'robot', t: 10 } }, 11.3);
  hub.step(12.4);
  assert.deepEqual(counted, []);
  hub.step(12.5);
  assert.deepEqual(counted, [12.5]);
  hub.step(13);
  assert.equal(counted.length, 1, 'once');
  let missed = 0;
  const draws = new FrsimHub(() => {}, Math.random);
  for (let k = 0; k < 4000; k++) draws.enter(BLUE, { launch: { by: 'robot', t: 0 } }, 1.3, 1.6);
  missed = 4000 - draws.inside.length;
  assert.ok(missed > 320 && missed < 560, `about a tenth at 1.6 m/s: ${missed}`);
});

test('FRSim\'s 4414 fires more slowly while its velocity changes, and at once again when it is steady', () => {
  assert.equal(fireShare(2), 1);
  assert.ok(Math.abs(14 * fireShare(5.5) - 11.3) < .1);
  assert.ok(Math.abs(14 * fireShare(8.5) - 7.5) < .1 && fireShare(50) === .08);
  assert.ok(fireShare(8.5, true) > fireShare(8.5), 'a pass needs less aiming');
  const robot = { vel: { x: 0, z: 0 }, cfg: { shooter: { bps: 14 } }, inAllianceZone: () => true }, aim = new FrsimAim(1 / 60);
  for (let k = 0; k < 12; k++) { robot.vel.x += .15; aim.step(robot); }
  assert.ok(robot.cfg.shooter.bps < 8, '9 m/s2');
  for (let k = 0; k < 12; k++) aim.step(robot);
  assert.equal(robot.cfg.shooter.bps, 14);
  assert.equal(robot.nextPeriod, 1 / 14, 'the next shot does not wait out the slow gap');
  assert.throws(() => new FrsimAim(1 / 60, { loss: 0 }), /Unknown setting loss/);
  const off = new FrsimAim(1 / 60, { share: [[0, 1]] });
  for (let k = 0; k < 12; k++) { robot.vel.x += .15; off.step(robot); }
  assert.equal(robot.cfg.shooter.bps, 14, 'switched off');
  assert.ok(robot.cfg.shooter.turretRate > 1e4, 'the turret\'s own lag is in the rule already');
});

test('the FRSim 4414 holds 115 FUEL with its hopper out', async () => {
  const world = await createWorld();
  try {
    const { physics, scene, field, fuel } = world;
    const match = new Match({ playerAlliance: BLUE, onEvent: () => {} });
    fuel.match = match;
    const robot = new Robot({ cfg: frsim4414(ROBOTS['4414']), alliance: BLUE, physics, scene, field, fuel, match,
      climber: null });
    assert.equal(robot.phys, null);
    assert.equal(robot.maxCapacity(), FRSIM_4414.capacity);
  } finally {
    world.physics.world.free();
  }
});

test('the benchmark 4414 takes any FUEL inside FRSim\'s intake box and none outside it', async () => {
  const { runGame } = await import('../headless.mjs');
  const { startMoment } = await import('./frsim-practice.mjs');
  const real = ROBOTS['4414'];
  ROBOTS['4414'] = frsim4414(real);
  try {
    const { zone } = ROBOTS['4414'].intake, x = -1, z = 0;
    // Facing +x: one FUEL in each front corner of the box, one just past the front, one just past the side, one behind.
    const inside = [[x + zone.ahead - .03, z + zone.side - .03], [x + zone.ahead - .03, z - zone.side + .03]];
    const outside = [[x + zone.ahead + .06, z], [x + .6, z + zone.side + .06], [x - .75, z]];
    let first = null, taken = null;
    await runGame({ alliance: 'blue', robot: '4414', matchMode: 'practice', driver: 'external', auto: 'none', start: 'leftBump',
      playerPose: { x, z, yaw: 0 }, preload: 0 }, { seed: 1,
      configure(game) {
        // (startMoment keeps FUEL off the robot's own spot, so these are placed by hand.)
        startMoment(game, { t: 60, x, z, yaw: 0, hopper: 0, fuel: Array.from({ length: 470 }, (_, k) => [4.5 + (k % 20) * .17, -3.6 + Math.floor(k / 20) * .3]) });
        const spare = game.fuel.balls.filter(b => b.state === 'field').slice(-5);
        [...inside, ...outside].forEach(([fx, fz], k) => game.fuel._place(spare[k], fx, .077, fz));
        game.robot.cmd.intake = true;
      },
      trace(game, step) {
        game.robot.cmd.intake = true;
        if (step === 0) first = game.robot.stats.intaked;
        if (step === 12) { taken = game.robot.stats.intaked; game.match._go('done'); }
      } });
    assert.ok(first >= 0 && first <= 1, 'at most one a tick');
    assert.equal(taken, 2, 'both corners, nothing else');
  } finally {
    ROBOTS['4414'] = real;
  }
});

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createWorld } from '../headless.mjs';
import { BLUE } from '../../js/constants.js';
import { Match } from '../../js/match.js';
import { Robot } from '../../js/robot.js';
import { ROBOTS } from '../../js/robotConfigs.js';
import { FRSIM_4414, frsim4414 } from './frsim-4414-model.mjs';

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

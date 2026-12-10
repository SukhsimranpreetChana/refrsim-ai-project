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
  assert.equal(cfg.drive, real.drive);
  assert.equal(real.physical, '4414');
  assert.equal(real.storage.capacity, 88);
  assert.deepEqual(cfg.intake, real.intake, 'the intake is the game\'s unless overridden');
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

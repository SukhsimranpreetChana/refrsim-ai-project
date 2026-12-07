import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createWorld } from '../headless.mjs';
import { BLUE, PHYSICS_DT, TIMING } from '../../js/constants.js';
import { createGame, stepGame } from '../../js/game.js';

test('a custom practice pose preserves the physical preload through the first AUTO frame', async () => {
  const world = await createWorld();
  try {
    const pose = { x: -3.7415, z: 3.414, yaw: .2803 };
    const game = createGame(world, {
      alliance: BLUE, robot: '4414', matchMode: 'practice', driver: 'external',
      auto: 'none', start: 'rightTrench', preload: 8, playerPose: pose,
    });
    const { robot, match } = game;
    assert.ok(Math.hypot(robot.pos.x - pose.x, robot.pos.z - pose.z) < .001);
    assert.ok(Math.abs(robot.yaw - pose.yaw) < .001);
    const preload = new Set(robot.stored.map(ball => ball.id));
    assert.equal(preload.size, 8);
    const readySteps = Math.ceil(TIMING.preMatch / PHYSICS_DT) + 1;
    for (let step = 0; step < readySteps && match.phase === 'pre'; step++) {
      stepGame(game, world, PHYSICS_DT);
    }
    assert.equal(match.phase, 'auto');
    assert.deepEqual(new Set(robot.stored.map(ball => ball.id)), preload);
  } finally {
    world.physics.world.free();
  }
});

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BLUE, TIMING } from '../../js/constants.js';
import { snapshots } from './frsim-policy.mjs';

function section(recordSize, flags, ...coordinates) {
  const data = Buffer.alloc(2 + recordSize);
  data.writeUInt16LE(1, 0);
  data.writeUInt16LE(flags, 2);
  const relative = recordSize === 9 || recordSize === 7;
  for (const [axis, value] of coordinates.entries()) {
    if (relative) data.writeInt8(value, 4 + axis);
    else data.writeInt16LE(value, 4 + 2 * axis);
  }
  return data;
}

function replay(parts) {
  const poseWords = 320, fuelOffset = 26 + 2 * poseWords;
  const key = Buffer.alloc(fuelOffset + 2 + 4 * 12);
  key.writeUInt16LE(3, 0);
  key.writeUInt16LE(3, 2);
  key.writeUInt16LE(1, 20);
  key.writeUInt16LE(poseWords, 24);
  key.writeInt16LE(32767, 26 + 6 * 2);
  key.writeInt16LE(108, 26 + 14 * 2);
  key.writeUInt16LE(4, fuelOffset);
  for (let id = 0; id < 4; id++) {
    const offset = fuelOffset + 2 + id * 12;
    key.writeUInt16LE(id === 2 ? 0x2002 : id, offset);
    key.writeInt16LE([1400, 640, 0, 1600][id], offset + 2);
    key.writeInt16LE(150, offset + 4);
    key.writeInt16LE(id === 3 ? 200 : 0, offset + 6);
  }
  const delta = Buffer.alloc(22);
  delta.writeUInt16LE(4, 0);
  delta.writeUInt16LE(3, 2);
  delta.writeUInt32LE(2, 4);
  delta.writeUInt16LE(3, 20);
  const runs = Buffer.from([0, 1, 200, 0, 255, 0, 2, 1, 52, 18]);
  const frames = [key, Buffer.concat([delta, runs, ...parts])];
  const buffer = Buffer.concat(frames.flatMap(frame => {
    const length = Buffer.alloc(4);
    length.writeUInt32LE(frame.length);
    return [length, frame];
  }));
  return { buffer, offset: 0, count: 2, fuelCount: 4, roster: [{ team: 4414, alliance: BLUE, partsLen: 0, netLen: 0 }],
    header: { metas: [[0, { phase: 'auto' }], [(TIMING.auto + TIMING.autoGap) * 30, { phase: 'transition' }]] } };
}

test('replay teaching samples robot runs, signed FUEL deltas and mechanism events', () => {
  const parts = [section(12, 0x2000, 200, 280, 0), section(9, 1, 10, -5, 20),
    section(10, 0x1002, 1200, 400, 0), section(7, 3, -20, 10, -35)];
  const [key, delta] = [...snapshots(replay(parts), { step: 1 })];
  assert.equal(key.fuel.balls.length, 3);
  assert.equal(delta.robots[0].pos.x, .1);
  assert.deepEqual(delta.evidence, { pickups: 1, launches: 1, forward: 1, reverse: 0 });
  assert.deepEqual(delta.fuel.balls.map(ball => ball.pos), [
    { x: .325, y: .0725, z: .01 }, { x: .79, y: .08, z: .0825 },
  ]);
  assert.throws(() => [...snapshots(replay(parts.slice(0, -1)), { step: 1 })], /Missing replay FUEL delta count/);
});

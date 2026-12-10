import assert from 'node:assert/strict';
import test from 'node:test';
import { AdaptiveRefill } from './frsim-adaptive-refill.mjs';

const home = (time, fill) => ({ phase: 'endgame', position_x_m: -5.3, position_z_m: 1.5, yaw_rad: Math.PI,
  inside_blue_zone: true, observed_hopper_fill: fill, fuel: [] });

function afterSecondTrip(settings) {
  const refill = new AdaptiveRefill({ leaveFill: .19, ...settings });
  refill.mode = 'second';
  refill.arrival = 150;
  refill.load = 60;
  refill.path = [{ time: 150, x: -5.3, z: 1.5, yaw: Math.PI }];
  return refill;
}

test('endgame_trips goes out again once the last load has had time to be fired', () => {
  const refill = afterSecondTrip({ moreTrips: true, lastTripS: 6.5 });
  // A loaded hopper can read 0 while the camera can't see into it: 60 FUEL take about 5 s to fire.
  refill.pose(home(151, 0), 151, null);
  refill.pose(home(152, 0), 152, null);
  assert.equal(refill.mode, 'second');
  refill.pose(home(155.1, 0), 155.1, null);
  const path = refill.pose(home(155.6, 0), 155.6, null);
  assert.equal(refill.mode, 'outbound');
  assert.ok(path(157.5).x > -2.2, 'out to the neutral zone');
  assert.ok(path(159.5).x < -5.2, 'and home again if it finds no sweep worth taking');
});

test('endgame_trips starts no trip without the time to come home and shoot', () => {
  const late = afterSecondTrip({ moreTrips: true, lastTripS: 6.5 });
  late.pose(home(156.7, 0), 156.7, null);
  late.pose(home(157.3, 0), 157.3, null);
  assert.equal(late.mode, 'second');
  const off = afterSecondTrip({});
  off.pose(home(155.1, 0), 155.1, null);
  off.pose(home(155.6, 0), 155.6, null);
  assert.equal(off.mode, 'second', 'off by default: two trips, as before');
});

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BLUE } from '../../js/constants.js';
import { ROBOTS } from '../../js/robotConfigs.js';
import { FieldDecisions, secondsToLight } from './frsim-decisions.mjs';
import { validateParams } from './frsim-params.mjs';

const robotAt = (x, z, yaw = 0) => ({ pos: { x, z }, yaw, cfg: ROBOTS['4414'], alliance: BLUE });
const camera = { basis: [[0, 0, 1], [0, -1, 0], [1, 0, 0]] };
const frame = (extra = {}) => ({
  capture_s: 0, phase: 'shift3', clock_s: 60, clock_age_s: 0, hub_lights: { blue: false, red: true },
  scores: { blue: 300, red: 0 }, inside_blue_zone: false, position_x_m: 1.5, position_z_m: 1.5,
  yaw_rad: 3.1, yaw_source: 'rear_rail', observed_hopper_fill: .5, hopper_fill: .5, high_hopper_fuel: false,
  velocity_mps: [0, 0], fuel: [], camera, trench_open: false, ...extra,
});
const route = t => ({ t, poseAt: () => ({ x: 2.3, z: -.7, yaw: 0 }) });
const out = { solo_plan: { kind: 'expert_cycle', target: { x: 2.3, z: -.7 } }, executed: { vx: 1, vz: 0, omega: 0 } };

test('seconds to the light come from the match time while the HUB is dark in a shift', () => {
  assert.equal(secondsToLight(frame(), 104), 4);
  assert.equal(secondsToLight(frame({ phase: 'shift1' }), 55.5), 2.5);
  assert.equal(secondsToLight(frame({ hub_lights: { blue: true, red: false } }), 104), null);
  assert.equal(secondsToLight(frame({ phase: 'transition' }), 30), null);
});

test('home by the light: sets off when the way home uses up the dark time', () => {
  const decisions = new FieldDecisions(validateParams({ home_by_light: true }), 4.3);
  // Plenty of dark time left: the route keeps collecting.
  assert.equal(decisions.update(robotAt(1.5, 1.5, 3.1), frame(), [], out, route(96)), null);
  assert.equal(decisions.update(robotAt(1.5, 1.5, 3.1), frame(), [], out, route(101)), null);
  assert.equal(decisions.update(robotAt(1.5, 1.5, 3.1), frame(), [], out, route(104.6)), null);
  // About 2.5 s home over the BUMP plus home_lead_s (0.6 s): time to go.
  const going = decisions.update(robotAt(1.5, 1.5, 3.1), frame(), [], out, route(105.2));
  assert.equal(going?.kind, 'light_return');
  assert.ok(going.command.vx < -1, 'heads for the alliance zone');
  assert.ok(going.command.intake && !going.command.shoot && !going.command.pass, 'keeps the load');
  assert.ok(going.target.x < -4.5 && Math.abs(going.target.z) > 1, 'behind the nearer BUMP');
  assert.equal(decisions.counts.light_returns, 1);

  // Home: the route takes over. Led back out before the light, the robot comes straight home again.
  const { x, z } = going.target;
  const home = frame({ inside_blue_zone: true, position_x_m: x, position_z_m: z });
  assert.equal(decisions.update(robotAt(x, z, 3.1), home, [], out, route(106.5)), null);
  assert.equal(decisions.update(robotAt(-3.6, 1.5, 3.1), frame({ position_x_m: -3.6 }), [], out, route(107))?.kind, 'light_return');

  // Lit: the route and the shooting rules take over again.
  const lit = frame({ inside_blue_zone: true, hub_lights: { blue: true, red: false }, phase: 'shift4' });
  assert.equal(decisions.update(robotAt(x, z, 3.1), lit, [], out, route(108.2)), null);
  assert.equal(decisions.homing, null);
});

test('play_endgame runs field play in the End Game only', () => {
  const decisions = new FieldDecisions(validateParams({ play_endgame: true }), 4.3);
  assert.ok(decisions.play, 'field play is built');
  const shift = frame({ phase: 'shift2', hub_lights: { blue: true, red: false }, inside_blue_zone: true,
    position_x_m: -5.4, position_z_m: 1.5 });
  assert.equal(decisions.play.update(robotAt(-5.4, 1.5), shift, [], 20, out, route(70)), null);
});

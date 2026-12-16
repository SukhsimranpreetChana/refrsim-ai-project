import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BLUE } from '../../js/constants.js';
import { ROBOTS } from '../../js/robotConfigs.js';
import { AutoCycles, DarkHarvest, FieldDecisions, arrivalTime, fireSeconds, routeOutlook } from './frsim-decisions.mjs';
import { FuelWorld } from './frsim-fuel-world.mjs';
import { feedLane } from './frsim-controls.mjs';
import { ExpertCycles } from './frsim-expert-cycles.mjs';
import { intakeReaches } from './frsim-solo-planner.mjs';
import { PARAMS, defaultParams, validateParams } from './frsim-params.mjs';

const robotAt = (x, z, yaw = 0) => ({ pos: { x, z }, yaw, cfg: ROBOTS['4414'], alliance: BLUE });
const camera = { basis: [[0, 0, 1], [0, -1, 0], [1, 0, 0]] };
// FUEL fed into the far corner of the alliance zone, away from where the route is heading.
const cornerPile = Array.from({ length: 16 }, (_, i) => [-7.35 + .14 * (i % 4), -3.0 + .14 * Math.floor(i / 4)]);
const frame = (time, extra = {}) => ({
  capture_s: time, phase: 'shift2', clock_s: 95, clock_age_s: 0, hub_lights: { blue: true, red: false },
  scores: { blue: 300, red: 0 }, inside_blue_zone: true, position_x_m: -6.2, position_z_m: 1.2,
  yaw_rad: 3.1, yaw_source: 'rear_rail', observed_hopper_fill: .3, hopper_fill: .3, high_hopper_fuel: false,
  velocity_mps: [0, 0], fuel: cornerPile, camera, trench_open: false, ...extra,
});
// A route that stays home and drifts along the empty upper side of the zone.
const homeRoute = { t: 70, poseAt: t => ({ x: -6.2 - .05 * (t - 70), z: 1.2 + .1 * (t - 70), yaw: 3.1 }) };
const routeControl = (target, vx = -.2, vz = .4) => ({
  solo_plan: { kind: 'expert_cycle', target }, executed: { vx, vz, omega: 0, intake: true, shoot: true },
});

test('decision settings default to off and declare the switch they need', () => {
  const params = defaultParams();
  assert.equal(params.zone_sweep, false);
  assert.equal(params.full_return, false);
  assert.equal(params.pile_seek, false);
  assert.equal(params.pile_min_fuel, 28);
  assert.equal(params.pile_margin, 17);
  assert.equal(params.field_play, false);
  for (const [name, spec] of Object.entries(PARAMS)) {
    if (name.startsWith('zone_') && name !== 'zone_sweep') assert.equal(spec.requires, 'zone_sweep', name);
    if (spec.requires) assert.ok(PARAMS[spec.requires]?.kind === 'bool', name);
  }
  assert.equal(new ExpertCycles().decisions, null, 'the champion never consults the decisions');
});

test('a zone sweep heads for FUEL the route is not going to cross', () => {
  const decisions = new FieldDecisions(validateParams({ zone_sweep: true }), 4.3);
  // Within reach of the corner pile, with the route drifting away from it toward the other side.
  const awayRoute = { t: 70, poseAt: t => ({ x: -6.2, z: -.9 + .35 * (t - 70), yaw: 1.57 }) };
  const plan = decisions.update(robotAt(-6.2, -.9, 3.1), frame(0, { position_z_m: -.9 }), cornerPile,
    routeControl({ x: -6.2, z: -.8 }, 0, .35), awayRoute);
  assert.ok(plan, 'expected a zone sweep');
  assert.equal(plan.kind, 'zone_sweep');
  assert.ok(plan.target.z < -1.5, 'goes to the corner pile');
  assert.ok(plan.command.intake && plan.command.shoot, 'collects and keeps shooting');
  assert.ok(Math.hypot(plan.command.vx, plan.command.vz) <= validateParams({}).zone_speed + 1e-9 + .01);
  assert.equal(decisions.counts.zone_sweeps, 1);
});

test('a zone sweep leaves the route alone when the route already drives through the FUEL', () => {
  const decisions = new FieldDecisions(validateParams({ zone_sweep: true }), 4.3);
  const throughPile = { t: 70, poseAt: t => ({ x: -7.3, z: -3.0 + .3 * (t - 70), yaw: 1.57 }) };
  const plan = decisions.update(robotAt(-7.3, -3.2), frame(0, { position_x_m: -7.3, position_z_m: -3.2 }), cornerPile,
    routeControl({ x: -7.3, z: -3.1 }, 0, .4), throughPile);
  assert.equal(plan, null);
  assert.ok(routeOutlook(throughPile, cornerPile, 4).fuel >= 12);
});

test('a zone sweep does not start when the route is about to leave the zone', () => {
  const decisions = new FieldDecisions(validateParams({ zone_sweep: true }), 4.3);
  const leaving = { t: 82, poseAt: t => ({ x: -6.2 + 2.2 * (t - 82), z: 1.2, yaw: 0 }) };
  assert.ok(routeOutlook(leaving, cornerPile, 4).leaveIn < 1.5);
  const plan = decisions.update(robotAt(-6.2, 1.2), frame(0), cornerPile, routeControl({ x: -6.0, z: 1.2 }), leaving);
  assert.equal(plan, null);
});

test('no zone sweep in a dark shift or outside the zone', () => {
  const decisions = new FieldDecisions(validateParams({ zone_sweep: true }), 4.3);
  const dark = frame(0, { phase: 'shift1', clock_s: 120, hub_lights: { blue: false, red: true } });
  assert.equal(decisions.update(robotAt(-6.2, 1.2), dark, cornerPile, routeControl({ x: -6.2, z: 1.2 }), homeRoute), null);
  const outside = frame(0, { inside_blue_zone: false, position_x_m: -2.0 });
  assert.equal(decisions.update(robotAt(-2.0, 1.2), outside, cornerPile, routeControl({ x: -2.2, z: 1.2 }), homeRoute), null);
});

test('a full hopper in a lit window comes home, empties, then hands back to the route', () => {
  const decisions = new FieldDecisions(validateParams({ full_return: true }), 4.3);
  const out = { phase: 'endgame', clock_s: 25, inside_blue_zone: false, position_x_m: -1.2, position_z_m: 1.5,
    observed_hopper_fill: .9, hopper_fill: .9, hub_lights: { blue: true, red: true } };
  const away = routeControl({ x: -.5, z: 1.5 }, 2, 0);
  const going = decisions.update(robotAt(-1.2, 1.5), frame(0, out), [], away);
  assert.equal(going?.kind, 'full_return');
  assert.ok(going.command.vx < 0, 'drives home');
  assert.ok(going.target.x < -4.24, 'to a scoring spot inside the zone');
  const home = { ...out, inside_blue_zone: true, position_x_m: -5.2 };
  const volley = decisions.update(robotAt(-5.2, 1.5), frame(2, home), [], away);
  assert.equal(volley?.kind, 'full_volley');
  assert.ok(volley.command.shoot && Math.hypot(volley.command.vx, volley.command.vz) === 0);
  const empty = { ...home, observed_hopper_fill: .02, hopper_fill: .02 };
  assert.equal(decisions.update(robotAt(-5.2, 1.5), frame(3, empty), [], away)?.kind, 'full_volley');
  assert.equal(decisions.update(robotAt(-5.2, 1.5), frame(3.6, empty), [], away), null, 'hands back once empty');
  assert.equal(decisions.counts.full_returns, 1);
});

test('no full return while the route is already heading home, in a dark shift, or with room left', () => {
  const decisions = new FieldDecisions(validateParams({ full_return: true }), 4.3);
  const out = { phase: 'endgame', clock_s: 25, inside_blue_zone: false, position_x_m: -1.2, position_z_m: 1.5,
    observed_hopper_fill: .9, hopper_fill: .9, hub_lights: { blue: true, red: true } };
  assert.equal(decisions.update(robotAt(-1.2, 1.5), frame(0, out), [], routeControl({ x: -4.6, z: 1.5 })), null);
  const dark = { ...out, phase: 'shift1', clock_s: 120, hub_lights: { blue: false, red: true } };
  assert.equal(decisions.update(robotAt(-1.2, 1.5), frame(0, dark), [], routeControl({ x: -.5, z: 1.5 })), null);
  const room = { ...out, observed_hopper_fill: .5, hopper_fill: .5 };
  assert.equal(decisions.update(robotAt(-1.2, 1.5), frame(0, room), [], routeControl({ x: -.5, z: 1.5 })), null);
});

test('the opening cut sends a partly loaded robot home on AUTO\'s first trip', () => {
  // Live, the jumpy opening reading missed full_fill in 18 of 80 matches and the robot followed the
  // expert to the far end of the midfield line, home 2 s after the openings that turned halfway along.
  const line = { phase: 'auto', clock_s: 16, inside_blue_zone: false, position_x_m: -.4, position_z_m: 1.2,
    observed_hopper_fill: .5, hopper_fill: .5, hub_lights: { blue: true, red: true } };
  const along = routeControl({ x: -.4, z: 2.6 }, 0, 3.7);
  const turning = routeControl({ x: -4.6, z: 2.0 }, -2, -.5);
  const at = t => ({ t, poseAt: () => ({ x: -.4, z: 2.6, yaw: 0 }) });
  const off = new FieldDecisions(validateParams({ full_return: true }), 4.3);
  assert.equal(off.update(robotAt(-.4, 1.2), frame(0, line), [], along, at(4)), null, 'off by default');
  const cut = () => new FieldDecisions(validateParams({ full_return: true, opening_cut_s: 3.6 }), 4.3);
  assert.equal(cut().update(robotAt(-.4, 1.2), frame(0, line), [], along, at(3.2)), null, 'not before the cut');
  const empty = { ...line, observed_hopper_fill: .2, hopper_fill: .2 };
  assert.equal(cut().update(robotAt(-.4, 1.2), frame(0, empty), [], along, at(4)), null, 'not with nothing aboard');
  const second = { ...line, clock_s: 5 };
  assert.equal(cut().update(robotAt(-.4, 1.2), frame(0, second), [], along, at(15)), null, 'not on the second AUTO trip');
  const going = cut();
  const plan = going.update(robotAt(-.4, 1.2), frame(0, line), [], along, at(4));
  assert.equal(plan?.kind, 'full_return');
  assert.ok(plan.command.vx < 0 && plan.target.x < -4.24, 'straight home to a scoring spot');
  assert.equal(going.counts.opening_cuts, 1);
  assert.equal(cut().update(robotAt(-.4, 1.2), frame(0, line), [], turning, at(4.5))?.kind, 'full_return',
    'also once the route has turned home along the far end');
});

test('a HUD high-hopper flag alone no longer counts as a full hopper', () => {
  // Live, the flag read true at 14-43% full and sent the robot home with a partial load.
  const decisions = new FieldDecisions(validateParams({ full_return: true }), 4.3);
  const out = { phase: 'endgame', clock_s: 25, inside_blue_zone: false, position_x_m: -1.2, position_z_m: 1.5,
    observed_hopper_fill: null, hopper_fill: .3, high_hopper_fuel: true, hub_lights: { blue: true, red: true } };
  assert.equal(decisions.update(robotAt(-1.2, 1.5), frame(0, out), [], routeControl({ x: -.5, z: 1.5 }, 2, 0)), null);
});

test('the intake only reaches FUEL against a wall by driving into the wall', () => {
  assert.equal(intakeReaches(-8.1, 1.0, 0, 1), false, 'driving along the back wall');
  assert.equal(intakeReaches(-8.1, 1.0, -1, 0), true, 'driving into the back wall');
  assert.equal(intakeReaches(-6.0, 3.8, 1, 0), false, 'driving along a side wall');
  assert.equal(intakeReaches(-6.0, 1.0, 0, 1), true, 'open carpet');
});

// Field play: the route lingers at home on empty carpet in shift 2, a pile sits within reach.
const lingering = { t: 70, poseAt: t => ({ x: -6.6, z: 2.6 + .02 * (t - 70), yaw: 0 }) };
const openPile = Array.from({ length: 16 }, (_, i) => [-6.6 + .14 * (i % 4), -1.2 + .14 * Math.floor(i / 4)]);
const play = (extra = {}) => new FieldDecisions(validateParams({ field_play: true, ...extra }), 4.3);

test('field play sweeps a pile when the route would linger on empty carpet', () => {
  const decisions = play();
  const plan = decisions.update(robotAt(-6.4, 1.8, -1.57), frame(0, { position_x_m: -6.4, position_z_m: 1.8, hopper_fill: .1,
    observed_hopper_fill: .1 }), openPile, routeControl({ x: -6.6, z: 2.6 }, 0, .1), lingering);
  assert.equal(plan?.kind, 'play_sweep');
  assert.ok(plan.target.z < 0, 'heads for the pile');
  assert.ok(plan.command.intake && plan.command.shoot);
  assert.equal(decisions.play.counts.sweep, 1);
});

test('field play leaves a loaded robot on the route, which empties it on the move', () => {
  const decisions = play();
  const loaded = frame(0, { position_x_m: -6.4, position_z_m: 1.8, hopper_fill: .8, observed_hopper_fill: .8 });
  assert.equal(decisions.update(robotAt(-6.4, 1.8), loaded, openPile, routeControl({ x: -6.6, z: 2.6 }, 0, .1), lingering), null);
});

test('field play lets the route set off on its trip once the hopper is empty', () => {
  const leaving = { t: 82, poseAt: t => ({ x: -6.2 + 3.0 * (t - 82), z: 1.2, yaw: 0 }) };
  assert.ok(routeOutlook(leaving, [], 4).leaveIn < 1.0);
  const empty = frame(0, { position_x_m: -6.2, position_z_m: 1.2, hopper_fill: .02, observed_hopper_fill: .02 });
  assert.equal(play().update(robotAt(-6.2, 1.2), empty, openPile, routeControl({ x: -6.0, z: 1.2 }, 2, 0), leaving), null);
  const loaded = frame(0, { position_x_m: -6.2, position_z_m: 1.2, hopper_fill: .5, observed_hopper_fill: .5 });
  const plan = play().update(robotAt(-6.2, 1.2), loaded, openPile, routeControl({ x: -6.0, z: 1.2 }, 2, 0), leaving);
  assert.equal(plan?.kind, 'play_volley', 'empties the hopper before the trip');
});

test('field play keeps the route on its trip until the hopper is full, then comes home', () => {
  const decisions = play();
  const trip = { phase: 'endgame', clock_s: 25, inside_blue_zone: false, position_x_m: .4, position_z_m: -1.5,
    hub_lights: { blue: true, red: true } };
  const out = routeControl({ x: .8, z: -1.5 }, 2, 0);
  assert.equal(decisions.update(robotAt(.4, -1.5), frame(0, { ...trip, hopper_fill: .4, observed_hopper_fill: .4 }), [], out), null);
  assert.equal(decisions.update(robotAt(.4, -1.5), frame(.5, { ...trip, hopper_fill: .9, observed_hopper_fill: .9 }), [], out),
    null, 'one full reading is not enough');
  const plan = decisions.update(robotAt(.4, -1.5), frame(.83, { ...trip, hopper_fill: .9, observed_hopper_fill: .9 }), [], out);
  assert.equal(plan?.kind, 'play_return');
  assert.ok(plan.command.vx < 0 && plan.target.x < -4.24);
});

test('a hidden hopper is not mistaken for an empty one', () => {
  // The hopper reading falls to 0 for a moment while the hopper is out of view. Shooting cannot
  // empty it that fast, so field play keeps the robot treated as loaded instead of sending it out.
  const decisions = play();
  const at = (t, fill) => frame(t, { position_x_m: -6.2, position_z_m: 1.2, hopper_fill: fill, observed_hopper_fill: fill });
  const leaving = { t: 82, poseAt: t => ({ x: -6.2 + 2.2 * (t - 82), z: 1.2, yaw: 0 }) };
  decisions.update(robotAt(-6.2, 1.2), at(0, .7), openPile, routeControl({ x: -6.0, z: 1.2 }, 2, 0), leaving);
  assert.ok(Math.abs(decisions.play.readFill({ hopper_fill: 0 }, .5) - .625) < .01);
  assert.equal(decisions.play.readFill({ hopper_fill: .66 }, 1.0), .66, 'a believable reading is taken as it is');
});

test('a one-frame spike does not make an empty hopper full', () => {
  // Live, the robot drove home with an empty hopper after one frame read 0.8.
  const decisions = play();
  const reads = [[0, 0], [.17, 0], [.33, .8], [.5, 0], [.67, 0]];
  const seen = reads.map(([t, fill]) => decisions.play.readFill({ hopper_fill: fill }, t));
  assert.deepEqual(seen, [0, 0, 0, 0, 0]);
  assert.equal(decisions.play.readFill({ hopper_fill: .8 }, .83), 0);
  assert.equal(decisions.play.readFill({ hopper_fill: .8 }, 1.0), 0);
  assert.equal(decisions.play.readFill({ hopper_fill: .8 }, 1.17), .8, 'a reading that holds is believed within half a second');
});

// End Game: the route parks at home with an empty hopper; a big pile lies past our HUB.
const bigPile = Array.from({ length: 30 }, (_, i) => [.6 + .14 * (i % 6), .3 + .14 * Math.floor(i / 6)]);
const smallPile = Array.from({ length: 12 }, (_, i) => [-2.7 + .14 * (i % 4), 1.9 + .14 * Math.floor(i / 4)]);
const parked = { t: 145, poseAt: () => ({ x: -5.3, z: 1.5, yaw: Math.PI }) };
const endgame = (time, clock, fill = .02) => frame(time, { phase: 'endgame', clock_s: clock, hub_lights: { blue: true, red: true },
  position_x_m: -5.3, position_z_m: 1.5, hopper_fill: fill, observed_hopper_fill: fill });

test('in End Game an empty robot goes for the biggest pile it can bring home in time', () => {
  // Live, the robot sat empty at home for 11.6 s of each End Game while 30-50 FUEL piles lay 5-7 m away.
  const decisions = play({ play_trip_min_fuel: 7 });
  const home = routeControl({ x: -5.3, z: 1.5 }, 0, 0);
  const plan = decisions.update(robotAt(-5.3, 1.5), endgame(0, 18), [...bigPile, ...smallPile], home, parked);
  assert.equal(plan?.kind, 'play_trip');
  assert.ok(plan.target.centre.x > 0, 'the big pile past the HUB, not the handful nearby');
  assert.ok(plan.expected_fuel >= 25);
  assert.ok(plan.command.vx > 0 && plan.command.intake);
  const { pickup } = plan.target;
  const sweep = decisions.update(robotAt(pickup.x, pickup.z), endgame(.17, 16, .02), [...bigPile, ...smallPile], home, parked);
  assert.equal(sweep?.kind, 'play_trip_sweep', 'passes through the pile at intake speed');
  assert.ok(sweep.command.vx > 0 && Math.hypot(sweep.command.vx, sweep.command.vz) <= 2.0);
});

test('with play_chain a pass through a big pile is followed by another while there is room and time', () => {
  // A 60-FUEL pile: one 1.8 m pass reaches a strip of it. Live, the robot went home after that strip.
  const wide = Array.from({ length: 60 }, (_, i) => [.3 + .16 * (i % 10), -.2 + .16 * Math.floor(i / 10)]);
  const home = routeControl({ x: -5.3, z: 1.5 }, 0, 0);
  const run = (params, intake) => {
    const decisions = play({ play_trip_min_fuel: 7, ...params });
    const first = decisions.update(robotAt(-5.3, 1.5), endgame(0, 25), wide, home, parked);
    assert.equal(first?.kind, 'play_trip');
    const end = first.target;
    const rest = wide.filter(([bx, bz]) => Math.hypot(bx - end.centre.x, bz - end.centre.z) > .5);
    return decisions.update(robotAt(end.x, end.z), { ...endgame(.4, 23), trip_intake_s: intake }, rest, home, parked);
  };
  assert.equal(run({}, 2).kind, 'play_return', 'one pass, then home');
  const again = run({ play_chain: true }, 2);
  assert.ok(['play_trip', 'play_trip_sweep'].includes(again.kind), again.kind);
  assert.ok(again.expected_fuel >= 7);
  assert.equal(run({ play_chain: true }, 12).kind, 'play_return', '11 s of intake counts as full');
});

test('no End Game trip that cannot get back before the buzzer, or with a loaded hopper', () => {
  const home = routeControl({ x: -5.3, z: 1.5 }, 0, 0);
  const fuel = [...bigPile, ...smallPile];
  assert.equal(play({ play_trip_min_fuel: 7 }).update(robotAt(-5.3, 1.5), endgame(0, 4), fuel, home, parked), null);
  assert.equal(play({ play_trip_min_fuel: 7 }).update(robotAt(-5.3, 1.5), endgame(0, 18, .6), fuel, home, parked), null);
});

// AUTO: the route's second trip is still out at the centre line as AUTO runs out.
const autoFrame = (clock, x, z, extra = {}) => frame(0, { phase: 'auto', clock_s: clock, hub_lights: { blue: true, red: true },
  inside_blue_zone: x < -4.3, position_x_m: x, position_z_m: z, hopper_fill: .6, observed_hopper_fill: .6, ...extra });
const outThere = routeControl({ x: 1.0, z: -.5 }, 1, 0);

test('in AUTO the robot turns for home while there is still time before the post-AUTO pause', () => {
  // Live, AUTO often ended with the robot frozen on a BUMP with a full load, 4-7 s from its first shot.
  const auto = play({ play_auto: true });
  assert.equal(auto.update(robotAt(.5, -.6), autoFrame(8, .5, -.6), [], outThere), null, 'plenty of time: the route keeps collecting');
  const plan = auto.update(robotAt(.5, -.6), autoFrame(2.6, .5, -.6), [], outThere);
  assert.equal(plan?.kind, 'play_return');
  assert.equal(plan.reason, 'auto_deadline');
  assert.ok(plan.command.vx < 0 && plan.target.x < -4.24);
});

test('home in the last seconds of AUTO, the robot stays and shoots instead of following the route out', () => {
  const auto = play({ play_auto: true });
  const plan = auto.update(robotAt(-5.2, -1.5), autoFrame(2.0, -5.2, -1.5), [], outThere);
  assert.equal(plan?.kind, 'play_volley');
  assert.ok(plan.command.shoot && plan.command.vx === 0);
  assert.equal(play({ play_auto: true }).update(robotAt(-5.2, -1.5), autoFrame(9, -5.2, -1.5), [], outThere), null);
});

test('without play_auto, field play leaves AUTO to the route', () => {
  assert.equal(play().update(robotAt(.5, -.6), autoFrame(2.6, .5, -.6), [], outThere), null);
});

test('field play stays off in AUTO, the transition and dark shifts', () => {
  for (const extra of [{ phase: 'auto', clock_s: 10 }, { phase: 'transition', clock_s: 135 },
    { phase: 'shift3', clock_s: 70, hub_lights: { blue: false, red: true } }]) {
    const plan = play().update(robotAt(-6.4, 1.8), frame(0, { position_x_m: -6.4, position_z_m: 1.8, hopper_fill: .1, ...extra }),
      openPile, routeControl({ x: -6.6, z: 2.6 }, 0, .1), lingering);
    assert.equal(plan, null, extra.phase);
  }
});

test('the dark harvest is off by default and rakes the densest pile past the HUB toward midfield', () => {
  const defaults = defaultParams();
  assert.equal(defaults.dark_harvest, false);
  assert.equal(defaults.dark_pass, false);
  assert.equal(defaults.center_pass, false);
  const params = validateParams({ dark_harvest: true });
  const harvest = new DarkHarvest(params, 4.3);
  // 30 FUEL just past the HUB at z 0.8, 8 scattered further out: the pile wins.
  const pile = Array.from({ length: 30 }, (_, i) => [-1.2 + .1 * (i % 6), .6 + .1 * Math.floor(i / 6)]);
  const scattered = Array.from({ length: 8 }, (_, i) => [1.0 + .9 * i, -3.2]);
  const dark = { phase: 'shift1', hub_lights: { blue: false, red: true }, velocity_mps: [0, 0], frame_age_ms: 0, yaw_rad: 0 };
  const robot = robotAt(-2.0, 2.5);
  assert.equal(harvest.update(robot, { ...dark, capture_s: 10 }, [...pile, ...scattered], 34.0), null, 'the route shoots the grace first');
  const plan = harvest.update(robot, { ...dark, capture_s: 11 }, [...pile, ...scattered], 37.0);
  assert.equal(plan.kind, 'dark_harvest');
  // It drives first to the pile's home side (its 1.5 m square holds the whole pile).
  assert.ok(Math.abs(plan.target.z - .8) < .6 && plan.target.x < -1.5, JSON.stringify(plan.target));
  assert.equal(plan.command.intake, true);
  assert.equal(plan.command.pass, true);
  // Close to the light it keeps raking but stops passing, so the hopper fills.
  const late = harvest.update(robot, { ...dark, capture_s: 12 }, [...pile, ...scattered], 54.5);
  assert.equal(late.command.pass, false);
  // Never in a lit window.
  assert.equal(harvest.update(robot, { ...dark, phase: 'shift2', hub_lights: { blue: true, red: false }, capture_s: 13 }, pile, 60), null);
});

test('center_pass allows a pass near the centre line only when the lob still clears the HUB', () => {
  assert.equal(feedLane(-1.5, .8), false, 'the default keeps 1.12 m from the centre line');
  assert.equal(feedLane(-1.5, .8, true), true);
  assert.equal(feedLane(-2.6, .2, true), false, 'right behind the HUB the lob would cross it');
  assert.equal(feedLane(-1.5, 2.0), feedLane(-1.5, 2.0, true));
});

test('the AUTO cycles are off by default and leave out the post-AUTO gap from their timing', () => {
  assert.equal(PARAMS.auto_cycles.default, false);
  assert.equal(new FieldDecisions(defaultParams(), 4).cycles, null);
  assert.equal(fireSeconds(18, 35), 14, 'robots are disabled from 20 to 23 s');
  assert.equal(fireSeconds(24, 35), 11);
  assert.equal(fireSeconds(36, 35), 0);
  assert.equal(arrivalTime(10, 2), 12);
  assert.equal(arrivalTime(19, 2), 24, 'a trip across the end of AUTO waits out the gap');
  assert.equal(arrivalTime(21, 1), 24);
});

test('an AUTO cycle sweeps the pile in front of our HUB, facing along it from the approach', () => {
  const params = validateParams({ ...defaultParams(), auto_cycles: true });
  const cycles = new AutoCycles(params, 4);
  const world = new FuelWorld();
  world.d.fill(0);
  for (let k = 0; k < 40; k++) world.add(-1.6 + (k % 8) * .05, .9 + Math.floor(k / 8) * .05, 1);
  const robot = robotAt(-4.0, 1.5, 0);
  const input = { phase: 'auto', capture_s: 14, inside_blue_zone: false, hopper_fill: 0, yaw_rad: 0 };
  const plan = cycles.update(robot, input, 14, world, { solo_plan: { target: { x: 0, z: 0 } } });
  assert.equal(plan.kind, 'auto_cycle_trip');
  assert.ok(plan.pile_fuel >= 20, `the sweep passes through the pile (${plan.pile_fuel})`);
  const task = cycles.task;
  assert.ok(Math.hypot(task.centre.x + 1.5, task.centre.z - 1.0) < 1.0, 'the sweep is centred on the pile');
  const lead = Math.hypot(task.start.x - task.lead.x, task.start.z - task.lead.z);
  assert.ok(Math.abs(lead - .8) < 1e-6, 'it is driven into from 0.8 m behind its start');
  assert.equal(cycles.update(robot, { ...input, phase: 'shift2' }, 60, world), null, 'off outside AUTO and the transition');
});

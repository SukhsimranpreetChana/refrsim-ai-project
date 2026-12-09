import assert from 'node:assert/strict';
import test from 'node:test';
import { WindowEdges, windowEdge } from './frsim-edges.mjs';

const edges = { lead: 1.5, grace: 2.4 };

test('the edges of a lit window: just after the HUB goes dark and just before it lights', () => {
  assert.equal(windowEdge('shift1', 34.0, false, edges), 'grace');
  assert.equal(windowEdge('shift1', 35.6, false, edges), null);
  assert.equal(windowEdge('shift1', 56.8, false, edges), 'lead');
  assert.equal(windowEdge('shift3', 84.9, false, edges), 'grace');
  assert.equal(windowEdge('shift4', 132.0, false, edges), 'lead');
  // Lit, unknown, or not a shift: the normal shooting rules apply.
  assert.equal(windowEdge('shift2', 58.5, true, edges), null);
  assert.equal(windowEdge('shift1', 34.0, null, edges), null);
  assert.equal(windowEdge('transition', 32.0, false, edges), null);
  assert.equal(windowEdge('endgame', 133.5, false, edges), null);
});

function frame({ x = -5.4, vx = 0, inside = true, t = 34, phase = 'shift1', lit = false, shoot = false } = {}) {
  const control = { executed: { vx, vz: 0, omega: 0, intake: true, shoot, pass: false, outtake: false },
    gamepad: { score: shoot }, keys: [], reasons: ['expert_cycle'] };
  const input = { phase, inside_blue_zone: inside, hub_lights: { blue: lit, red: !lit }, velocity_mps: [vx, 0], yaw_rad: Math.PI };
  return { robot: { pos: { x, z: 1.5 } }, input, control, t };
}

test('holds the trigger at home through the edges, and only adds holds', () => {
  const play = new WindowEdges({ edge_lead_s: 1.5, edge_grace_s: 2.4 });
  const home = frame();
  const out = play.apply(home.robot, home.input, home.control, home.t);
  assert.equal(out.executed.shoot, true);
  assert.equal(out.gamepad.score, true);
  assert.ok(out.keys.includes('space'));
  assert.ok(out.reasons.includes('edge_grace'));

  const lead = frame({ t: 57.0 });
  assert.ok(play.apply(lead.robot, lead.input, lead.control, lead.t).reasons.includes('edge_lead'));
  assert.deepEqual(play.counts, { lead: 1, grace: 1 });

  // Mid-shift, outside the zone, or driving out across the line: nothing changes.
  for (const f of [frame({ t: 45 }), frame({ inside: false, x: -2 }), frame({ x: -4.4, vx: 2.5 })]) {
    const result = play.apply(f.robot, f.input, f.control, f.t);
    assert.equal(result.executed.shoot, false);
    assert.equal(result.gamepad.score, false);
  }
});

// The edges of a lit window: FRSim credits FUEL by when it is assessed, not when it is shot.
//
// From the replays (2026-12-09 focus batch and the expert's):
//   - After the blue HUB goes dark, FUEL is still credited for up to 4.3 s. The expert shot its last
//     FUEL 2.5-2.7 s after the light went off and landed 50-51 of them at each dark-shift start; we
//     landed 9-38, mostly because we had nothing left to shoot.
//   - A shot takes 2-2.5 s from leaving the robot to being credited. The expert started shooting
//     0.5-0.8 s before its HUB lit and every one of those FUEL counted as a normal point.
// So inside the zone the score trigger stays held from edge_lead_s before the HUB lights until
// edge_grace_s after it goes dark. Like ShotTrigger it only adds holds: a shot a plan asked for is
// never dropped. It releases while the robot is driving out of the zone.
import { BLUE } from '../../js/constants.js';
import { Field } from '../../js/field.js';
import { blueBumperEdge } from './frsim-controls.mjs';

// Match time (s) at which each TELEOP period starts and ends.
export const PERIOD_STARTS = { transition: 23, shift1: 33, shift2: 58, shift3: 83, shift4: 108, endgame: 133 };
export const PERIOD_ENDS = { transition: 33, shift1: 58, shift2: 83, shift3: 108, shift4: 133, endgame: 163 };
const line = Field.allianceLineX(BLUE);

/**
 * Which edge of a lit window a moment is in, or null: 'grace' just after the blue HUB went dark,
 * 'lead' just before it lights. Blue's HUB alternates each shift, so a shift where it is dark follows
 * a lit period (the transition is lit for both alliances) and is followed by one.
 */
export function windowEdge(phase, t, lit, { lead, grace }) {
  if (lit !== false || !Number.isFinite(t) || !/^shift[1-4]$/.test(phase ?? '')) return null;
  if (t - PERIOD_STARTS[phase] <= grace) return 'grace';
  if (PERIOD_ENDS[phase] - t <= lead) return 'lead';
  return null;
}

export class WindowEdges {
  constructor({ edge_lead_s: lead = 1.5, edge_grace_s: grace = 2.0 } = {}) {
    this.lead = lead;
    this.grace = grace;
    this.counts = { lead: 0, grace: 0 };
  }

  /** t is the match time (ExpertCycles.matchTime). */
  apply(robot, input, control, t) {
    const executed = control?.executed;
    if (!executed || executed.shoot || executed.pass) return control;
    const { x } = robot.pos;
    if (!Number.isFinite(x) || input.inside_blue_zone !== true || x > line - .25) return control;
    const edge = windowEdge(input.phase, t, input.hub_lights?.blue, this);
    if (!edge) return control;
    const outward = Math.max(input.velocity_mps?.[0] ?? 0, executed.vx);
    if (outward > .45 && x + .26 * outward > blueBumperEdge(input.yaw_rad) - .10) return control;
    this.counts[edge]++;
    executed.shoot = true;
    if (control.gamepad) control.gamepad.score = true;
    if (Array.isArray(control.keys) && !control.keys.includes('space')) control.keys.push('space');
    control.reasons = [...(control.reasons ?? []), `edge_${edge}`];
    return control;
  }
}

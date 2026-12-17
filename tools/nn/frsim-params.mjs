// Tunable knobs for the 4414 expert-route controller.
//
// Every default reproduces the controller that scored 549 personal FUEL live
// (commit da62140, `--expert-cycles` with frsim-4414-live-route.json). A trainer
// challenger changes a few of these values; the champion keeps the rest.
// `node tools/nn/frsim-params.mjs --schema` prints this table as JSON for the trainer.
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

export const PARAMS = {
  adaptive_handoff: { default: false, kind: 'bool',
    help: 'Hand an empty, stalled robot to the adaptive planner. Off in the champion; the adaptive mode scored 145-271 live.' },
  track_gain: { default: 3.35, min: 2.0, max: 5.0, kind: 'float',
    help: 'Position feedback gain toward the route reference (1/s).' },
  route_lead_s: { default: 0, min: -0.3, max: 0.5, kind: 'float',
    help: 'Extra time the controller looks ahead on the route, on top of the frame-delay compensation.' },
  delay_comp_max_s: { default: 0.18, min: 0, max: 0.35, kind: 'float',
    help: 'Largest capture delay the controller compensates for.' },
  speed_mps: { default: null, min: 3.4, max: 4.9, kind: 'float',
    help: 'Full-stick speed used to scale analog commands. null keeps the mode default (4.30 live, 3.54 in the project simulator).' },
  rejoin_gap_m: { default: 1.95, min: 1.2, max: 3.2, kind: 'float',
    help: 'Route error at which the controller plans a path back to the route instead of tracking it.' },
  settle_min_fill: { default: 0.14, min: 0.05, max: 0.4, kind: 'float',
    help: 'Smallest hopper reading worth a parked End Game volley.' },
  recirc: { default: false, kind: 'bool',
    help: 'When the HUB is lit, the hopper reads empty and the score has stalled, collect nearby FUEL (usually HUB outflow) and return to score instead of holding the route.' },
  recirc_all_active: { default: false, kind: 'bool',
    help: 'Allow recirculation in every lit scoring window. Off limits it to End Game.' },
  recirc_wait_s: { default: 0.9, min: 0.3, max: 3.0, kind: 'float',
    help: 'How long the hopper must read empty before leaving.' },
  recirc_stall_s: { default: 1.6, min: 0.6, max: 4.0, kind: 'float',
    help: 'How long the HUD score must stay unchanged before leaving.' },
  recirc_fill: { default: 0.45, min: 0.2, max: 0.9, kind: 'float',
    help: 'Hopper reading at which the robot stops collecting and returns.' },
  recirc_route_speed: { default: 0.8, min: 0.2, max: 4.5, kind: 'float',
    help: 'Only take over while the route commands less than this speed (m/s), i.e. while it holds a spot.' },
  recirc_reach_m: { default: 4.2, min: 2.0, max: 6.0, kind: 'float',
    help: 'How far from the robot to look for a FUEL cluster.' },
  recirc_min_fuel: { default: 9, min: 4, max: 25, kind: 'int',
    help: 'Smallest number of visible FUEL along a sweep worth the trip.' },

  // Live decisions (frsim-decisions.mjs). A knob with `requires` does nothing while that switch is off.
  zone_sweep: { default: false, kind: 'bool',
    help: 'In a lit window inside the alliance zone, drive through the densest FUEL seen there instead of the replayed path.' },
  zone_min_fuel: { default: 8, min: 3, max: 20, kind: 'int', requires: 'zone_sweep',
    help: 'Smallest number of FUEL along a zone sweep worth leaving the route for.' },
  zone_margin: { default: 6, min: 0, max: 15, kind: 'int', requires: 'zone_sweep',
    help: 'How many more FUEL a zone sweep must reach than the route is about to drive through.' },
  zone_reach_m: { default: 3.2, min: 1.5, max: 5.0, kind: 'float', requires: 'zone_sweep',
    help: 'Longest zone sweep considered, in meters.' },
  zone_speed: { default: 0.9, min: 0.8, max: 3.6, kind: 'float', requires: 'zone_sweep',
    help: 'Drive speed through a zone sweep (m/s). Slower picks up more of a pile.' },
  zone_horizon_s: { default: 4.0, min: 1.5, max: 8.0, kind: 'float', requires: 'zone_sweep',
    help: 'How many seconds of the route ahead to compare a zone sweep against.' },
  zone_hold: { default: false, kind: 'bool', requires: 'zone_sweep',
    help: 'Keep sweeping zone FUEL when the route wants to leave the zone in a lit window.' },
  full_return: { default: false, kind: 'bool',
    help: 'Outside the zone in a lit window with a full hopper, come home and empty it now instead of on the route\'s schedule.' },
  full_fill: { default: 0.82, min: 0.5, max: 0.98, kind: 'float', requires: 'full_return',
    help: 'Hopper reading that counts as full.' },
  pose_bridge_s: { default: 0, min: 0, max: 2, kind: 'float',
    help: 'When the live position fix drops out, keep driving on a dead-reckoned position (the last one moved on at the last measured velocity) for up to this many seconds before the runner stops and searches for tags; 0 is off. Live, the pose dropped out about 10 times a match, mostly for one frame, and every time the runner released every key; at midfield in AUTO the camera sees only the far wall\'s tags, and one opening stood still from 2.5 to 5.9 s. Simulator at 1.0 s: +5 (±14) on 120 fresh tracks, AUTO +9, AUTO under 75 in 14% of matches against 32%.' },
  opening_cut_s: { default: 0, min: 0, max: 6, kind: 'float', requires: 'full_return',
    help: 'On AUTO\'s first trip, from this many seconds into the match, go straight home like a full return whenever the hopper reads any load (0.3), not only full_fill; 0 is off. Live, a full reading halfway along the midfield line sent the robot home at 3.2-4.3 s (home by 5.5 s, 75-112 AUTO points). In 14 of 80 matches the jumpy reading never reached full_fill: the robot followed the expert to the far end of the line, turned at 4-5 s, got home 2 s later and scored about 40 fewer. The simulator gives the gain back in the transition (-11 ±13 on 120 tracks at 3.5 s), so it is off.' },
  pile_seek: { default: false, kind: 'bool',
    help: 'In a dark shift, look for a bigger FUEL pile to collect and feed even while the robot is on the route.' },
  pile_min_fuel: { default: 28, min: 10, max: 40, kind: 'int', requires: 'pile_seek',
    help: 'Smallest pile worth leaving the route for in a dark shift.' },
  pile_margin: { default: 17, min: 4, max: 30, kind: 'int', requires: 'pile_seek',
    help: 'How many more FUEL a dark-shift pile must hold than the route is about to drive through.' },

  // Decision-led lit windows (FieldPlay in frsim-decisions.mjs).
  smooth_crossings: { default: false, kind: 'bool',
    help: 'Back off and retry when pushing into a BUMP or TRENCH without moving, and line up on a TRENCH lane before the opening.' },
  field_play: { default: false, kind: 'bool',
    help: 'In lit windows, leave the route whenever what the camera sees beats what the route is about to do: zone sweeps, short trips to the HUB outflow, early returns with a full hopper.' },
  play_min_fuel: { default: 6, min: 3, max: 20, kind: 'int', requires: 'field_play',
    help: 'Smallest pile inside the zone worth a sweep.' },
  play_margin: { default: 6, min: 0, max: 15, kind: 'int', requires: 'field_play',
    help: 'How many more FUEL a sweep must reach than the route will drive through in play_horizon_s.' },
  play_horizon_s: { default: 4.0, min: 1.5, max: 8.0, kind: 'float', requires: 'field_play',
    help: 'How many seconds of the route ahead a decision is compared against.' },
  play_trip_min_fuel: { default: 10, min: 4, max: 30, kind: 'int', requires: 'field_play',
    help: 'Smallest pile past the alliance line worth a trip out of the zone.' },
  play_reach_m: { default: 4.0, min: 2.0, max: 6.0, kind: 'float', requires: 'field_play',
    help: 'How far from the robot to look for a pile, in meters.' },
  play_sweep_speed: { default: 1.0, min: 0.8, max: 3.0, kind: 'float', requires: 'field_play',
    help: 'Drive speed through a pile in the zone (m/s). Slower picks up more of it.' },
  play_trip_fill: { default: 0.2, min: 0.05, max: 0.6, kind: 'float', requires: 'field_play',
    help: 'Hopper reading below which the robot may leave the zone to collect.' },
  play_full_fill: { default: 0.75, min: 0.4, max: 0.98, kind: 'float', requires: 'field_play',
    help: 'Hopper reading at which a trip turns around and comes home.' },
  play_handback_s: { default: 2.0, min: 0, max: 6.0, kind: 'float', requires: 'field_play',
    help: 'Seconds before a lit window that precedes a dark one when the route takes back over.' },
  play_auto: { default: false, kind: 'bool', requires: 'field_play',
    help: 'In AUTO, turn for home while there is still time to be back before the post-AUTO pause, and stay home in its last seconds.' },
  play_auto_margin_s: { default: 0.8, min: 0, max: 3.0, kind: 'float', requires: 'play_auto',
    help: 'Spare seconds the AUTO return keeps on top of the estimated trip home.' },
  play_trip_far_x: { default: 2.0, min: -1.0, max: 4.0, kind: 'float', requires: 'field_play',
    help: 'Farthest field x a trip goes for a pile (the centre line is 0). Farther piles cost more travel.' },
  play_trip_sweep_m: { default: 1.8, min: 1.0, max: 3.0, kind: 'float', requires: 'field_play',
    help: 'Length of the pass through a pile on a trip, in meters.' },
  play_chain: { default: false, kind: 'bool', requires: 'field_play',
    help: 'After a pass through a pile, make another pass (the same pile from another side, or the next pile) while the hopper has room and there is time to get home, and weigh longer passes through big piles. Off: every trip is one pass, then home.' },
  play_chain_intake_s: { default: 11, min: 4, max: 16, kind: 'float', requires: 'play_chain',
    help: 'Seconds of intake on a trip after which the hopper counts as full whatever it reads. 12 live replays: median 70 FUEL aboard after 11 s, 90th percentile 100.' },

  // The edges of lit windows (frsim-edges.mjs).
  edge_shots: { default: false, kind: 'bool',
    help: 'Inside the zone, hold the score trigger from edge_lead_s before the blue HUB lights until edge_grace_s after it goes dark. FRSim credits FUEL for up to 4.3 s after the light goes off, and a shot takes 2-2.5 s to be credited; the expert landed 50 FUEL after each dark-shift start, we landed 9-38.' },
  edge_lead_s: { default: 1.5, min: 0, max: 3.2, kind: 'float', requires: 'edge_shots',
    help: 'Seconds before the HUB lights that shooting starts. The expert started 0.5-0.8 s early and every early FUEL counted.' },
  edge_grace_s: { default: 2.0, min: 0, max: 3.5, kind: 'float', requires: 'edge_shots',
    help: 'Seconds after the HUB goes dark that shooting goes on. Our shots up to 1.7 s after all counted, the last credited 4.3 s after the light went off; the expert shot until 2.5 s after.' },

  dark_pass_fill: { default: 0, min: 0, max: 1, kind: 'float',
    help: 'With the learned driver: pass home whenever the hopper reads at least this full in a dark shift with over 8 s left, whatever the driver chose. 0 is off. Live it held its load through shift 3\'s first 8 s, was full after 7 and took in 9 FUEL every 2.5 s from then on; the players pass from the start, keep 50-70 aboard and take in 27-40.' },
  glide_s: { default: 0, min: 0, max: .4, kind: 'float', requires: 'learned_driver',
    help: 'While the learned driver shoots at home, the sticks move to each new choice with this time constant in place of jumping there six times a second; 0 is off. FRSim\'s 4414 stops firing while its velocity changes: live our robot turned sharply 54 times a match at home with the light on, the players 10, and it cost 142 shots to their 48 (2026-12-17). With live play\'s jitter (a sharper drive, noisier poses) the simulator gives +12 (±6) at 0.08 s and +6 (±6) at 0.15 over 32 tracks; with its usual steadier robot it costs 18 (±9) at 0.1.' },
  hold_starts: { default: false, kind: 'bool',
    help: 'Hold the learned driver\'s first move through the countdown and the 3 s after AUTO, so the robot moves as the period begins. The players do: all were moving 0.07 s into AUTO, ours 0.3-0.7 s in and 0.4-1.2 s into TELEOP (2026-12-17).' },
  home_by_light: { default: false, kind: 'bool',
    help: 'In the last seconds of a dark shift, set off home over the nearer BUMP when the way back takes all but home_lead_s of the time left. In the focus batch the robot was still on the BUMP when the HUB lit in 6 of 9 matches at 108 s.' },
  home_lead_s: { default: 0.6, min: 0, max: 4.0, kind: 'float', requires: 'home_by_light',
    help: 'Seconds the robot aims to be home before the HUB lights.' },
  play_endgame: { default: false, kind: 'bool',
    help: 'Field play (trips to the best pile the camera sees) in the End Game only. Live the robot emptied its last load by 155-160 s and stood empty for the rest of the match.' },
  endgame_trips: { default: false, kind: 'bool',
    help: 'After End Game\'s second refill trip, go out again whenever the hopper reads low and a trip still has time to come home and shoot. Live the robot sat empty at home for the last 5.7 s (median of 50 matches, up to 9.4 s).' },
  ai_auto: { default: false, kind: 'bool',
    help: 'The seeing AI (frsim-adaptive-cycles.mjs, with the learned weights in frsim-brain.json) plays AUTO; the route takes over from wherever the robot is at the transition.' },
  ai_auto_until_s: { default: 20, min: 5, max: 20, kind: 'float', requires: 'ai_auto',
    help: 'AUTO seconds after which the route takes back over from the seeing AI (20: at the transition).' },
  ai_auto_load_count: { default: false, kind: 'bool', requires: 'ai_auto',
    help: 'In ai_auto, count the load down from the last real hopper reading instead of taking a reading of 0 for empty (brain weight load_count).' },
  fuel_world: { default: false, kind: 'bool',
    help: 'Keep the FUEL world model (frsim-fuel-world.mjs): the staged layout, minus what the intake takes, plus what our HUB returns and our passes land, corrected by the camera. Planners that look for FUEL use it instead of the camera\'s last 4.8 s.' },
  world_dark_only: { default: false, kind: 'bool', requires: 'fuel_world',
    help: 'Use the FUEL world model in the dark shifts only (the camera map elsewhere).' },
  dark_harvest: { default: false, kind: 'bool',
    help: 'In the dark shifts, rake the piles our HUB returns just past it and pass home the whole time (frsim-decisions.mjs DarkHarvest), as the expert does, instead of following the route\'s recorded sweeps and feed windows.' },
  harvest_from_s: { default: 2.5, min: 0, max: 8, kind: 'float', requires: 'dark_harvest',
    help: 'Seconds into a dark shift before the harvest takes over (the route first shoots through the HUB\'s grace).' },
  harvest_from_home: { default: false, kind: 'bool', requires: 'dark_harvest',
    help: 'Start the harvest from home, over the nearer BUMP, instead of letting the route take the robot out.' },
  harvest_pack_s: { default: 5, min: 0, max: 12, kind: 'float', requires: 'dark_harvest',
    help: 'Seconds before the light at which the harvest stops passing, so the robot comes home full.' },
  harvest_speed: { default: 1.9, min: .8, max: 3.5, kind: 'float', requires: 'dark_harvest',
    help: 'Driving speed to the next pile, m/s.' },
  harvest_rake_speed: { default: 1.3, min: .5, max: 3, kind: 'float', requires: 'dark_harvest',
    help: 'Speed through a pile, m/s.' },
  harvest_approach_m: { default: .8, min: .2, max: 2, kind: 'float', requires: 'dark_harvest',
    help: 'How far on the home side of a pile a rake starts, m.' },
  harvest_max_x: { default: 1.5, min: -1.5, max: 4, kind: 'float', requires: 'dark_harvest',
    help: 'Furthest x a harvested pile may lie at (the centre line is 0), m.' },
  harvest_face_travel: { default: false, kind: 'bool', requires: 'dark_harvest',
    help: 'Drive intake first straight into each pile, instead of facing midfield and raking from its home side.' },
  harvest_sweep_m: { default: 2.0, min: .8, max: 4, kind: 'float', requires: 'dark_harvest',
    help: 'With fuel_world, the length of each straight sweep through a pile, m.' },
  harvest_pass_bonus: { default: .5, min: 0, max: 2, kind: 'float', requires: 'dark_harvest',
    help: 'With fuel_world, how much more a sweep is worth when it heads away from home, so the rear turret can pass as it goes.' },
  harvest_min_fuel: { default: 6, min: 1, max: 30, kind: 'int', requires: 'dark_harvest',
    help: 'Least FUEL a 1.5 m square must hold to be raked.' },
  harvest_forget_s: { default: 3, min: 0, max: 10, kind: 'float', requires: 'dark_harvest',
    help: 'Seconds a raked pile counts for a third while it is chosen again.' },
  dark_pass: { default: false, kind: 'bool',
    help: 'Out in a dark shift, the route passes whenever the lob is safe, not only inside the recorded match\'s feed windows. Over two dark shifts the robot was loaded but not passing for about 24 s a match (14 FUEL a second lost); the expert passes about 17 s of each 25 s shift.' },
  pass_pack_s: { default: 5, min: 0, max: 12, kind: 'float', requires: 'dark_pass',
    help: 'Seconds before the light at which dark_pass stops, so the hopper fills for the light.' },
  pass_min_fill: { default: 0, min: 0, max: .9, kind: 'float', requires: 'dark_pass',
    help: 'dark_pass passes only while the hopper reads at least this full, so the robot keeps a load for the light.' },
  learned_driver: { default: false, kind: 'bool',
    help: 'Play the whole match with the learned driver in tools/nn/frsim-driver-policy.json (frsim-driver.py) instead of the route: on every frame a network picks the field speed, the heading and whether to fire, from the clock, the HUB lights, the pose, the hopper reading and the FUEL world model.' },
  auto_cycles: { default: false, kind: 'bool',
    help: 'From the second AUTO trip to the end of the transition, plan short trips into the FUEL our HUB returns just past it (on the FUEL world model) and come home with as much as can still be shot before the HUB closes, with a third trip in the transition (frsim-decisions.mjs AutoCycles), instead of the route\'s long second trip to midfield.' },
  cycles_from_s: { default: 9, min: 6, max: 16, kind: 'float', requires: 'auto_cycles',
    help: 'Earliest match time at which the AUTO cycles take over from the route (they wait for it to set off on its second trip).' },
  cycles_until_s: { default: 35, min: 31, max: 37, kind: 'float', requires: 'auto_cycles',
    help: 'Match time by which the last FUEL must be shot: the transition ends at 33 s and a shot still in the air scores for about 2 s.' },
  cycles_max_x: { default: 0.5, min: -2, max: 3, kind: 'float', requires: 'auto_cycles',
    help: 'How far toward the far side of the field (m, field x; the centre line is 0) a trip may sweep.' },
  cycles_sweep_m: { default: 2.0, min: 1, max: 4, kind: 'float', requires: 'auto_cycles',
    help: 'Length of one straight sweep through a pile.' },
  cycles_rake_speed: { default: 1.6, min: 0.6, max: 3.5, kind: 'float', requires: 'auto_cycles',
    help: 'Speed (m/s) through a pile.' },
  cycles_load: { default: 95, min: 40, max: 115, kind: 'int', requires: 'auto_cycles',
    help: 'Load (FUEL) at which a trip comes home whatever the time.' },
  cycles_shot_rate: { default: 13, min: 9, max: 14, kind: 'float', requires: 'auto_cycles',
    help: 'FUEL a second the plan expects to shoot (4414: 14 at best).' },
  cycles_min_fuel: { default: 20, min: 5, max: 60, kind: 'int', requires: 'auto_cycles',
    help: 'Least FUEL a new trip must be able to bring home and shoot before the deadline to be worth leaving the zone.' },
  center_pass: { default: false, kind: 'bool',
    help: 'Allow passes from within 1.12 m of the centre line when the lob to our zone still clears the HUB (the game itself refuses a pass that would drop into a HUB). The harvest piles lie at 0.5-1 m from the centre line.' },
  ai_dark: { default: false, kind: 'bool',
    help: 'The seeing AI drives the dark shifts (shift 1 and shift 3): it picks piles from what it sees and passes FUEL home, instead of the route sweeping where the recorded match had FUEL. The route keeps AUTO, the lit shifts and End Game.' },
  ai_dark_from_s: { default: 2.5, min: 0, max: 8, kind: 'float', requires: 'ai_dark',
    help: 'Seconds into a dark shift before the seeing AI takes over (the route first shoots through the HUB\'s grace).' },
  ai_dark_until_s: { default: 5, min: 0, max: 12, kind: 'float', requires: 'ai_dark',
    help: 'Seconds before the HUB lights at which the route takes back over to bring the robot home loaded.' },
  alt_trip_delay_s: { default: 0, min: 0, max: 5, kind: 'float',
    help: 'From the opposite TRENCH, hold home this many seconds longer before the alternate opening\'s second AUTO trip, so the first load is fired before it leaves; the trip and the rest of the opening follow that much later. 2 s: the opening (AUTO to shift 1) +17 in the simulator, but shift 1 then fills less, so the match only about +7.' },
  route_retime: { default: false, kind: 'bool',
    help: 'Re-time the route to the robot when it comes back to it: after another part of the controller (the seeing AI, a refill pilot) drove, or once the robot is rejoin_gap_m off the route, follow the route on from its nearest point within retime_window_s instead of chasing the clock. The shift lasts until the period ends; not in End Game.' },
  retime_window_s: { default: 6, min: 1, max: 15, kind: 'float', requires: 'route_retime',
    help: 'Route seconds either side of the clock a re-timing may move the route to.' },
  retime_desync: { default: 0.15, min: 0, max: 1, kind: 'float', requires: 'route_retime',
    help: 'Seconds of travel a re-timing gives up for each second it moves the route off the clock.' },
  endgame_trip_s: { default: 6.5, min: 4.0, max: 10.0, kind: 'float', requires: 'endgame_trips',
    help: 'Seconds left in the match below which no new End Game trip starts.' },

  // Hopper sensing.
  hopper_spikes: { default: false, kind: 'bool',
    help: 'Hold back a hopper reading far above everything seen in the last 2.5 s until it has lasted 0.3 s. Live, a nearly empty hopper reads 0.35-1.0 in 40% of the neutral zone\'s frames, mostly one at a time, and one reading of 0.6 counted as a load until the robot shot. A real load rises at most 0.1 a frame.' },
  steady_trench: { default: false, kind: 'bool',
    help: 'Keep the TRENCH open once it is, until a trip\'s intake loads the robot or the hopper reading stays high 0.45 s. Live, single 0.28-0.34 readings of a nearly empty hopper shut it and the robot backed away from the opening for 1-2 s.' },

  // The score trigger (ShotTrigger in frsim-controls.mjs).
  always_shoot: { default: false, kind: 'bool',
    help: 'Keep the score trigger held while a shot cannot be wasted: inside the zone whenever the HUB is lit, and passing a load home from outside the zone in dark shifts. FRSim\'s 4414 fires about 0.4 s into a press, not the 1.2 s first measured, and the FRSim-matched simulator scores this ~40 FUEL below full_return alone, mostly through the dark-shift passing.' },
  pass_until_s: { default: 5.0, min: 2.0, max: 12.0, kind: 'float', requires: 'always_shoot',
    help: 'Seconds before the HUB lights when dark-shift passing stops, so the robot brings a load home. The expert stopped 4-5 s before.' },
  prespin_s: { default: 0, min: 0, max: 3.0, kind: 'float', requires: 'always_shoot',
    help: 'Seconds before the HUB lights when the trigger goes down inside the zone (also arriving home in a lit window); 0 is off. Meant to cover spin-up and most of a shot\'s flight; spin-up is ~0.4 s live, and the simulator lost 5-20 FUEL with it.' },
};

export function defaultParams() {
  return Object.fromEntries(Object.entries(PARAMS).map(([name, spec]) => [name, spec.default]));
}

export function validateParams(overrides = {}) {
  if (!overrides || typeof overrides !== 'object' || Array.isArray(overrides)) {
    throw new Error('Expected a JSON object of controller parameters');
  }
  const params = defaultParams();
  for (const [name, value] of Object.entries(overrides)) {
    const spec = PARAMS[name];
    if (!spec) throw new Error(`Unknown controller parameter "${name}"`);
    if (value === null && spec.default === null) {
      params[name] = null;
      continue;
    }
    if (spec.kind === 'bool') {
      if (typeof value !== 'boolean') throw new Error(`Parameter "${name}" must be true or false`);
    } else if (!Number.isFinite(value) || value < spec.min || value > spec.max
        || (spec.kind === 'int' && !Number.isInteger(value))) {
      throw new Error(`Parameter "${name}" must be ${spec.kind === 'int' ? 'an integer' : 'a number'} from ${spec.min} to ${spec.max}`);
    }
    params[name] = value;
  }
  return params;
}

// Accepts a path to a JSON file or an inline JSON object string.
export function loadParams(source) {
  if (source == null || source === '') return defaultParams();
  const text = source.trim().startsWith('{') ? source : readFileSync(source, 'utf8');
  return validateParams(JSON.parse(text.replace(/^﻿/, '')));
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  if (process.argv.includes('--schema')) {
    console.log(JSON.stringify(PARAMS, null, 2));
  } else if (process.argv[2]) {
    console.log(JSON.stringify(loadParams(process.argv[2]), null, 2));
  } else {
    console.log('Usage: node tools/nn/frsim-params.mjs --schema | <params.json>');
  }
}

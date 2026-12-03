"""Execute a live checkpoint's decisions in 4414's calibrated BUMP lane."""

import time

from frsim_space_test import BumpReturn, CAMERA_FIXES, KeyHold, MAX_FRAME_AGE, PLAYING_PHASES, SCORE_HOLD_FIXES


def decision(action, source, reason):
    return {'action': action, 'source': source, 'reason': reason}


def still(previous, now, x, z):
    return (previous is not None and 0 < now - previous[0] <= .60
            and abs(x - previous[1]) <= .13 and abs(z - previous[2]) <= .13)


class MatchDrive:
    def __init__(self, keyboard, window, brake):
        self.keyboard, self.window, self.brake = keyboard, window, brake
        self.route = None
        self.home_anchor = None
        self.home_previous = None
        self.home_ready_since = None
        self.pending_score = True
        self.hold = None
        self.hold_phase = None
        self.empty_since = None
        self.recovery = None
        self.restarts = 0
        self.abort_reason = None

    def close(self, reason):
        try:
            if self.hold is not None:
                self.hold.stop(reason)
        finally:
            if self.route is not None:
                self.route.stop(reason)

    def keys(self):
        if self.hold is not None and self.hold.result is None:
            return [self.keyboard.score_key]
        if self.route is not None and self.route.drive is not None and self.route.drive.result is None:
            return ['2', 'w', 'f'] if self.route.state == 'collecting' else ['2', 's']
        return []

    def abort(self, reason):
        self.abort_reason = reason
        self.close(reason)
        return decision('stop', 'guard', reason)

    def park_fix(self, row):
        if row['inside_blue_zone'] is not True or row['position_source'] not in SCORE_HOLD_FIXES:
            return False
        x, z = row['position_x_m'], row['position_z_m']
        if x is None or z is None or self.home_anchor is None:
            return False
        px, pz = self.home_anchor
        return abs(-x - px) <= .25 and abs(z - pz) <= .20

    def score(self, row, captured, now):
        hold = self.hold
        if hold.error is not None:
            raise hold.error
        if hold.result is None:
            if (row['phase'] != self.hold_phase or row['blue_hub_lit'] is not True
                    or row['inside_blue_zone'] is False):
                hold.stop('scoring_window_closed')
            elif self.park_fix(row):
                hold.confirm(captured)
                # Near-empty looks different from a temporarily invisible hopper.
                fill = row['hopper_fill']
                if fill is not None and fill <= .075:
                    if self.empty_since is None:
                        self.empty_since = now
                    if now - self.empty_since >= .5 and now - hold.started >= 1.5:
                        hold.stop('hopper_empty')
                else:
                    self.empty_since = None
        if hold.result is None:
            return decision('shoot', 'executor', 'held_score_key')
        _, reason = hold.result
        if reason == 'focus_lost':
            return self.abort(reason)
        self.hold = None
        self.home_ready_since = now
        self.home_previous = None
        self.pending_score = reason in ('scoring_window_closed', 'stale_tracking')
        return decision('release_score', 'guard', reason)

    def pause_leg(self, departed, now, reason):
        self.route.stop(reason)
        if self.route.reason == 'focus_lost':
            return self.abort('focus_lost')
        if self.restarts >= 2:
            return self.abort(reason)
        self.recovery = (departed, now, reason)
        self.route.previous = None
        return decision('pause_drive', 'guard', reason)

    def recover(self, row, captured, now):
        leg, since, why = self.recovery
        if now - since > (8. if why == 'phase_unavailable' else 5.):
            return self.abort(f'{why}_recovery_timeout')
        if row['phase'] not in PLAYING_PHASES or row['position_source'] not in CAMERA_FIXES:
            self.route.previous = None
            return decision('wait', 'guard', 'reacquiring_lane')
        x, z = -row['position_x_m'], row['position_z_m']
        route = self.route
        if not route.in_lane(z) or not -1.85 <= x <= 7.8:
            return self.abort('recovery_pose_outside_lane')
        previous, route.previous = route.previous, (captured, x, z)
        if not still(previous, captured, x, z):
            return decision('wait', 'guard', 'reacquiring_stationary_pose')
        if leg == 'turnaround' or (leg == 'collecting' and x <= .35):
            route.state, route.turnaround_started = 'turnaround', captured
        elif leg == 'settling' or (leg == 'returning' and x >= 5.04):
            route.state, route.settle_started = 'settling', captured
        else:
            route.start_drive(self.keyboard, self.window, captured, x, z, outbound=leg == 'collecting')
            if route.drive is None:
                return decision('wait', 'guard', 'drive_keys_busy')
        route.reason = None
        self.restarts += 1
        self.recovery = None
        return decision('resume_route', 'fallback', why)

    def follow_route(self, row, network, captured, now):
        route = self.route
        previous = route.state
        if row['phase'] not in PLAYING_PHASES:
            return self.pause_leg(previous, now, 'phase_unavailable')
        if previous == 'collecting' and network is not None:
            fill = row['hopper_fill']
            inward = network['action'][0] < -.14
            if inward and (fill is None or fill >= .11):
                row = dict(row, collection_action='return')
            elif network['cmd']['intake'] or network['action'][0] > .10:
                row = dict(row, collection_action='collect')
        route.observe(self.keyboard, self.window, captured, row, row['inside_blue_zone'], row['blue_hub_lit'])
        if route.state == 'stopped':
            if route.reason == 'stale_tracking':
                return self.pause_leg(previous, now, route.reason)
            return self.abort(route.reason)
        if previous == 'collecting' and route.state == 'turnaround':
            if route.collection_exit == 'checkpoint_return':
                return decision('return', 'checkpoint', 'longitudinal_head')
            return decision('return', 'fallback', route.collection_exit or 'collection_pose_gap')
        if route.state == 'parked':
            self.home_anchor = route.park_anchor
            self.home_ready_since = now
            self.home_previous = None
            self.pending_score = True
            return decision('park', 'executor', 'return_pose_confirmed')
        if previous == 'returning' and route.state == 'settling':
            return decision('release_drive', 'executor', route.return_release['reason'])
        return decision(route.state, 'executor', 'committed_bump_lane')

    def choose_home(self, row, network, captured, now):
        if row['phase'] not in PLAYING_PHASES or network is None:
            self.home_previous = None
            return decision('wait', 'guard', 'waiting_for_match_observation')
        strong = row['position_source'] in CAMERA_FIXES
        anchored = self.park_fix(row)
        if row['inside_blue_zone'] is not True or not (strong or anchored):
            self.home_previous = None
            return decision('wait', 'guard', 'waiting_for_home_pose')
        x, z = -row['position_x_m'], row['position_z_m']
        max_x = 7.8 if self.home_anchor is not None else 7.20
        if not (5.10 <= x <= max_x and 1.18 <= abs(z) <= 1.90):
            self.home_previous = None
            return decision('wait', 'guard', 'outside_calibrated_bump_start')
        if self.home_anchor is None and not row['chassis_visible']:
            return decision('wait', 'guard', 'waiting_for_4414_chassis')
        if self.home_anchor is not None and not anchored:
            self.home_previous = None
            return decision('wait', 'guard', 'park_anchor_mismatch')
        previous, self.home_previous = self.home_previous, (captured, x, z)
        if not still(previous, captured, x, z):
            return decision('wait', 'guard', 'waiting_for_settled_pose')
        if self.home_ready_since is None:
            self.home_ready_since = now
        self.home_anchor = (x, z) if self.home_anchor is None else self.home_anchor
        waited = now - self.home_ready_since
        fill = row['hopper_fill']
        has_fuel = self.pending_score and (fill is None or fill > .075)
        if has_fuel:
            if row['blue_hub_lit'] is not True:
                return decision('wait', 'guard', 'loaded_with_hub_closed')
            shoot = network['cmd']['shoot']
            if not shoot and waited < 1.25:
                return decision('wait', 'checkpoint', 'waiting_for_shoot_head')
            if self.keyboard.score_key_down():
                return decision('wait', 'guard', 'score_key_busy')
            self.hold = KeyHold(self.keyboard, self.window, self.keyboard.score_event, 10., captured)
            self.hold_phase, self.empty_since = row['phase'], None
            return (decision('shoot', 'checkpoint', 'shoot_head') if shoot
                    else decision('shoot', 'fallback', 'loaded_open_hub_timeout'))

        if not strong:
            return decision('wait', 'guard', 'waiting_for_strong_departure_pose')
        collect = network['cmd']['intake'] or network['action'][0] > .12
        if not collect and waited < 1.25:
            return decision('wait', 'checkpoint', 'waiting_for_intake_or_outward_motion')
        route = BumpReturn(-1, collect_first=True, verify_cycle=True, pilot=self.brake,
                           staging_anchor=self.home_anchor)
        route.previous = previous
        route.observe(self.keyboard, self.window, captured, dict(row, cycle_start_block=None, chassis_visible=True),
                      row['inside_blue_zone'], row['blue_hub_lit'])
        if route.state != 'collecting':
            return decision('wait', 'guard', 'drive_keys_busy')
        self.route = route
        self.restarts = 0
        return (decision('collect', 'checkpoint', 'intake_or_outward_head') if collect
                else decision('collect', 'fallback', 'home_wait_timeout'))

    def observe(self, row, network, captured):
        now = time.monotonic()
        if self.keyboard.foreground() != self.window:
            return self.abort('focus_lost')
        if now - captured > MAX_FRAME_AGE:
            self.home_previous = None
            return decision('wait', 'guard', 'stale_frame')
        if self.hold is not None:
            return self.score(row, captured, now)
        if self.recovery is not None:
            return self.recover(row, captured, now)
        if self.route is not None and self.route.state != 'parked':
            return self.follow_route(row, network, captured, now)
        return self.choose_home(row, network, captured, now)

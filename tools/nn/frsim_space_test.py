"""Drive and score one armed 4414 practice route on Windows."""

import ctypes
import threading
import time

from frsim_braking import TARGET_STOP_X


VK_F8 = 0x77
SCORE_KEYS = {'space': 0x20, 'h': 0x48}
RETURN_KEYS = (ord('2'), ord('S'))
COLLECT_KEYS = (ord('2'), ord('W'), ord('F'))
CYCLE_KEYS = RETURN_KEYS + (ord('W'), ord('F'))
KEY_LABELS = {ord(key.upper()): key for key in '123wasdfhjlovrb'} | {0x20: 'space', 0x08: 'backspace'}
# Keys the trainer presses outside a match (Enter on the results screen) still need a name in the log.
EVENT_LABELS = KEY_LABELS | {0x0D: 'enter'}
INPUT_KEYBOARD = 1
KEY_UP, SCAN_CODE = 0x0002, 0x0008
PULSE_SECONDS = .35
MAX_FRAME_AGE = .5
MAX_CONFIRMATION_GAP = .75
DRIVE_CONFIRMATION_GAP = .45
ONE_TAG_FOLLOW_SECONDS = .65
PLAYING_PHASES = {'auto', 'transition', 'shift1', 'shift2', 'shift3', 'shift4', 'endgame'}
CAMERA_FIXES = {'multiple_tags', 'adjusted_camera'}
SCORE_HOLD_FIXES = CAMERA_FIXES | {'one_tag'}


class KeyboardInput(ctypes.Structure):
    _fields_ = [('key', ctypes.c_uint16), ('scan', ctypes.c_uint16),
                ('flags', ctypes.c_uint32), ('time', ctypes.c_uint32),
                ('extra_info', ctypes.c_size_t)]


class MouseInput(ctypes.Structure):
    _fields_ = [('dx', ctypes.c_int32), ('dy', ctypes.c_int32),
                ('data', ctypes.c_uint32), ('flags', ctypes.c_uint32),
                ('time', ctypes.c_uint32), ('extra_info', ctypes.c_size_t)]


class InputEvent(ctypes.Union):
    # The mouse member determines the size and alignment of the Win32 INPUT union.
    _fields_ = [('keyboard', KeyboardInput), ('mouse', MouseInput)]


class Input(ctypes.Structure):
    _fields_ = [('kind', ctypes.c_uint32), ('event', InputEvent)]


class WindowsKeyboard:
    def __init__(self, score_key='space', on_event=None):
        self.score_key = score_key
        self.on_event = on_event
        self.user32 = ctypes.WinDLL('user32', use_last_error=True)
        self.user32.GetForegroundWindow.argtypes = ()
        self.user32.GetForegroundWindow.restype = ctypes.c_void_p
        self.user32.GetWindowTextW.argtypes = (ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int)
        self.user32.GetWindowTextW.restype = ctypes.c_int
        self.user32.GetAsyncKeyState.argtypes = (ctypes.c_int,)
        self.user32.GetAsyncKeyState.restype = ctypes.c_int16
        self.user32.MapVirtualKeyW.argtypes = (ctypes.c_uint, ctypes.c_uint)
        self.user32.MapVirtualKeyW.restype = ctypes.c_uint
        self.user32.SendInput.argtypes = (ctypes.c_uint, ctypes.POINTER(Input), ctypes.c_int)
        self.user32.SendInput.restype = ctypes.c_uint
        self.scans = {}

    def foreground(self):
        handle = self.user32.GetForegroundWindow()
        if not handle:
            return None
        title = ctypes.create_unicode_buffer(512)
        self.user32.GetWindowTextW(handle, title, len(title))
        return handle, title.value

    def key_down(self, key):
        return self.user32.GetAsyncKeyState(key) < 0

    def score_key_down(self):
        return self.key_down(SCORE_KEYS[self.score_key])

    def key_events(self, keys, flags):
        events = (Input * len(keys))()
        for index, key in enumerate(keys):
            if key not in self.scans:
                self.scans[key] = self.user32.MapVirtualKeyW(key, 0)
            scan = self.scans[key]
            if not scan:
                raise OSError(f'Windows could not map virtual key {key:#x}')
            keyboard = KeyboardInput(0, scan, SCAN_CODE | flags, 0, 0)
            events[index] = Input(INPUT_KEYBOARD, InputEvent(keyboard=keyboard))
        if self.user32.SendInput(len(events), events, ctypes.sizeof(Input)) != len(events):
            raise OSError(f'Windows rejected game input (Win32 error {ctypes.get_last_error()})')
        if self.on_event is not None:
            self.on_event([EVENT_LABELS.get(key, f'vk_{key:#04x}') for key in keys], not bool(flags & KEY_UP))

    def score_event(self, flags):
        self.key_events((SCORE_KEYS[self.score_key],), flags)

    def return_event(self, flags):
        self.key_events(RETURN_KEYS[::-1] if flags & KEY_UP else RETURN_KEYS, flags)

    def collect_event(self, flags):
        self.key_events(COLLECT_KEYS[::-1] if flags & KEY_UP else COLLECT_KEYS, flags)


class KeyHold:
    def __init__(self, keyboard, window, event, seconds, captured, *, gap=MAX_CONFIRMATION_GAP):
        self.keyboard = keyboard
        self.window = window
        self.event = event
        self.gap = gap
        self.stop_requested = threading.Event()
        self.stop_reason = 'capture_ended'
        self.result = None
        self.error = None
        self.confirm(captured)
        self.worker = threading.Thread(target=self.release_when_due, daemon=True)
        try:
            self.event(0)
            self.started = time.monotonic()
            self.deadline = self.started + seconds
            self.worker.start()
        except BaseException:
            self.stop_requested.set()
            self.event(KEY_UP)
            raise

    def confirm(self, captured):
        self.fresh_until = captured + self.gap

    def wait_for_release(self):
        while not self.stop_requested.is_set():
            now = time.monotonic()
            remaining = self.deadline - now
            freshness = self.fresh_until - now
            if remaining <= 0:
                return 'duration'
            if freshness <= 0:
                return 'stale_tracking'
            if self.keyboard.foreground() != self.window:
                return 'focus_lost'
            self.stop_requested.wait(min(.025, remaining, freshness))
        return self.stop_reason

    def release_when_due(self):
        reason = 'input_error'
        try:
            reason = self.wait_for_release()
        except OSError as error:
            self.error = error
        finally:
            try:
                self.event(KEY_UP)
            except OSError as error:
                self.error = error
            self.result = (time.monotonic() - self.started, reason)

    def stop(self, reason):
        self.stop_reason = reason
        self.stop_requested.set()
        self.worker.join()
        if self.error is not None:
            raise self.error


class BumpReturn:
    """Use one BUMP lane for the return and an optional trip to midfield."""

    def __init__(self, side_sign, *, require_return=False, collect_first=False, verify_cycle=False, pilot=None,
                 staging_anchor=None):
        self.side_sign = side_sign
        self.require_return = require_return
        self.collect_first = collect_first
        self.verify_cycle = verify_cycle
        self.pilot = pilot
        self.staging_anchor = staging_anchor
        self.state = 'staging'
        self.previous = None
        self.drive = None
        self.start = None
        self.turnaround_started = None
        self.settle_started = None
        self.reason = None
        self.last_strong = None
        self.pose_guard = None
        self.park_anchor = None
        self.collection_pose_gap = False
        self.collection_exit = None
        self.return_decision = None
        self.return_release = None

    def stop(self, reason):
        if self.drive is not None:
            self.drive.stop(reason)
            reason = self.drive.result[1]
            self.drive = None
        if self.state not in ('parked', 'stopped'):
            self.state, self.reason = 'stopped', reason

    def start_drive(self, keyboard, window, captured, x, z, *, outbound=False):
        manual_keys = CYCLE_KEYS if self.collect_first else RETURN_KEYS
        if any(keyboard.key_down(key) for key in manual_keys):
            return
        event = keyboard.collect_event if outbound else keyboard.return_event
        seconds = 6.0 if self.collect_first else 4.5
        self.drive = KeyHold(keyboard, window, event, seconds, captured, gap=DRIVE_CONFIRMATION_GAP)
        self.start = (captured, x, z)
        self.state = 'collecting' if outbound else 'returning'

    def finish_drive(self, state, reason):
        self.drive.stop(reason)
        released_because = self.drive.result[1]
        self.drive = None
        self.previous = None
        if released_because == reason:
            self.state = state
        else:
            self.state, self.reason = 'stopped', released_because

    def in_lane(self, z):
        return abs(z - self.start[2]) <= .45 and 1.0 <= abs(z) <= 2.13

    def near_park(self, row, inside, anchor):
        if anchor is None or not inside or row['position_source'] not in SCORE_HOLD_FIXES:
            return False
        x, z = row.get('position_x_m'), row.get('position_z_m')
        if x is None or z is None:
            return False
        px, pz = anchor
        x *= self.side_sign
        return 5.04 <= x <= 7.8 and abs(x - px) <= .25 and abs(z - pz) <= .20

    def parked_pose(self, row, inside):
        return self.near_park(row, inside, self.park_anchor)

    def predict_return(self, row, x, speed):
        if self.pilot is None or speed is None:
            return None
        age = row.get('frame_age_ms')
        return self.pilot.stop_x(x, speed, age / 1000) if age is not None else None

    def observe(self, keyboard, window, captured, row, inside, hub_lit):
        self.pose_guard = None
        self.return_decision = None
        if self.state == 'stopped':
            return False
        if self.drive is not None and self.drive.result is not None:
            self.stop(self.drive.result[1])
            return False
        if self.state == 'turnaround' and captured - self.turnaround_started >= 2.5:
            self.stop('turnaround_timeout')
            return False
        if self.state == 'settling' and captured - self.settle_started >= 3.0:
            self.stop('return_pose_unconfirmed')
            return False

        source = row['position_source']
        x, z = row.get('position_x_m'), row.get('position_z_m')
        strong = source in CAMERA_FIXES
        follow = (source == 'one_tag' and self.drive is not None and self.previous is not None
                  and self.last_strong is not None and captured - self.last_strong <= ONE_TAG_FOLLOW_SECONDS)
        parked_fix = self.state == 'parked' and self.parked_pose(row, inside)
        if ((self.state == 'parked' and self.park_anchor is not None and not parked_fix)
                or (self.state == 'staging' and self.staging_anchor is not None
                    and not self.near_park(row, inside, self.staging_anchor))):
            self.pose_guard = 'park_anchor_mismatch'
            self.previous = None
            return False
        if (not strong and not follow and not parked_fix) or x is None or z is None:
            if (self.verify_cycle and source == 'recent_tags' and self.state == 'collecting'
                    and self.previous is not None and self.previous[0] == self.last_strong
                    and captured - self.previous[0] <= DRIVE_CONFIRMATION_GAP
                    and -.20 <= self.previous[1] <= 1.25):
                # Let the chassis stop near the pickup line while tags come
                # back into view. Reversing still requires two strong poses.
                self.finish_drive('turnaround', 'collection_pose_gap')
                self.turnaround_started = captured
                self.collection_pose_gap = True
            self.previous = None
            return False  # The drive's watchdog releases if fresh fixes stop arriving.

        x *= self.side_sign
        if self.drive is not None and self.previous is not None:
            then, px, pz = self.previous
            span = .26 + 3.3 * (captured - then)
            if (x - px) ** 2 + (z - pz) ** 2 > span ** 2:
                self.pose_guard = 'position_jump'
                self.previous = None
                return False
        previous_strong = self.previous is not None and self.previous[0] == self.last_strong
        if strong:
            self.last_strong = captured
        self.pose_guard = 'calibrated' if strong else 'one_tag_continuity'
        if not strong and parked_fix:
            self.pose_guard = 'park_anchor'
        previous, self.previous = self.previous, (captured, x, z)
        still_gap = .60 if self.verify_cycle and self.state in ('staging', 'parked') else DRIVE_CONFIRMATION_GAP
        still = (previous is not None and captured - previous[0] <= still_gap
                 and abs(x - previous[1]) <= .13 and abs(z - previous[2]) <= .13)
        hub_ready = hub_lit is True and row['phase'] in PLAYING_PHASES
        # An automatic return can coast deep into the alliance zone before settling.
        ready_to_score = still and inside is True and 5.04 <= x <= 7.8

        if self.state == 'staging':
            if not still or not row['chassis_visible']:
                return False
            in_start_lane = 1.18 <= abs(z) <= 1.90
            if self.collect_first:
                start_x = 5.10 if self.verify_cycle else 5.20
                max_x = 7.8 if self.staging_anchor is not None else 7.20
                window_ready = (row.get('cycle_start_block', 'clock_unreadable') is None if self.verify_cycle
                                else row['phase'] in PLAYING_PHASES)
                if inside is True and start_x <= x <= max_x and in_start_lane and window_ready:
                    self.start_drive(keyboard, window, captured, x, z, outbound=True)
                return False
            if ready_to_score and not self.require_return:
                self.state = 'parked'
                return hub_ready and row['shoot_window']
            if hub_ready and 1.30 <= x <= 2.95 and in_start_lane:
                self.start_drive(keyboard, window, captured, x, z)
            return False

        if self.state == 'turnaround':
            if not self.in_lane(z) or not -1.9 <= x <= (1.25 if self.collection_pose_gap else .70):
                self.stop('left_collection_area')
            elif still:
                if self.collection_pose_gap and x > .35:
                    self.stop('collection_depth_unconfirmed')
                else:
                    self.start_drive(keyboard, window, captured, x, z)
            return False

        if self.state == 'settling':
            if not self.in_lane(z):
                self.stop('left_bump_lane')
            elif ready_to_score:
                self.state = 'parked'
                self.park_anchor = (x, z)
            elif still and x < 5.04 and captured - self.settle_started >= .9:
                self.stop('return_stopped_short')
            return False

        if self.drive is not None:
            start_time, start_x, _ = self.start
            outbound = self.state == 'collecting'
            collection = row.get('collection_action')
            learned_exit = collection == 'return' and x <= .55
            last_pickup_x = -.48 if collection == 'collect' else .20
            progress = start_x - x if outbound else x - start_x
            # In v52 the chassis continued well past the first safe position
            # after releasing S. Release earlier when two strong poses show
            # it already moving home fast. Confirm the parked pose separately.
            speed = estimate = None
            if not outbound and strong and previous_strong:
                period = captured - previous[0]
                if 0 < period <= DRIVE_CONFIRMATION_GAP:
                    speed = (x - previous[1]) / period
                    if .10 <= period <= .30:
                        estimate = self.predict_return(row, x, speed)
            home = inside is True and x >= (5.04 if self.verify_cycle else 5.15)
            model_release = estimate is not None and estimate >= TARGET_STOP_X
            scripted_release = self.verify_cycle and speed is not None and speed >= 2.8 and x >= 4.65
            release_reason = None
            if home:
                release_reason = 'home_limit'
            elif model_release:
                release_reason = 'predicted_stop'
            elif estimate is None and scripted_release:
                release_reason = 'scripted_release'
            if not self.in_lane(z):
                self.stop('left_bump_lane')
            elif progress < -.24:
                self.stop('drive_direction_mismatch')
            elif captured - start_time >= 1.35 and progress < .23:
                self.stop('collection_not_advancing' if outbound else 'return_not_advancing')
            elif outbound and (learned_exit or x <= last_pickup_x):
                self.collection_exit = 'checkpoint_return' if learned_exit else 'pickup_limit'
                self.finish_drive('turnaround', self.collection_exit if collection else 'reached_fuel')
                self.turnaround_started = captured
            elif not outbound and release_reason:
                self.finish_drive('settling' if self.verify_cycle else 'parked', 'released_at_home')
                self.settle_started = captured
            else:
                self.drive.confirm(captured)
            if not outbound and (self.pilot is not None or self.state == 'settling'):
                self.return_decision = {
                    'x_home_m': x,
                    'speed_mps': round(speed, 3) if speed is not None else None,
                    'stop_x_home_m': round(estimate, 3) if estimate is not None else None,
                    'proposed': None if estimate is None else 'release' if model_release else 'keep_driving',
                    'executed': {'stopped': 'abort', 'settling': 'release'}.get(self.state, 'keep_driving'),
                    'reason': self.reason or release_reason or ('model' if estimate is not None else 'scripted'),
                }
                if self.state == 'settling':
                    self.return_release = self.return_decision
            return False

        return ready_to_score and hub_ready and row['shoot_window']


class SpaceTest:
    def __init__(self, keyboard, window_title, hold_seconds=PULSE_SECONDS, *, auto_return=False,
                 alliance='red', require_return=False, auto_cycle=False, audit_inputs=False, pilot=None,
                 repeat=False):
        self.keyboard = keyboard
        self.window_title = window_title.strip().casefold()
        self.hold_seconds = hold_seconds
        self.auto_return = auto_return
        self.auto_cycle = auto_cycle
        self.require_return = require_return
        self.alliance = alliance
        self.audit_inputs = audit_inputs
        self.pilot = pilot
        self.repeat = repeat
        self.zone_key = f'inside_{alliance}_zone'
        self.hub_key = f'{alliance}_hub_lit'
        self.route = None
        self.captured = 0.
        self.arm_key_was_down = False
        self.hold = None
        self.hold_phase = None
        self.capture_keys = None
        self.capture_requested = []
        self.focus_ok = False
        self.abort_reason = None
        self.armed_window = None
        self.disarm()

    @property
    def sent(self):
        return self.hold is not None

    @property
    def holding(self):
        return self.hold is not None and self.hold.result is None

    @property
    def release_result(self):
        return self.hold.result if self.hold is not None else None

    @property
    def route_aborted(self):
        return self.route is not None and (self.route.state == 'stopped' or self.abort_reason is not None)

    def requested_keys(self):
        if self.holding:
            return [self.keyboard.score_key]
        if self.route and self.route.drive and self.route.drive.result is None:
            keys = COLLECT_KEYS if self.route.state == 'collecting' else RETURN_KEYS
            return [KEY_LABELS[key] for key in keys]
        return []

    def close(self):
        try:
            if self.hold is not None:
                self.hold.stop('capture_ended')
        finally:
            if self.route is not None:
                self.route.stop('capture_ended')

    def stage_next(self):
        """Reuse the original arming and the last confirmed park for the next cycle."""
        if self.abort_reason is not None:
            return self.abort_reason
        if self.release_result is None or self.release_result[1] not in ('duration', 'scoring_window_closed'):
            return 'shot_incomplete'
        if not self.focus_ok or self.keyboard.foreground() != self.hold.window:
            return 'focus_lost'
        if self.keyboard.key_down(VK_F8):
            return 'disarmed'
        anchor = self.route.park_anchor
        if anchor is None or anchor[0] < 5.10 or not 1.18 <= abs(anchor[1]) <= 1.90:
            return 'park_outside_start_lane'
        self.armed_window = self.hold.window
        self.hold = None
        self.hold_phase = None
        self.route = BumpReturn(self.route.side_sign, collect_first=True, verify_cycle=True, pilot=self.pilot,
                                staging_anchor=anchor)
        return None

    def disarm(self, reason='disarmed'):
        if self.armed_window is not None and self.hold is None:
            self.abort_reason = reason
        if self.route is not None:
            self.route.stop(reason)
        self.armed_window = None
        self.seen_outside = False
        self.previous_fresh = False

    def before_capture(self, captured):
        self.captured = captured
        if self.route is not None:
            self.route.return_decision = None
        window = self.keyboard.foreground()
        target = self.armed_window or (self.hold.window if self.hold else window)
        self.focus_ok = bool(window and window == target and self.window_title in window[1].casefold())
        if self.audit_inputs:
            keys = set(CYCLE_KEYS) | {SCORE_KEYS[self.keyboard.score_key]}
            self.capture_requested = self.requested_keys()
            self.capture_keys = ([KEY_LABELS[key] for key in sorted(keys) if self.keyboard.key_down(key)]
                                 if self.focus_ok else None)
        if (self.sent and not self.holding and not self.repeat) or (self.audit_inputs and self.route_aborted):
            return False
        arm_pressed = self.keyboard.key_down(VK_F8)
        toggled = arm_pressed and not self.arm_key_was_down
        self.arm_key_was_down = arm_pressed
        if self.hold is not None:
            if window != self.hold.window:
                reason = 'focus_lost'
            elif toggled:
                reason = 'disarmed'
            else:
                return False
            if self.holding:
                self.hold.stop(reason)
            else:
                self.abort_reason = reason
            return False
        if self.armed_window is not None and window != self.armed_window:
            self.disarm('focus_lost')
            if self.audit_inputs:
                return False
        if toggled:
            if self.armed_window is not None:
                self.disarm()
            elif window and self.window_title in window[1].casefold():
                self.armed_window = window
                self.abort_reason = None
                if self.auto_return or self.auto_cycle:
                    self.route = BumpReturn(1 if self.alliance == 'red' else -1, require_return=self.require_return,
                                            collect_first=self.auto_cycle,
                                            verify_cycle=self.auto_cycle and self.audit_inputs, pilot=self.pilot)
                return True
            elif self.audit_inputs:
                self.abort_reason = 'window_title_mismatch'
        return False

    def observe(self, row, *, score_ready=True):
        inside = row[self.zone_key]
        hub_lit = row[self.hub_key]
        phase = row['phase']
        if self.hold is not None:
            if self.hold.error is not None:
                raise self.hold.error
            if self.holding:
                score_fix = (self.route.parked_pose(row, inside) if self.audit_inputs
                             else row['position_source'] in SCORE_HOLD_FIXES)
                if time.monotonic() - self.captured > MAX_FRAME_AGE:
                    self.hold.stop('stale_tracking')
                elif inside is False or hub_lit is False or (phase is not None and phase != self.hold_phase):
                    self.hold.stop('scoring_window_closed')
                elif inside is True and hub_lit is True and phase == self.hold_phase and score_fix:
                    self.hold.confirm(self.captured)
            return False
        if self.armed_window is None:
            return False
        if self.keyboard.foreground() != self.armed_window:
            self.disarm('focus_lost')
            return False
        if time.monotonic() - self.captured > MAX_FRAME_AGE:
            self.previous_fresh = False
            return False

        fresh = row['position_source'] in CAMERA_FIXES
        if fresh and inside is False:
            self.seen_outside = True
        if self.route is None:
            ready = self.seen_outside
        else:
            drive = self.route.drive
            if (self.audit_inputs and drive is not None and drive.result is None and self.capture_keys is not None
                    and self.captured - drive.started > .26):
                expected = {'w', 'f'} if self.route.state == 'collecting' else {'s'}
                if not expected.issubset(self.capture_keys):
                    self.route.stop('drive_key_not_held')
                    return False
            ready = self.route.observe(self.keyboard, self.armed_window, self.captured, row, inside, hub_lit)
            fresh |= self.route.pose_guard == 'park_anchor'
        should_press = score_ready and ready and self.previous_fresh and fresh and row['shoot_window']
        self.previous_fresh = fresh
        if not should_press or self.keyboard.score_key_down():
            return False
        self.hold = KeyHold(self.keyboard, self.armed_window, self.keyboard.score_event,
                            self.hold_seconds, self.captured)
        self.hold_phase = phase
        self.disarm()
        return True

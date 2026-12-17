"""Actuate the policy's continuously updated keyboard commands."""

import math
import threading
import time

from frsim_space_test import KEY_LABELS, KEY_UP, PLAYING_PHASES


KEY_CODES = {label: code for code, label in KEY_LABELS.items()}
CONTROL_AGE = .42
# After the camera flips, a robot still without a pose turns in place to bring field tags into view.
TAG_SEARCH_AFTER = 2.6
TAG_SEARCH_TURN = .5
# At midfield the follow camera, 3.7 m behind the robot, is inside a HUB's net and can't read a field tag; the flipped
# camera is in the other HUB's. Two of 40 matches stood there from 0:03 of AUTO to the end (71 and 80 points). So a
# robot that loses its position there drives out to the nearer side first: past 1.2 m the tags read again.
NET_AHEAD, NET_BEHIND, NET_SIDE = .9, 2.8, 1.3
NET_EXIT_STICK, NET_EXIT_S = .65, 1.3
# FRSim ignores a translation stick under about 0.15, and a robot at rest needs about 0.3 to start:
# in 12 replays of live matches 96 of 120 starts at 0.2 went nowhere. One AUTO pushed at 0.21 for
# 20 s under the starting TRENCH without moving. A small command to a resting robot is raised to this.
DRIVE_BREAKAWAY = .30
DRIVE_DEADBAND = .15
RESTING_SPEED = .25
# A drive stick up to this much does nothing, and the rest is the robot's speed (frsim-controls.mjs STICK_DEADBAND).
STICK_REST = .12
# How often the sticks move while they glide, and how often the inputs are looked after otherwise.
GLIDE_TICK, WATCH_TICK = .008, .018


def breakaway(pad, velocity):
    """The gamepad command with a translation between FRSim's deadband and its breakaway raised to the
    breakaway when the robot is (nearly) at rest; otherwise unchanged."""
    if not pad:
        return pad
    size = math.hypot(pad['forward'], pad['right'])
    speed = math.hypot(*velocity) if velocity else 0.
    if not DRIVE_DEADBAND <= size < DRIVE_BREAKAWAY or speed >= RESTING_SPEED:
        return pad
    scale = DRIVE_BREAKAWAY / size
    return {**pad, 'forward': pad['forward'] * scale, 'right': pad['right'] * scale}


def glided(sent, goal, dt):
    """The pad dt seconds on from `sent`, its drive stick on its way to `goal` by goal['glide_s'] (a time constant) in robot
    speed, as a thumb moves and not in one jump: FRSim's 4414 stops firing while its velocity changes, and a driver that
    chooses six times a second jerked it 54 times a match while it shot, where the players do 10 times (2026-12-17). The
    simulator glides by the same law (frsim-live-flaws.mjs drive). Turning, the triggers and the rest act at once."""
    def speed(pad):
        size = math.hypot(pad['right'], pad['forward'])
        share = max(0., size - STICK_REST) / (1 - STICK_REST) / size if size else 0.
        return pad['right'] * share, pad['forward'] * share

    share = 1 - math.exp(-max(0., dt) / goal['glide_s'])
    right, forward = (a + share * (b - a) for a, b in zip(speed(sent), speed(goal)))
    size = math.hypot(right, forward)
    stick = (STICK_REST + (1 - STICK_REST) * size) / size if size >= .01 else 0.
    return {**goal, 'right': right * stick, 'forward': forward * stick}


TURN_BURST_MIN = .064
PAD_REFRESH = .14
# When a late frame lets the input lease expire, the sticks are released at once but the score and intake
# triggers stay held this much longer. FRSim's 4414 needs ~1.2 s of trigger before it fires again. In one
# 2026-12-09 match the lease expired 16 times, each time dropping the trigger or the intake; 5 of those
# came in AUTO at the centre pile.
BUTTON_GRACE = .6


def game_window_matches(armed, foreground, title):
    return (foreground is not None and foreground[0] == armed[0]
            and title.casefold() in foreground[1].casefold())


class VirtualXbox:
    def __init__(self):
        try:
            import vgamepad
            self.device = vgamepad.VX360Gamepad()
        except (ImportError, OSError, AssertionError, RuntimeError) as error:
            if isinstance(error, ModuleNotFoundError) and error.name == 'vgamepad':
                detail = 'Install the vgamepad Python package with "python -m pip install vgamepad".'
            elif 'VIGEM_ERROR_BUS_NOT_FOUND' in str(error):
                detail = (
                    'VIGEM_ERROR_BUS_NOT_FOUND. Install the ViGEmBus Windows driver with '
                    '"winget install --id ViGEm.ViGEmBus --exact --source winget --version 1.22.0". '
                    'Restart Windows if prompted, then retry the match.'
                )
            else:
                detail = str(error) or type(error).__name__
            raise RuntimeError(f'Could not initialize a virtual Xbox 360 controller. {detail}') from error
        self.left_bumper = vgamepad.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_SHOULDER
        self.a_button = vgamepad.XUSB_BUTTON.XUSB_GAMEPAD_A

    def apply(self, state):
        try:
            self.device.reset()
            if state is not None:
                self.device.left_joystick_float(x_value_float=state['right'], y_value_float=state['forward'])
                self.device.right_joystick_float(x_value_float=-state['turn'], y_value_float=0.)
                self.device.left_trigger_float(value_float=float(state['intake']))
                self.device.right_trigger_float(value_float=float(state['score']))
                if state['outtake']:
                    self.device.press_button(button=self.left_bumper)
            self.device.update()
        except (AssertionError, OSError) as error:
            raise OSError('Virtual Xbox input update failed') from error


    def press_a(self, seconds=.12):
        """Tap A with the sticks centred. FRSim's menus treat A as confirm."""
        try:
            self.device.reset()
            self.device.press_button(button=self.a_button)
            self.device.update()
            time.sleep(seconds)
            self.device.release_button(button=self.a_button)
            self.device.update()
        except (AssertionError, OSError) as error:
            raise OSError('Virtual Xbox input update failed') from error


class InputLease:
    """Own the pressed keys and release them even if capture or inference stalls."""

    def __init__(self, keyboard, window, title=None, gamepad=None):
        self.keyboard, self.window = keyboard, window
        self.title = title or window[1]
        self.gamepad = gamepad
        self.gamepad_state = None
        self.gamepad_updated = -math.inf
        self.goal = None        # the pad the sticks are gliding to, and when they last moved
        self.glided_at = 0.
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.pressed = set()
        self.deadline = 0.
        self.turn_deadline = 0.
        self.failure = None
        self.expired = False
        self.turn_key_s = dict.fromkeys(('j', 'l'), 0.)
        self.turn_updated = time.monotonic()
        self.worker = threading.Thread(target=self.watch, daemon=True)
        self.worker.start()

    def count_turn_keys(self):
        now = time.monotonic()
        for key in self.pressed & self.turn_key_s.keys():
            self.turn_key_s[key] += now - self.turn_updated
        if self.gamepad_state is not None:
            turn = self.gamepad_state['turn']
            self.turn_key_s['j' if turn >= 0 else 'l'] += (now - self.turn_updated) * abs(turn)
        self.turn_updated = now

    def apply(self, wanted, gamepad=None):
        self.count_turn_keys()
        up = self.pressed - wanted
        down = wanted - self.pressed
        if up:
            self.keyboard.key_events([KEY_CODES[key] for key in sorted(up)], KEY_UP)
            self.pressed -= up
        if self.gamepad_state is not None and gamepad is None:
            self.gamepad.apply(None)
            self.gamepad_state = None
        if down:
            # Record attempted presses too, so a partial SendInput failure still gets a key up.
            self.pressed |= down
            self.keyboard.key_events([KEY_CODES[key] for key in sorted(down)], 0)
        if (self.gamepad is not None and gamepad is not None
                and (gamepad != self.gamepad_state or time.monotonic() - self.gamepad_updated >= PAD_REFRESH)):
            self.gamepad_state = gamepad
            self.gamepad.apply(gamepad)
            self.gamepad_updated = time.monotonic()

    def watch(self):
        try:
            while not self.done.wait(GLIDE_TICK if self.goal else WATCH_TICK):
                with self.lock:
                    if not game_window_matches(self.window, self.keyboard.foreground(), self.title):
                        self.failure = 'focus_lost'
                        break
                    now = time.monotonic()
                    if self.goal is not None and self.gamepad_state is not None and now < self.deadline:
                        self.apply(self.pressed, glided(self.gamepad_state, self.goal, now - self.glided_at))
                        self.glided_at = now
                    if (self.pressed or self.gamepad_state is not None) and now >= self.deadline:
                        self.goal = None
                        pad = self.gamepad_state
                        if pad is not None and (pad['score'] or pad['intake']) and now < self.deadline + BUTTON_GRACE:
                            still = {**pad, 'forward': 0., 'right': 0., 'turn': 0.}
                            if pad != still or self.pressed:
                                self.apply(set(), still)
                                self.expired = True
                        else:
                            self.apply(set())
                            self.expired = True
                    elif self.pressed & {'j', 'l'} and now >= self.turn_deadline:
                        self.apply(self.pressed - {'j', 'l'}, self.gamepad_state)
        except OSError:
            self.failure = 'input_error'
        finally:
            with self.lock:
                try:
                    self.apply(set())
                except OSError:
                    self.failure = 'input_release_error'

    def set(self, keys, captured, *, pulse=0., duration=CONTROL_AGE, gamepad=None):
        with self.lock:
            if self.failure or self.done.is_set():
                return False
            if not game_window_matches(self.window, self.keyboard.foreground(), self.title):
                self.failure = 'focus_lost'
                self.apply(set())
                return False
            now = time.monotonic()
            self.deadline = min(captured + CONTROL_AGE, now + duration)
            self.turn_deadline = min(self.deadline, now + pulse)
            if now < self.deadline:
                glides = gamepad is not None and gamepad.get('glide_s') and self.gamepad_state is not None
                if glides:
                    gamepad, goal = glided(self.gamepad_state, gamepad, now - self.glided_at if self.goal else 0.), gamepad
                    self.goal, self.glided_at = goal, now
                else:
                    self.goal = None
                self.apply(set(keys), gamepad)
            else:
                self.goal = None
                self.apply(set())
            return bool(self.pressed or self.gamepad_state is not None)

    def close(self):
        self.done.set()
        self.worker.join()

    def keys(self):
        with self.lock:
            keys = self.pressed.copy()
            pad = self.gamepad_state
            if pad is not None:
                for axis, positive, negative in (('forward', 'w', 's'), ('right', 'd', 'a'), ('turn', 'j', 'l')):
                    if abs(pad[axis]) >= .06:
                        keys.add(positive if pad[axis] > 0 else negative)
                keys.update(key for signal, key in (('intake', 'f'), ('score', 'space'), ('outtake', 'o')) if pad[signal])
            return sorted(keys)

    def turn_seconds(self):
        with self.lock:
            self.count_turn_keys()
            return self.turn_key_s.copy()

    def consume_expired(self):
        with self.lock:
            expired, self.expired = self.expired, False
            return expired


class MatchDrive:
    def __init__(self, keyboard, window, fps, *, solo_feed=False, window_title=None, gamepad=None):
        self.lease = InputLease(keyboard, window, window_title or window[1], gamepad)
        self.period = 1 / fps
        self.solo_feed = solo_feed
        self.lost_at = None
        self.last_flip = -float('inf')
        self.flips = 0
        self.last_turn = 0.
        self.turn_residual = 0.
        self.use_gamepad = gamepad is not None
        self.starting_motion = None
        self.last_pose = None       # (time, x, z, z velocity, which way along x the camera looked)

    @property
    def abort_reason(self):
        return self.lease.failure

    def close(self, _reason):
        self.lease.close()

    def keys(self):
        return self.lease.keys()

    def turn_seconds(self):
        return self.lease.turn_seconds()

    def stalled_at_trench_start(self, row, controls, captured):
        pad = controls.get('gamepad')
        plan = controls.get('solo_plan') or {}
        keyboard = controls.get('keyboard') or {}
        x, z = row.get('position_x_m'), row.get('position_z_m')
        if (plan.get('kind') != 'clear_starting_trench' or row.get('position_source') != 'field_tags'
                or x is None or z is None or not pad or math.hypot(pad['forward'], pad['right']) < .55
                or not set(keyboard.get('keys', ())).intersection('wasd')):
            self.starting_motion = None
            return False
        probe = self.starting_motion
        if (probe is None or captured - probe[3] > CONTROL_AGE
                or math.hypot(x - probe[0], z - probe[1]) >= .19):
            self.starting_motion = (x, z, captured, captured)
            return False
        self.starting_motion = (*probe[:3], captured)
        return captured - probe[2] >= 1.

    def net_exit(self, now):
        """The stick that drives the robot out from between the HUBs, when that's where it lost its position."""
        if self.last_pose is None or not self.use_gamepad:
            return None
        seen, x, z, speed, facing = self.last_pose
        ahead = x * facing
        if now - seen > NET_EXIT_S + 1.5 or not -NET_BEHIND < ahead < NET_AHEAD or abs(z) > NET_SIDE:
            return None
        side = 1. if z + .3 * speed >= 0 else -1.
        return {'right': side * facing * NET_EXIT_STICK, 'forward': 0., 'turn': 0., 'intake': False, 'score': False,
                'outtake': False}

    def observe(self, row, network, captured):
        now = time.monotonic()
        if row.get('position_x_m') is not None and row.get('position_z_m') is not None:
            camera = row.get('camera')
            facing = -1. if camera and camera['basis'][2][0] < 0 else 1.
            self.last_pose = now, row['position_x_m'], row['position_z_m'], (row.get('velocity_mps') or (0., 0.))[1], facing
        events = ['watchdog_release'] if self.lease.consume_expired() else []
        if events:
            self.starting_motion = None
        if self.abort_reason:
            return {'source': 'guard', 'reason': self.abort_reason, 'events': events}
        if network is None or now - captured > CONTROL_AGE:
            self.starting_motion = None
            self.lease.set([], captured)
            self.last_turn = 0.
            self.turn_residual = 0.
            if row['phase'] not in PLAYING_PHASES:
                self.lost_at, self.flips = None, 0
                return {'source': 'guard', 'reason': 'waiting_for_match', 'events': events}
            if self.lost_at is None:
                self.lost_at = now
            flip_delay = .52 if self.solo_feed else .85
            lost = row['position_x_m'] is None
            leave = self.net_exit(now) if lost and now - self.lost_at < NET_EXIT_S and not self.flips else None
            if leave is not None and self.lease.set([], captured, gamepad=leave):
                return {'source': 'guard', 'reason': 'leaving_the_net', 'events': [*events, 'drive_out_of_the_net'],
                        'gamepad': leave}
            if lost and now - self.lost_at >= flip_delay and now - self.last_flip >= 1.35 and self.flips < 2:
                if self.lease.set(['v'], captured, duration=.08):
                    self.flips += 1
                    self.last_flip = now
                    events.append('camera_flip_for_tags')
            elif lost and now - self.lost_at >= TAG_SEARCH_AFTER and now - captured <= CONTROL_AGE:
                # Waiting in place never brings a tag back: one match lost its pose at midfield in
                # shift 3 and stood still for 55 s. Turning sweeps the chase camera across the field.
                if self.use_gamepad:
                    pad = {'right': 0., 'forward': 0., 'turn': TAG_SEARCH_TURN,
                           'intake': False, 'score': False, 'outtake': False}
                    turning = self.lease.set([], captured, gamepad=pad)
                    self.last_turn = TAG_SEARCH_TURN if turning else 0.
                else:
                    turning = self.lease.set(['j'], captured, pulse=CONTROL_AGE)
                    self.last_turn = min(1., CONTROL_AGE / self.period) if turning else 0.
                if turning:
                    events.append('turn_to_find_tags')
                return {'source': 'guard', 'reason': 'searching_for_tags', 'events': events}
            return {'source': 'guard', 'reason': 'waiting_for_fresh_pose', 'events': events}

        if self.lost_at is not None:
            events.append('pose_reacquired')
        self.lost_at, self.flips = None, 0
        controls = network['controls']
        if self.use_gamepad and self.stalled_at_trench_start(row, controls, captured):
            self.use_gamepad = False
            events.append('gamepad_no_motion_keyboard_fallback')
        buttons = controls if self.use_gamepad else controls.get('keyboard', controls)
        keys = buttons['keys'].copy()
        if (controls.get('solo_plan') or {}).get('flip_camera') and now - self.last_flip >= 1.35:
            self.last_turn = self.turn_residual = 0.
            flip_keys = ['v'] if self.use_gamepad else [*keys, 'v']
            if self.lease.set(flip_keys, captured, duration=.08):
                self.last_flip = now
                events.append('camera_flip_for_midfield')
            return {'source': 'solo_plan', 'reason': 'look_at_midfield',
                    'guards': controls['reasons'], 'events': events}
        if self.use_gamepad:
            pad = breakaway(controls.get('gamepad'), row.get('velocity_mps'))
            if pad is not controls.get('gamepad'):
                events.append('drive_breakaway')
                pad.pop('glide_s', None)        # a small stick only starts a resting robot at once
            accepted = self.lease.set([], captured, gamepad=pad)
            self.last_turn = pad['turn'] if accepted else 0.
            return {'source': 'solo_plan' if controls.get('solo_plan') else 'checkpoint',
                    'reason': 'gamepad', 'guards': controls['reasons'], 'events': events,
                    'gamepad': pad if accepted else None}
        turn = buttons['turn']
        if turn * self.turn_residual < 0 or not turn:
            self.turn_residual = 0.
        self.turn_residual += turn * self.period
        pulse = min(.27, abs(self.turn_residual))
        if self.solo_feed and abs(turn) >= .88:
            pulse = min(.27, self.period + .045)
        if pulse >= (.048 if self.solo_feed else TURN_BURST_MIN):
            keys.append('j' if turn > 0 else 'l')
            self.last_turn = min(1., pulse / self.period) * (1. if turn > 0 else -1.)
            self.turn_residual = 0.
        else:
            self.last_turn = 0.
        accepted = self.lease.set(keys, captured, pulse=pulse)
        if not accepted:
            self.last_turn = 0.
        source = 'solo_plan' if controls.get('solo_plan') else 'checkpoint'
        return {'source': source, 'reason': 'velocity_and_mechanisms',
                'guards': controls['reasons'], 'events': events, 'keyboard': keys if accepted else []}

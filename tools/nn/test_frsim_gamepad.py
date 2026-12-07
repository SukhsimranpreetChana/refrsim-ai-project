from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

from frsim_match_drive import MatchDrive, VirtualXbox


class Device:
    def __init__(self):
        self.sent = []
        self.reset()

    def reset(self):
        self.current = {'left': (0, 0), 'right': (0, 0), 'lt': 0, 'rt': 0, 'lb': False}

    def left_joystick_float(self, x_value_float, y_value_float):
        self.current['left'] = (x_value_float, y_value_float)

    def right_joystick_float(self, x_value_float, y_value_float):
        self.current['right'] = (x_value_float, y_value_float)

    def left_trigger_float(self, value_float):
        self.current['lt'] = value_float

    def right_trigger_float(self, value_float):
        self.current['rt'] = value_float

    def press_button(self, button):
        assert button == 'LB'
        self.current['lb'] = True

    def update(self):
        self.sent.append(self.current.copy())


class Keyboard:
    window = (10, 'Rebuilt Sim test')

    def __init__(self):
        self.current = self.window
        self.events = []

    def foreground(self):
        return self.current

    def key_events(self, keys, flags):
        self.events.append((keys, flags))


class GamepadLeaseTest(TestCase):
    def test_missing_windows_bus_reports_the_driver_install_command(self):
        error = RuntimeError('Error: VIGEM_ERROR_BUS_NOT_FOUND')
        with self.assertRaisesRegex(RuntimeError, r'winget install --id ViGEm\.ViGEmBus') as raised:
            with patch('builtins.__import__', side_effect=error):
                VirtualXbox()
        self.assertIs(raised.exception.__cause__, error)

    def test_missing_python_package_reports_the_pip_install_command(self):
        with patch.dict(sys.modules, {'vgamepad': None}):
            with self.assertRaisesRegex(RuntimeError, r'python -m pip install vgamepad'):
                VirtualXbox()

    def test_reports_neutral_on_stale_frame_timeout_and_focus_loss(self):
        api = SimpleNamespace(VX360Gamepad=Device, XUSB_BUTTON=SimpleNamespace(XUSB_GAMEPAD_LEFT_SHOULDER='LB'))
        with patch.dict(sys.modules, {'vgamepad': api}):
            pad = VirtualXbox()

        keyboard = Keyboard()
        drive = MatchDrive(keyboard, keyboard.window, 6., gamepad=pad)
        state = {'phase': 'shift1', 'position_x_m': -1.}
        commands = {'right': .2, 'forward': .8, 'turn': -.3, 'intake': True, 'score': True, 'outtake': False}
        network = {'controls': {'keys': ['f', 'space'], 'turn': -.3, 'gamepad': commands, 'reasons': ['expert_cycle'],
                                'solo_plan': {'kind': 'expert_cycle'}}}
        try:
            out = drive.observe(state, network, time.monotonic())
            assert out['gamepad'] == commands and not keyboard.events
            assert drive.keys() == ['d', 'f', 'l', 'space', 'w']
            assert pad.device.sent[-1] == {'left': (.2, .8), 'right': (.3, 0), 'lt': 1, 'rt': 1, 'lb': False}
            drive.observe(state, network, time.monotonic() - .5)
            assert drive.keys() == [] and pad.device.sent[-1]['rt'] == 0
            drive.observe(state, network, time.monotonic())
            deadline = time.monotonic() + .8
            while time.monotonic() < deadline and drive.keys():
                time.sleep(.015)
            assert drive.keys() == [] and pad.device.sent[-1]['left'] == (0, 0)
            drive.observe(state, network, time.monotonic())
            keyboard.current = (11, 'Other')
            deadline = time.monotonic() + .3
            while time.monotonic() < deadline and drive.keys():
                time.sleep(.015)
            assert drive.abort_reason == 'focus_lost' and drive.keys() == [] and pad.device.sent[-1]['rt'] == 0
        finally:
            drive.close('end')


class LiveRouteTest(TestCase):
    def test_windows_driver_forwards_the_selected_route_to_the_policy(self):
        directory = Path(__file__).resolve().parent
        spec = spec_from_file_location('frsim_match', directory / 'frsim-match.py')
        match = module_from_spec(spec)
        spec.loader.exec_module(match)
        path = directory / 'frsim-4414-755-route.json'
        route = json.loads(path.read_text())

        def observation(t, phase, clock, fill):
            x, z, yaw = route['pose_x_z_yaw'][t * route['samples_per_second']]
            return {'phase': phase, 'clock_s': clock, 'capture_s': t, 'hopper_fill': fill,
                    'position_x_m': x, 'position_z_m': z, 'yaw_rad': yaw, 'velocity_mps': [0, 0],
                    'omega_rad_s': 0, 'inside_blue_zone': True, 'hub_lights': {'blue': True, 'red': False},
                    'scores': {'blue': 0, 'red': 0}, 'fuel': [], 'drive_frame': 'robot'}

        with match.LivePolicy(match.CHECKPOINT, match.TRANSFER, solo_feed=True,
                              gamepad=object(), expert_route=path) as policy:
            self.assertEqual(policy.metadata['expert_route'], {'path': str(path)})
            policy.decide(observation(0, 'auto', 20, .08))
            controls = policy.decide(observation(121, 'shift4', 42, .52))['controls']
        self.assertTrue(controls['gamepad']['intake'])
        self.assertFalse(controls['gamepad']['score'])


if __name__ == '__main__':
    main()

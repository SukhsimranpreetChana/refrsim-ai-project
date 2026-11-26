"""Send one Space press during an explicitly armed Windows practice capture."""

import ctypes
import time


VK_SPACE, VK_F8 = 0x20, 0x77
INPUT_KEYBOARD = 1
KEY_UP, SCAN_CODE = 0x0002, 0x0008
PULSE_SECONDS = .35
MAX_FRAME_AGE = .5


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
    def __init__(self):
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
        self.space_scan = self.user32.MapVirtualKeyW(VK_SPACE, 0)
        if self.space_scan == 0:
            raise OSError('Windows could not map the Space key')

    def foreground(self):
        handle = self.user32.GetForegroundWindow()
        if not handle:
            return None
        title = ctypes.create_unicode_buffer(512)
        self.user32.GetWindowTextW(handle, title, len(title))
        return handle, title.value

    def key_down(self, key):
        return self.user32.GetAsyncKeyState(key) < 0

    def space_event(self, flags):
        keyboard = KeyboardInput(0, self.space_scan, SCAN_CODE | flags, 0, 0)
        event = Input(INPUT_KEYBOARD, InputEvent(keyboard=keyboard))
        if self.user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(event)) != 1:
            raise OSError(f'Windows could not send Space (Win32 error {ctypes.get_last_error()})')

    def pulse_space(self):
        try:
            self.space_event(0)
            time.sleep(PULSE_SECONDS)
        finally:
            self.space_event(KEY_UP)


class SpaceTest:
    def __init__(self, keyboard, window_title):
        self.keyboard = keyboard
        self.window_title = window_title.strip().casefold()
        self.captured = 0.
        self.arm_key_was_down = False
        self.sent = False
        self.disarm()

    def disarm(self):
        self.armed_window = None
        self.seen_outside = False
        self.previous_fresh = False

    def before_capture(self, captured):
        if self.sent:
            return
        window = self.keyboard.foreground()
        self.captured = captured
        arm_pressed = self.keyboard.key_down(VK_F8)
        if self.armed_window is not None and window != self.armed_window:
            self.disarm()
        if arm_pressed and not self.arm_key_was_down:
            if self.armed_window is not None:
                self.disarm()
            elif window and self.window_title in window[1].casefold():
                self.armed_window = window
        self.arm_key_was_down = arm_pressed

    def observe(self, row):
        if self.armed_window is None:
            return False
        if self.keyboard.foreground() != self.armed_window:
            self.disarm()
            return False
        if time.monotonic() - self.captured > MAX_FRAME_AGE:
            self.previous_fresh = False
            return False

        fresh = row['position_source'] == 'multiple_tags'
        if fresh and row['inside_red_zone'] is False:
            self.seen_outside = True
        should_press = self.seen_outside and self.previous_fresh and fresh and row['shoot_window']
        self.previous_fresh = fresh
        if not should_press or self.keyboard.key_down(VK_SPACE):
            return False
        self.keyboard.pulse_space()
        self.sent = True
        self.disarm()
        return True

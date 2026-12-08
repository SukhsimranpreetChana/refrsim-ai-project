"""Find and click FRSim's "Play again" button on the solo results screen.

The live site's results screen ends a match with Main menu / Back to singleplayer / Watch /
Play again. "Play again" is disabled (and reads "Counting") while the score animation runs,
so a button only shows up once it can be clicked. R does not always restart from this screen,
which used to leave the trainer waiting for someone to click the button by hand.

Where the menu sits depends on the window size: the results panel can push it to the bottom
of the screen, so the whole frame is searched.
"""
import base64
import ctypes
import io
import re
import subprocess

from PIL import ImageChops, ImageFilter, ImageOps

from frsim_capture import CAPTURE_SIZE
from frsim_hud import CONSOLE_FLAGS, tesseract_executable

WORD = re.compile(r'[^a-z]')


def _words(image):
    executable = tesseract_executable()
    if executable is None:
        return []
    gray = ImageOps.autocontrast(ImageOps.grayscale(image))
    # One global threshold loses a light button's dark label among dark buttons with light labels.
    # Contrast against the local background turns either kind into dark text on white.
    contrast = ImageOps.autocontrast(ImageChops.difference(gray, gray.filter(ImageFilter.BoxBlur(10))))
    local = contrast.point(lambda value: 0 if value >= 140 else 255)
    found = []
    for ink in (gray, ImageOps.invert(gray), local):
        data = f'P5\n{ink.width} {ink.height}\n255\n'.encode() + ink.tobytes()
        try:
            result = subprocess.run([executable, 'stdin', 'stdout', '--psm', '11', 'tsv'], input=data,
                                    capture_output=True, check=True, timeout=4., creationflags=CONSOLE_FLAGS)
        except (OSError, subprocess.SubprocessError):
            continue
        rows = result.stdout.decode('utf-8', errors='replace').splitlines()[1:]
        for row in rows:
            cells = row.split('\t')
            if len(cells) < 12 or not cells[11].strip():
                continue
            left, top, width, height = (int(v) for v in cells[6:10])
            found.append({'line': tuple(cells[2:5]), 'word': int(cells[5]), 'text': WORD.sub('', cells[11].lower()),
                          'box': (left, top, left + width, top + height)})
        if any(w['text'] in ('again', 'playagain') for w in found):
            break
    return found


def find_play_again(frame):
    """Center of the "Play again" label in frame pixels, or None."""
    words = _words(frame)
    for word in words:
        if word['text'] == 'playagain':
            left, top, right, bottom = word['box']
            return (left + right) / 2, (top + bottom) / 2
    for first in words:
        if first['text'] != 'play':
            continue
        for second in words:
            if (second['text'] == 'again' and second['line'] == first['line']
                    and second['word'] == first['word'] + 1):
                left = min(first['box'][0], second['box'][0])
                top = min(first['box'][1], second['box'][1])
                right = max(first['box'][2], second['box'][2])
                bottom = max(first['box'][3], second['box'][3])
                return (left + right) / 2, (top + bottom) / 2
    return None


def frame_jpeg(frame, width=1280):
    """A small JPEG of the frame for the match log, so a missed button can be diagnosed later."""
    small = frame.convert('RGB').resize((width, round(frame.height * width / frame.width)))
    stream = io.BytesIO()
    small.save(stream, 'JPEG', quality=70)
    return base64.b64encode(stream.getvalue()).decode('ascii')


def frame_to_screen(point, screen):
    """Map a point in a captured frame (always CAPTURE_SIZE) back to desktop pixels."""
    left, top, width, height = screen
    x, y = point
    return round(left + x * width / CAPTURE_SIZE[0]), round(top + y * height / CAPTURE_SIZE[1])


def click_screen(x, y):
    user32 = ctypes.WinDLL('user32', use_last_error=True)
    try:
        # Match the physical pixels that ImageGrab captured.
        user32.SetProcessDPIAware()
    except AttributeError:
        pass
    user32.SetCursorPos(int(x), int(y))
    user32.mouse_event(0x0002, 0, 0, 0, 0)  # left down
    user32.mouse_event(0x0004, 0, 0, 0, 0)  # left up

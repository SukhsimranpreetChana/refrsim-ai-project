"""Shared Windows capture and normalized FRSim viewport."""

import time

from PIL import Image


CAPTURE_SIZE = (2560, 1384)
HUD_CROP = (1074, 118, 1484, 200)


def screen_images(rect, fps, seconds, *, on_capture=None):
    from PIL import ImageGrab

    left, top, width, height = rect
    start = time.monotonic()
    next_frame = start
    while True:
        delay = next_frame - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        captured = time.monotonic()
        timestamp = captured - start
        if seconds is not None and timestamp >= seconds:
            return
        if on_capture is not None:
            on_capture(timestamp, captured)
        image = ImageGrab.grab(bbox=(left, top, left + width, top + height))
        yield timestamp, image.convert('RGB').resize(CAPTURE_SIZE, Image.Resampling.BICUBIC)
        next_frame = captured + 1 / fps

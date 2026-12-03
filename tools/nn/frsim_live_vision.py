"""Screen estimates used by the 4414 live policy."""

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, find_objects, label, maximum_filter

from frsim_camera import FIELD_SIZE, OPTICAL_CENTER, ZoneTracker, rail_pixel
from frsim_space_test import CAMERA_FIXES


def yellow(rgb):
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    return ((red > 115) & (green > 85) & (np.minimum(red, green) - blue >= 36)
            & (green >= .65 * red) & (green <= 1.07 * red))


def hopper_fill(rgb, rail):
    if rail is None:
        return None
    x, y = np.round(rail).astype(int)
    # This region is above the green rail and inside 4414's 3rd-person hopper.
    coverage = yellow(rgb[y - 36:y - 5, x - 38:x + 38]).mean()
    return round(float(np.clip((coverage - .025) / .52, 0, 1)), 3)


def visible_fuel(rgb, projection, rail):
    """Estimate visible ball centers on a plane 7.5 cm above the carpet."""
    if projection is None:
        return [], None
    center, basis, focal = projection
    mask = yellow(rgb[::2, ::2])
    # Ignore the scoreboard and the screen area occupied by the player's robot.
    mask[:60] = False
    if rail is None:
        avoid = (553, 290, 727, 495)
    else:
        x, y = rail
        avoid = (int(x - 72), int(y - 62), int(x + 72), int(y + 83))
    left, top, right, bottom = avoid
    mask[top // 2:bottom // 2, left // 2:right // 2] = False
    radius = distance_transform_edt(mask)
    peaks, _ = label((radius >= 1.5) & (radius == maximum_filter(radius, size=5)))
    px = np.array([(x.start + x.stop - 1, y.start + y.stop - 1) for y, x in find_objects(peaks)],
                  dtype=float).reshape(-1, 2)
    rays = np.column_stack(((px - OPTICAL_CENTER) / focal, np.ones(len(px)))) @ basis
    downward = rays[:, 1] < -.075
    pixels, rays = px[downward], rays[downward]
    depth = (.075 - center[1]) / rays[:, 1]
    points = center + depth[:, None] * rays
    widths = radius[np.rint(pixels[:, 1] / 2).astype(int), np.rint(pixels[:, 0] / 2).astype(int)]
    expected = .075 * focal / (2 * depth)
    on_field = ((np.abs(points[:, 0]) < 8.25) & (np.abs(points[:, 2]) < 4.02)
                & (widths >= expected * .36) & (widths <= expected * 2.1))
    camera = {'center': center.tolist(), 'basis': basis.tolist(), 'focal': focal,
              'optical_center': OPTICAL_CENTER.tolist(), 'size': FIELD_SIZE, 'mask': avoid}
    return np.round(points[on_field][:, [0, 2]], 3).tolist(), camera


class LiveVision:
    def __init__(self):
        self.tracker = ZoneTracker(-1)
        self.previous = None

    def observe(self, frame, timestamp):
        field = frame.resize(FIELD_SIZE, Image.Resampling.BICUBIC)
        rgb = np.asarray(field)
        inside, x, z, source, tags = self.tracker.observe(np.asarray(field.convert('L')), timestamp, rgb=rgb)
        rail = rail_pixel(rgb)
        velocity = None
        if source in CAMERA_FIXES and x is not None and z is not None:
            if self.previous is not None:
                then, px, pz = self.previous
                period = timestamp - then
                if .06 <= period <= .40:
                    vx, vz = (x - px) / period, (z - pz) / period
                    if np.hypot(vx, vz) <= 6.5:
                        velocity = [round(float(vx), 3), round(float(vz), 3)]
            self.previous = (timestamp, x, z)
        fuel, camera = visible_fuel(rgb, self.tracker.projection, rail)
        return {'position_x_m': round(float(x), 3) if x is not None else None,
                'position_z_m': round(float(z), 3) if z is not None else None,
                'position_source': source, 'tags': tags, 'inside_blue_zone': inside,
                'chassis_visible': rail is not None, 'velocity_mps': velocity,
                'hopper_fill': hopper_fill(rgb, rail), 'fuel': fuel, 'camera': camera}

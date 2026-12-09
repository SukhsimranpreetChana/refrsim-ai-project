"""Screen estimates used by the 4414 live policy."""

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, find_objects, label, maximum_filter

from frsim_camera import FIELD_SIZE, HOME_CLEAR_X_M, OPTICAL_CENTER, project, rail_pixel
from frsim_field_tags import FIELD_CONSTANTS, js_value
from frsim_world_pose import Heading, WorldPose, body_rail, rear_heading, violet_rail


INCH = js_value(FIELD_CONSTANTS, 'IN')
HUB_HALF_WIDTH = 47 * INCH / 2
HUB_X = js_value(FIELD_CONSTANTS, 'FIELD_L') / 2 - 158.6 * INCH - HUB_HALF_WIDTH
BUMP_HALF_DEPTH = 44.4 * INCH / 2
BUMP_WIDTH = 73 * INCH
BUMP_HEIGHT = 6.513 * INCH
FUEL_RADIUS = .075


def green_rail_trusted(phase, hub_lit):
    """Whether a green rear-indicator reading can be believed. 4414's indicator is green while the Blue HUB is
    lit. In shifts 1 and 3, six replays of live matches showed green readings a median of 30 degrees off (a third
    over 45) unless the HUD showed the HUB lit, against 2 degrees in shifts 2 and 4. In End Game the indicator
    glows violet. An unread phase keeps the reading."""
    if phase == 'endgame':
        return False
    if phase in ('shift1', 'shift3'):
        return hub_lit is True
    return True


def yellow(rgb):
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    return ((red > 115) & (green > 85) & (np.minimum(red, green) - blue >= 36)
            & (green >= .65 * red) & (green <= 1.07 * red))


def hopper_fill(rgb, rail, projection=None, robot=None):
    if rail is not None:
        x, y = np.round(rail).astype(int)
        # This region is above the green rail and inside 4414's 3rd-person hopper.
        coverage = yellow(rgb[y - 36:y - 5, x - 38:x + 38]).mean()
        return round(float(np.clip((coverage - .025) / .52, 0, 1)), 3)
    if projection is None:
        return None
    # Read from the projected body when the scoring indicator is off.
    rx, rz = robot
    pixels, _ = project(np.array([[rx, .55, rz], [rx, .72, rz]]), *projection)
    values = [yellow(rgb[y - 12:y + 12, x - 38:x + 38]).mean()
              for x, y in np.round(pixels).astype(int)
              if 38 <= x <= rgb.shape[1] - 38 and 12 <= y <= rgb.shape[0] - 12]
    return round(float(np.clip((max(values) - .02) / .56, 0, 1)), 3) if values else None


def high_hopper_fuel(rgb, projection, x, z):
    if projection is None:
        return None
    pixels, _ = project(np.array([[x, .74, z]]), *projection)
    u, v = np.round(pixels[0]).astype(int)
    if not 36 <= u <= rgb.shape[1] - 36 or not 10 <= v <= rgb.shape[0] - 10:
        return None
    # A positive read is evidence of a bulging load. The net can hide it from other angles.
    return bool(yellow(rgb[v - 10:v + 10, u - 36:u + 36]).mean() >= .24)


def fuel_surface_depth(center, rays):
    """Intersect the camera rays with the carpet and the two faces of each BUMP."""
    depth = (FUEL_RADIUS - center[1]) / rays[:, 1]
    for hub in (-HUB_X, HUB_X):
        for side in (-1, 1):
            slope = -side * BUMP_HEIGHT / BUMP_HALF_DEPTH
            denominator = rays[:, 1] - slope * rays[:, 0]
            parallel = np.abs(denominator) < 1e-8
            height = FUEL_RADIUS + BUMP_HEIGHT + slope * (center[0] - hub)
            hit = (height - center[1]) / np.where(parallel, 1., denominator)
            dx = side * (center[0] + hit * rays[:, 0] - hub)
            z = np.abs(center[2] + hit * rays[:, 2])
            on_ramp = (~parallel & (hit > 0) & (dx >= 0) & (dx <= BUMP_HALF_DEPTH)
                       & (z >= HUB_HALF_WIDTH) & (z <= HUB_HALF_WIDTH + BUMP_WIDTH))
            depth = np.where(on_ramp, np.minimum(depth, hit), depth)
    return depth


def visible_fuel(rgb, projection, rail):
    """Estimate visible ball centers above the field surface."""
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
    depth = fuel_surface_depth(center, rays)
    points = center + depth[:, None] * rays
    widths = radius[np.rint(pixels[:, 1] / 2).astype(int), np.rint(pixels[:, 0] / 2).astype(int)]
    expected = FUEL_RADIUS * focal / (2 * depth)
    on_field = ((np.abs(points[:, 0]) < 8.25) & (np.abs(points[:, 2]) < 4.02)
                & (widths >= expected * .36) & (widths <= expected * 2.1))
    camera = {'center': center.tolist(), 'basis': basis.tolist(), 'focal': focal,
              'optical_center': OPTICAL_CENTER.tolist(), 'size': FIELD_SIZE, 'mask': avoid}
    return np.round(points[on_field][:, [0, 2]], 3).tolist(), camera


class LiveVision:
    def __init__(self, *, recover_markings=True):
        self.tracker = WorldPose(recover_markings=recover_markings)
        self.previous = None
        self.heading = Heading()

    def observe(self, frame, timestamp, *, turn=0., turn_sent_s=None, turn_until_s=None, phase=None, hub_lit=None):
        """`turn` is the gamepad turn axis last sent, at `turn_sent_s` and held until `turn_until_s` at most (both on
        the `timestamp` clock; by default it took effect at the previous frame). `phase` and `hub_lit` come from the
        HUD and decide which rear-indicator readings to trust."""
        sent = turn_sent_s if turn_sent_s is not None else self.heading.time
        if sent is not None:
            self.heading.command(sent, turn, turn_until_s)
        field = frame.resize(FIELD_SIZE, Image.Resampling.BICUBIC)
        rgb = np.asarray(field)
        inside, x, z, source, tags = self.tracker.observe(np.asarray(field.convert('L')), timestamp, rgb=rgb)
        rail = rail_pixel(rgb)
        velocity = None
        measured_heading = None
        marker = None
        if x is not None and z is not None:
            if self.previous is not None:
                then, px, pz = self.previous
                period = timestamp - then
                if .06 <= period <= .40:
                    vx, vz = (x - px) / period, (z - pz) / period
                    if np.hypot(vx, vz) <= 6.5:
                        velocity = [round(float(vx), 3), round(float(vz), 3)]
            self.previous = (timestamp, x, z)
            if green_rail_trusted(phase, hub_lit):
                measured_heading = rear_heading(rgb, self.tracker.projection, (x, z), rail)
                marker = 'rear_rail'
            if measured_heading is None and phase == 'endgame':
                violet = violet_rail(rgb, self.tracker.projection, (x, z))
                measured_heading = rear_heading(rgb, self.tracker.projection, (x, z), violet, violet=True)
                marker = 'violet_rear_rail' if measured_heading is not None else None
            if rail is None:
                # The teal trim locates the hopper for the fill reading and the FUEL mask. Its heading isn't used.
                rail, _ = body_rail(rgb, self.tracker.projection, (x, z), self.heading.predict(timestamp))
        yaw, omega, yaw_source, yaw_age = self.heading.observe(timestamp, measured_heading, marker)
        if x is not None:
            reach = .40 * abs(np.cos(yaw)) + .48 * abs(np.sin(yaw)) if yaw is not None else .40
            relative = x + HOME_CLEAR_X_M - .50 - reach
            inside = bool(relative < 0) if abs(relative) >= .14 else None
        fuel, camera = visible_fuel(rgb, self.tracker.projection, rail)
        return {'position_x_m': round(float(x), 3) if x is not None else None,
                'position_z_m': round(float(z), 3) if z is not None else None,
                'position_source': source, 'tags': tags, 'inside_blue_zone': inside,
                'chassis_visible': rail is not None or marker == 'violet_rear_rail', 'velocity_mps': velocity,
                'yaw_rad': yaw, 'omega_rad_s': omega, 'yaw_source': yaw_source, 'yaw_age_s': yaw_age,
                'hopper_fill': hopper_fill(rgb, rail, self.tracker.projection, (x, z)),
                'high_hopper_fuel': high_hopper_fuel(rgb, self.tracker.projection, x, z),
                'fuel': fuel, 'camera': camera}

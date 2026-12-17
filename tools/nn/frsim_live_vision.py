"""Screen estimates used by the 4414 live policy."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, find_objects, label, maximum_filter

from frsim_camera import FIELD_SIZE, FOLLOW_LAG_S, HOME_CLEAR_X_M, OPTICAL_CENTER, project
from frsim_field_tags import FIELD_CONSTANTS, js_value
from frsim_world_pose import Heading, WorldPose, light_bar, wrap


INCH = js_value(FIELD_CONSTANTS, 'IN')
HUB_HALF_WIDTH = 47 * INCH / 2
HUB_X = js_value(FIELD_CONSTANTS, 'FIELD_L') / 2 - 158.6 * INCH - HUB_HALF_WIDTH
BUMP_HALF_DEPTH = 44.4 * INCH / 2
BUMP_WIDTH = 73 * INCH
BUMP_HEIGHT = 6.513 * INCH
FUEL_RADIUS = .075
# Packed FUEL lies about this far apart (the staged rows are 0.155 m apart).
PACKED_PITCH = .157
# Behind the far alliance's line, farther from the camera than this, yellow isn't taken for a pile: it's mostly that
# side's human player's FUEL, up on their wall (15-60 FUEL a frame that weren't there).
PACKED_RANGE = 7.
FAR_ZONE_X = 4.
PACKED_X, PACKED_Z = (a.ravel() for a in np.meshgrid(np.arange(-8.2, 8.21, PACKED_PITCH),
                                                     np.arange(-3.98, 3.99, PACKED_PITCH), indexing='ij'))
# Where FRSim puts 4414 for Left Trench: against the wall, with its intake along it (15 replays, to within 2 mm and
# 0.1 degrees). The rear indicator can't be read there, so the heading was unknown for the first 1.2 s of every match.
START = {'x': -3.757, 'z': -3.637, 'yaw': -1.583}


def bar_colours(phase, hub_lit):
    """The colour 4414's light bar should have, and the others, to believe only when nearly all of it shows."""
    expected = ('violet' if phase == 'endgame' else 'green' if hub_lit is True or phase in ('auto', 'transition')
                else 'cream' if hub_lit is False or phase in ('shift1', 'shift3') else None)
    every = ('green', 'cream', 'violet')
    return ((expected,), tuple(c for c in every if c != expected)) if expected else (every, ())


def yellow(rgb):
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    return ((red > 115) & (green > 85) & (np.minimum(red, green) - blue >= 36)
            & (green >= .65 * red) & (green <= 1.07 * red))


HOPPER = json.loads((Path(__file__).parent / 'frsim-hopper.json').read_text(encoding='utf-8'))
HOPPER_X, HOPPER_Z = (a.ravel() for a in np.meshgrid(np.arange(-.45, .451, .075), np.arange(-.45, .451, .075), indexing='ij'))
HOPPER_RING = np.digitize(np.hypot(HOPPER_X, HOPPER_Z), HOPPER['rings'])
HIGH_FILL = .85     # a load this big bulges above the TRENCH
HOPPER_PATCH = 3    # pixels each way averaged around a point


def hopper_fill(rgb, projection, robot):
    """How full the hopper looks: 0 empty, 1 full (115 FUEL). It looks over the whole robot, whichever way it faces.

    Until 2026-12-16 it looked at one patch above the rear light bar. Facing the camera's way that is the hopper, but
    from most sides it isn't: the reading was off by 35 FUEL on average, and a full hopper read under half in 52% of
    frames. The robot left home loaded, and drove around with FUEL it thought it had shot."""
    if projection is None or robot[0] is None or robot[1] is None:
        return None
    inside = HOPPER_RING < len(HOPPER['rings'])
    x, z, ring = robot[0] + HOPPER_X[inside], robot[1] + HOPPER_Z[inside], HOPPER_RING[inside]
    pixels, _ = project(np.concatenate([np.column_stack((x, np.full(len(x), h), z)) for h in HOPPER['heights']]), *projection)
    u, v = np.rint(pixels).astype(int).T
    r = HOPPER_PATCH
    left, top = max(0, u.min() - r), max(0, v.min() - r)
    window = rgb[top:v.max() + r + 1, left:u.max() + r + 1]
    if min(window.shape[:2]) <= 2 * r + 1:
        return None
    total = np.pad(yellow(window).astype(float), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    u, v = np.clip(u - left, r, window.shape[1] - r - 1), np.clip(v - top, r, window.shape[0] - r - 1)
    share = (total[v + r + 1, u + r + 1] - total[v - r, u + r + 1] - total[v + r + 1, u - r] + total[v - r, u - r]) / (2 * r + 1) ** 2
    seen = np.concatenate([[row[ring == k].mean() for k in range(len(HOPPER['rings']))] for row in share.reshape(-1, len(x))])
    hidden = np.tanh(np.array(HOPPER['w1']) @ ((seen - HOPPER['mean']) / HOPPER['sd']) + HOPPER['b1'])
    return round(float(np.clip(np.dot(HOPPER['w2'], hidden) + HOPPER['b2'], 0, 1)), 3)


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


def fuel_surface_height(x, z):
    """The height of a FUEL's centre at (x, z): on the carpet, or on a BUMP's slope."""
    slope = np.clip(1 - np.abs(np.abs(x) - HUB_X) / BUMP_HALF_DEPTH, 0, 1)
    ramp = (np.abs(z) >= HUB_HALF_WIDTH) & (np.abs(z) <= HUB_HALF_WIDTH + BUMP_WIDTH)
    return FUEL_RADIUS + np.where(ramp, BUMP_HEIGHT * slope, 0.)


def packed_fuel(mask, radius, projection):
    """FUEL in yellow patches wider than one FUEL: a packed pile shows no separate round shapes to find. Returns its
    points, one per PACKED_PITCH square of carpet under the patches, and the patches themselves."""
    center, basis, focal = projection
    patch = np.zeros(mask.shape, bool)
    v, u = np.nonzero(radius >= 1.8)
    rays = np.column_stack(((np.column_stack((2. * u, 2. * v)) - OPTICAL_CENTER) / focal, np.ones(len(u)))) @ basis
    down = rays[:, 1] < -.075
    v, u, rays = v[down], u[down], rays[down]
    if len(v):
        wide = radius[v, u] >= 1.25 * FUEL_RADIUS * focal / (2 * fuel_surface_depth(center, rays))
        patch[v[wide], u[wide]] = True
    if not patch.any():
        return np.empty((0, 2)), patch
    # Back out to the patch's edge, which is as far from its core as the core's own radius.
    reach = int(radius[patch].max()) + 2
    v, u = np.nonzero(patch)
    box = np.s_[max(0, v.min() - reach):v.max() + reach + 1, max(0, u.min() - reach):u.max() + reach + 1]
    away, (row, column) = distance_transform_edt(~patch[box], return_indices=True)
    patch[box] = mask[box] & (away <= radius[box][row, column] + .5)
    points = np.column_stack((PACKED_X, fuel_surface_height(PACKED_X, PACKED_Z), PACKED_Z))
    pixels, depth = project(points, center, basis, focal)
    u, v = np.rint(pixels / 2).astype(int).T
    near = (np.hypot(PACKED_X - center[0], PACKED_Z - center[2]) < PACKED_RANGE) | (np.abs(PACKED_X) < FAR_ZONE_X)
    ahead = np.nonzero(near & (depth > .4) & (u >= 0) & (u < mask.shape[1]) & (v >= 0) & (v < mask.shape[0]))[0]
    u, v = u[ahead], v[ahead]
    under = patch[v, u] & (radius[v, u] >= .8 * FUEL_RADIUS * focal / (2 * depth[ahead]))
    return points[ahead[under]][:, [0, 2]], patch


def robot_box(projection, robot):
    """The image box around the robot and its hopper: (left, top, right, bottom)."""
    if robot is None or robot[0] is None:
        return 553, 290, 727, 495
    corners = np.array([[robot[0] + a, h, robot[1] + c] for a in (-.45, .45) for c in (-.45, .45) for h in (.05, .75)])
    pixels, _ = project(corners, *projection)
    return (*np.floor(pixels.min(axis=0)).astype(int).tolist(), *np.ceil(pixels.max(axis=0)).astype(int).tolist())


def visible_fuel(rgb, projection, robot):
    """Estimate visible ball centers above the field surface. `robot`: its centre (x, z), or None."""
    if projection is None:
        return [], None
    center, basis, focal = projection
    mask = yellow(rgb[::2, ::2])
    # Ignore the scoreboard and the screen area occupied by the player's robot.
    mask[:60] = False
    avoid = robot_box(projection, robot)
    left, top, right, bottom = (max(0, edge) for edge in avoid)
    mask[top // 2:bottom // 2, left // 2:right // 2] = False
    radius = distance_transform_edt(mask)
    packed, patch = packed_fuel(mask, radius, projection)
    peaks, _ = label((radius >= 1.5) & (radius == maximum_filter(radius, size=5)))
    px = np.array([(x.start + x.stop - 1, y.start + y.stop - 1) for y, x in find_objects(peaks)],
                  dtype=float).reshape(-1, 2)
    rays = np.column_stack(((px - OPTICAL_CENTER) / focal, np.ones(len(px)))) @ basis
    downward = rays[:, 1] < -.075
    pixels, rays = px[downward], rays[downward]
    depth = fuel_surface_depth(center, rays)
    points = center + depth[:, None] * rays
    v, u = np.rint(pixels[:, 1] / 2).astype(int), np.rint(pixels[:, 0] / 2).astype(int)
    widths = radius[v, u]
    expected = FUEL_RADIUS * focal / (2 * depth)
    on_field = ((np.abs(points[:, 0]) < 8.25) & (np.abs(points[:, 2]) < 4.02)
                & (widths >= expected * .36) & (widths <= expected * 2.1) & ~patch[v, u])
    camera = {'center': center.tolist(), 'basis': basis.tolist(), 'focal': focal,
              'optical_center': OPTICAL_CENTER.tolist(), 'size': FIELD_SIZE, 'mask': avoid}
    return np.round(np.concatenate((points[on_field][:, [0, 2]], packed)), 3).tolist(), camera


def speed_since(before, timestamp, x, z):
    """[vx, vz] since an earlier (time, x, z), or None when that is too long ago or too far away to be one drive."""
    if before is None or not .06 <= timestamp - before[0] <= .40:
        return None
    vx, vz = (x - before[1]) / (timestamp - before[0]), (z - before[2]) / (timestamp - before[0])
    return [round(float(vx), 3), round(float(vz), 3)] if np.hypot(vx, vz) <= 6.5 else None


class LiveVision:
    def __init__(self, *, recover_markings=True):
        self.tracker = WorldPose(recover_markings=recover_markings)
        self.previous = None        # (time, x, z) of the camera
        self.robot = None           # (time, x, z) of the robot
        self.heading = Heading()

    def observe(self, frame, timestamp, *, turn=0., turn_sent_s=None, turn_until_s=None, phase=None, hub_lit=None):
        """`turn` is the gamepad turn axis last sent, at `turn_sent_s` and held until `turn_until_s` at most (both on
        the `timestamp` clock; by default it took effect at the previous frame). `phase` and `hub_lit` come from the
        HUD and say which colour the light bar should be."""
        sent = turn_sent_s if turn_sent_s is not None else self.heading.time
        if sent is not None:
            self.heading.command(sent, turn, turn_until_s)
        field = frame.resize(FIELD_SIZE, Image.Resampling.BICUBIC)
        rgb = np.asarray(field)
        _, x, z, source, tags = self.tracker.observe(np.asarray(field.convert('L')), timestamp, rgb=rgb)
        projection = self.tracker.projection
        measured_heading = marker = bar = None
        if x is not None and z is not None:
            # The camera's own speed says how far the robot is ahead of it.
            speed = speed_since(self.previous, timestamp, x, z)
            self.previous = (timestamp, x, z)
            if speed is not None:
                x, z = x + FOLLOW_LAG_S * speed[0], z + FOLLOW_LAG_S * speed[1]
            expected, others = bar_colours(phase, hub_lit)
            # Without its speed (after a gap) the robot may be half a metre on, and the bar would turn round.
            facing = self.heading.predict(timestamp) if speed is None else None
            bar = (light_bar(rgb, projection, (x, z), expected, facing=facing)
                   or (light_bar(rgb, projection, (x, z), others, cover=.8, facing=facing) if others else None))
            if bar is not None:
                measured_heading, marker = bar[0], 'rear_rail'
        if (phase == 'auto' and measured_heading is None and self.heading.angle is None and x is not None
                and abs(x - START['x']) < .20 and abs(z - START['z']) < .12):
            measured_heading, marker = START['yaw'], 'start'
        yaw, omega, yaw_source, yaw_age = self.heading.observe(timestamp, measured_heading, marker)
        if bar is not None and bar[1] is not None and yaw is not None and abs(wrap(yaw - bar[0])) < .05:
            x, z = bar[1]
        inside = velocity = None
        if x is not None:
            velocity = speed_since(self.robot, timestamp, x, z)
            self.robot = (timestamp, x, z)
            reach = .40 * abs(np.cos(yaw)) + .48 * abs(np.sin(yaw)) if yaw is not None else .40
            relative = x + HOME_CLEAR_X_M - .50 - reach
            inside = bool(relative < 0) if abs(relative) >= .14 else None
        fuel, camera = visible_fuel(rgb, projection, (x, z))
        fill = hopper_fill(rgb, projection, (x, z))
        return {'position_x_m': round(float(x), 3) if x is not None else None,
                'position_z_m': round(float(z), 3) if z is not None else None,
                'position_source': source, 'tags': tags, 'inside_blue_zone': inside,
                'chassis_visible': bar is not None, 'velocity_mps': velocity,
                'yaw_rad': yaw, 'omega_rad_s': omega, 'yaw_source': yaw_source, 'yaw_age_s': yaw_age,
                'hopper_fill': fill, 'high_hopper_fuel': fill is not None and fill >= HIGH_FILL,
                'fuel': fuel, 'camera': camera}

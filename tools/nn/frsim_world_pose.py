"""Track a 4414 follow camera and estimate chassis heading from the rear rail."""

import math

import numpy as np
from PIL import Image
from scipy.optimize import least_squares

from frsim_camera import (
    FOCAL_LENGTH_PX, FOLLOW_OFFSET, OPTICAL_CENTER, PITCH, YAW, camera_basis,
    fit_calibrated, image_and_field_points, locate_camera, project,
)
from frsim_field_tags import WORLD_CORNERS, detect_tags
from frsim_field_markings import locate_markings


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def tag_angles(corners, world):
    """Initialize an upright pinhole pose from one decoded tag's homography."""
    xy = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    xyz = np.column_stack((xy, np.ones(4)))
    normalized = (corners - OPTICAL_CENTER) / FOCAL_LENGTH_PX
    design = np.zeros((8, 8))
    design[::2, :3] = xyz
    design[1::2, 3:6] = xyz
    design[::2, 6:] = -xy * normalized[:, :1]
    design[1::2, 6:] = -xy * normalized[:, 1:]
    try:
        h = np.r_[np.linalg.solve(design, normalized.ravel()), 1.].reshape(3, 3)
    except np.linalg.LinAlgError:
        return None
    span = np.linalg.norm(h[:, 0])
    if span < 1e-6:
        return None
    a = h[:, 0] / span
    b = h[:, 1] - a * (a @ h[:, 1])
    span = np.linalg.norm(b)
    if span < 1e-6:
        return None
    b /= span
    u, v = world[1] - world[0], world[3] - world[0]
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    rotation = np.column_stack((a, b, np.cross(a, b))) @ np.stack((u, v, np.cross(u, v)))
    forward = rotation[2]
    return math.atan2(forward[2], forward[0]), math.asin(np.clip(forward[1], -1, 1))


def camera_fit(tags, previous):
    """Fit camera yaw and pitch when the standard view no longer fits."""
    pixels, world = image_and_field_points(tags)
    seeds = [previous] if previous is not None else []
    for tag, corners in sorted(tags.items(), key=lambda item: -np.prod(np.ptp(item[1], axis=0)))[:3]:
        seed = tag_angles(corners, WORLD_CORNERS[tag])
        if seed is not None and -.90 < seed[1] < -.20:
            seeds.append(seed)
    best = None
    for yaw, pitch in seeds:
        def solve(params):
            basis = camera_basis(*params)
            center = locate_camera(pixels, world, basis, FOCAL_LENGTH_PX)
            pred, depth = project(world, center, basis, FOCAL_LENGTH_PX)
            return center, basis, pred, depth

        def residual(params):
            center, _, pred, depth = solve(params)
            return np.r_[(pred - pixels).ravel(), np.minimum(0, depth - .1) * 25,
                         (center[1] - FOLLOW_OFFSET[1]) * 2]

        result = least_squares(residual, (yaw, np.clip(pitch, -.90, -.20)),
                               bounds=((yaw - .65, -.91), (yaw + .65, -.19)),
                               loss='soft_l1', f_scale=1.6, max_nfev=20)
        center, basis, pred, depth = solve(result.x)
        error = np.linalg.norm(pred - pixels, axis=1).reshape(-1, 4).mean(axis=1)
        if np.any(depth <= .1) or not 1.85 <= center[1] <= 3.25 or error.max() > 2.4:
            continue
        angle = (wrap(result.x[0]), result.x[1])
        score = error.mean() + .4 * abs(center[1] - FOLLOW_OFFSET[1])
        if best is None or score < best[0]:
            best = score, center, basis, angle
        if score < 1.15:
            break
    return best


class WorldPose:
    def __init__(self, *, recover_markings=True):
        self.recover_markings = recover_markings
        self.angle = None
        self.previous = None
        self.pending = None
        self.projection = None
        self.side = -1

    def observe(self, gray, timestamp, *, rgb=None):
        self.projection = None
        tags = detect_tags(gray)
        if sum(len(points) for points in tags.values()) < 8:
            enlarged = Image.fromarray(gray).resize((1600, 865), Image.Resampling.BICUBIC)
            found = detect_tags(np.asarray(enlarged))
            tags = {**{tag: points / 1.25 for tag, points in found.items()}, **tags}
        count = len(tags)
        fit = None
        for side in (self.side, -self.side):
            raw, used = fit_calibrated(tags, side)
            # Two coincidental inliers are insufficient when the rest of the field disagrees.
            if raw is not None and used >= math.ceil(.67 * count):
                sign = np.array([side, 1, side])
                robot = raw * sign
                center = (raw + FOLLOW_OFFSET) * sign
                basis = camera_basis(YAW, PITCH) * sign
                fit = robot, center, basis, (wrap(YAW + (math.pi if side < 0 else 0)), PITCH), used
                self.side = side
                break
        if fit is None and count:
            adjusted = camera_fit(tags, self.angle)
            if adjusted is not None:
                _, center, basis, angle = adjusted
                forward = basis[2][[0, 2]]
                relative = FOLLOW_OFFSET[0] * forward / np.linalg.norm(forward)
                relative += FOLLOW_OFFSET[2] * basis[0][[0, 2]]
                x, z = center[[0, 2]] + relative
                fit = np.array([x, 0., z]), center, basis, angle, count

        if fit is None and self.recover_markings and rgb is not None and self.previous is not None:
            for side in (self.side, -self.side):
                found = locate_markings(rgb, self.previous[1:], side)
                if found is not None:
                    robot, basis = found
                    center = robot + FOLLOW_OFFSET * [side, 1, side]
                    fit = robot, center, basis, (wrap(YAW + (math.pi if side < 0 else 0)), PITCH), 0
                    break

        if fit is None or abs(fit[0][0]) > 8.16 or abs(fit[0][2]) > 4.04:
            self.pending = None
            return None, None, None, 'unknown', count
        robot, center, basis, angle, used = fit
        x, z = robot[[0, 2]]
        prior = self.previous
        fresh = prior is not None and 0 < timestamp - prior[0] <= .58
        continuous = fresh and math.hypot(x - prior[1], z - prior[2]) <= .32 + 5.8 * (timestamp - prior[0])
        if not continuous and (used < 2 or fresh):
            pending, self.pending = self.pending, (timestamp, x, z)
            if (pending is None or timestamp - pending[0] > .55
                    or math.hypot(x - pending[1], z - pending[2]) > .35):
                return None, None, None, 'unconfirmed_pose', used
        self.pending = None
        self.previous = (timestamp, x, z)
        self.angle = angle
        if used == 0:
            self.side = -1 if basis[2][0] > 0 else 1
        self.projection = (center, basis, FOCAL_LENGTH_PX)
        # Use the existing 4414 full-bumper scoring line with uncertainty near its edge.
        inside = True if x <= -4.87 else False if x >= -4.53 else None
        source = 'field_tags' if used > 1 else 'tracked_tag' if used else 'field_markings'
        return inside, x, z, source, used


def rear_heading(rgb, projection, robot, rail, *, violet=False):
    if rail is None or projection is None:
        return None
    center, basis, focal = projection
    rx, rz = robot
    pixel, _ = project(np.array([[rx, .56, rz]]), center, basis, focal)
    if np.linalg.norm(rail - pixel[0]) > 69:
        return None
    x, y = np.round(rail).astype(int)
    rgb = rgb[y - 34:y + 35, x - 77:x + 78].astype(np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    lit = violet_led(r, g, b) if violet else (g >= 105) & (g - r >= 36) & (g - b >= 28)
    py, px = np.nonzero(lit)
    if len(px) < 24:
        return None
    uv = np.column_stack((px + x - 77, py + y - 34))
    rays = np.column_stack(((uv - OPTICAL_CENTER) / focal, np.ones(len(px)))) @ basis
    if rays[:, 1].max() >= -.18:
        return None
    points = (center + ((.58 - center[1]) / rays[:, 1])[:, None] * rays)[:, [0, 2]]
    back = points.mean(axis=0) - [rx, rz]
    if not .105 < np.linalg.norm(back) < .61:
        return None
    eig, vectors = np.linalg.eigh(np.cov(points.T))
    if eig[1] < .012 or eig[1] < 4 * eig[0]:
        return None
    across = vectors[:, 1]
    front = np.array([across[1], -across[0]])
    if abs(front @ back) < .085:
        return None
    if front @ back > 0:
        front *= -1
    return math.atan2(-front[1], front[0])


def violet_led(red, green, blue):
    return (red >= 100) & (blue >= 140) & (red - green >= 23) & (blue - green >= 62)


def violet_rail(rgb, projection, robot):
    """The same rear indicator can glow violet when the Blue HUB is closed."""
    if projection is None:
        return None
    px, _ = project(np.array([[robot[0], .56, robot[1]]]), *projection)
    x, y = np.round(px[0]).astype(int)
    if not 120 <= x < rgb.shape[1] - 120 or not 75 <= y < rgb.shape[0] - 75:
        return None
    r, g, b = rgb[y - 66:y + 67, x - 108:x + 109].astype(np.int16).transpose(2, 0, 1)
    ys, xs = np.nonzero(violet_led(r, g, b))
    if len(xs) < 24 or np.ptp(xs) > 140 or np.ptp(ys) > 104:
        return None
    return np.array([x - 108 + np.median(xs), y - 66 + np.median(ys)])


def body_rail(rgb, projection, robot, previous):
    """Find the teal trim on 4414 when the green scoring indicator is dark."""
    if projection is None or previous is None:
        return None, None
    center, basis, focal = projection
    rx, rz = robot
    center_uv, _ = project(np.array([[rx, .54, rz]]), center, basis, focal)
    x, y = np.round(center_uv[0]).astype(int)
    if not 110 <= x < rgb.shape[1] - 110 or not 75 <= y < rgb.shape[0] - 75:
        return None, None
    r, g, b = rgb[y - 56:y + 53, x - 103:x + 104].astype(np.int16).transpose(2, 0, 1)
    py, px = np.nonzero((g >= 60) & (g - r >= 32) & (b - r >= 24) & (np.abs(g - b) < 33))
    if len(px) < 45:
        return None, None
    uv = np.column_stack((px + x - 103, py + y - 56))
    rays = np.column_stack(((uv - OPTICAL_CENTER) / focal, np.ones(len(px)))) @ basis
    if rays[:, 1].max() >= -.17:
        return None, None
    points = (center + ((.58 - center[1]) / rays[:, 1])[:, None] * rays)[:, [0, 2]] - [rx, rz]
    # The side trim can resemble the rear rail. Only use it to update a heading we already saw.
    angles = previous + np.linspace(-.63, .63, 17)
    best = None
    for angle in angles:
        c, s = math.cos(angle), math.sin(angle)
        across = points @ np.array([s, c])
        rear = points @ np.array([-c, s])
        on_rail = (abs(across) < .42) & (abs(rear - .38) < .077)
        if on_rail.sum() < 24:
            continue
        spread = np.bincount(np.floor((across[on_rail] + .42) / .07).astype(int), minlength=12)
        covered = (spread >= 2).sum()
        if covered < 8:
            continue
        score = covered + min(1.4, on_rail.sum() / 180.)
        score -= .9 * abs(wrap(angle - previous))
        if best is None or score > best[0]:
            best = score, wrap(angle), np.median(uv[on_rail], axis=0)
    return (best[2], best[1]) if best is not None else (None, None)


class Heading:
    def __init__(self, *, measured_turns=True):
        self.last = None
        self.angle = None
        self.last_seen = -math.inf
        self.measured_turns = measured_turns
        self.turn_keys = None
        self.pending = None

    def predict(self, timestamp, turn, turn_keys=None):
        dt = min(.40, max(0., timestamp - self.last)) if self.last is not None else 0.
        delta = turn * dt
        rate = 4.8
        if self.measured_turns:
            rate = 2.0  # Calibrated against rear-rail headings and actual J/L hold time.
            if turn_keys is not None and self.turn_keys is not None:
                left = turn_keys['j'] - self.turn_keys['j']
                right = turn_keys['l'] - self.turn_keys['l']
                if min(left, right) >= 0 and left + right <= timestamp - self.last + .05:
                    delta = left - right
        return wrap(self.angle + rate * delta) if self.angle is not None else None

    def observe(self, timestamp, observed, turn, marker='rear_rail', turn_keys=None):
        dt = min(.40, max(0., timestamp - self.last)) if self.last is not None else 0.
        predicted = self.predict(timestamp, turn, turn_keys)
        self.turn_keys = turn_keys
        self.last = timestamp
        prior = self.angle
        tracking = timestamp - self.last_seen <= 1.6
        if self.measured_turns and observed is not None and predicted is not None:
            residual = abs(wrap(observed - predicted))
            if marker == 'chassis_trim' and residual > .38:
                observed = None
            elif marker != 'chassis_trim' and residual > .76:
                pending, self.pending = self.pending, (timestamp, observed)
                if (pending is None or timestamp - pending[0] > .45
                        or abs(wrap(observed - pending[1])) > .30 + 3.5 * dt):
                    observed = None
        elif observed is not None and tracking and prior is not None and abs(wrap(observed - prior)) > .42 + 7.5 * dt:
            observed = None
        if observed is not None:
            self.pending = None
            self.angle = observed
            self.last_seen = timestamp
            source = marker
        elif tracking and predicted is not None:
            self.angle = predicted
            source = 'turn_estimate'
        else:
            # Keep the last estimate as a search seed for the dark chassis trim.
            # Driving receives no heading until a marker confirms one again.
            self.angle = predicted
            return None, None, 'unknown'
        omega = (wrap(self.angle - prior) / dt
                 if tracking and self.angle is not None and prior is not None and dt >= .07 else None)
        if omega is not None and abs(omega) > 12:
            omega = None
        return self.angle, omega, source

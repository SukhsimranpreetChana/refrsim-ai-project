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


def violet_led(red, green, blue):
    return (red >= 100) & (blue >= 140) & (red - green >= 23) & (blue - green >= 62)


def violet_rail(rgb, projection, robot):
    """Find 4414's rear indicator where it glows violet, as it does in End Game."""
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


def body_rail(rgb, projection, robot, previous):
    """Find the teal trim on 4414 when the green scoring indicator is dark. Its heading is too rough to steer by
    (median 25-80 degrees off in replays of live matches), so live vision only uses where it is."""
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


# FRSim's response to the gamepad's turn axis, fitted to six replays of live trainer matches (2026-12-08): no turn
# inside a deadband, then a yaw rate proportional to the stick past it, reached after a short lag, starting a fixed
# latency after the command is sent. The old estimate (4.8 rad/s per unit of stick, at once) drifted a median of
# 9.6 degrees a second against the replays' true heading; this model drifts 1.6.
TURN_GAIN = 5.3  # rad/s per unit of stick past the deadband
TURN_DEADBAND = .12
TURN_LAG_S = .07
TURN_LATENCY_S = .17
# How long the turn model carries a heading after the last trusted marker. The rear indicator is dark for most of
# shifts 1 and 3 (25 s each); by then the model's median error had grown to about 20 degrees.
DEAD_RECKONING_S = 30.
# A marker reading must agree with the carried heading, within a margin that widens with its age. Two readings in a
# row that agree with each other replace the estimate anyway, so a wrong estimate cannot lock out the marker.
GATE_RAD = .45
GATE_RAD_PER_S = .12
CONFIRM_S = .8
CONFIRM_RAD = .30


def turn_rate(turn):
    """FRSim's steady yaw rate (rad/s) for a gamepad turn axis value."""
    return TURN_GAIN * math.copysign(max(0., abs(turn) - TURN_DEADBAND), turn)


class Heading:
    """Chassis heading from trusted rear-indicator readings, carried between them by the turn commands sent."""

    def __init__(self):
        self.time = None
        self.angle = None
        self.omega = 0.
        self.target = 0.
        self.pending = []  # (time FRSim starts it, yaw rate), oldest first
        self.last_seen = -math.inf
        self.candidate = None  # (time, angle) of the last reading that disagreed with the estimate

    def command(self, sent, turn, until=None):
        """Record a turn axis value sent at `sent`, held until a newer command or `until` (the input lease)."""
        start = sent + TURN_LATENCY_S
        self.pending = [item for item in self.pending if item[0] < start]
        self.pending.append((start, turn_rate(turn)))
        if until is not None and until > sent:
            self.pending.append((until + TURN_LATENCY_S, 0.))

    def _turn(self, timestamp, commit):
        if self.time is None:
            if commit:
                self.time = timestamp
            return 0.
        now, omega, target, pending = self.time, self.omega, self.target, list(self.pending)
        change = 0.
        while now < timestamp:
            while pending and pending[0][0] <= now:
                target = pending.pop(0)[1]
            stop = min(timestamp, pending[0][0]) if pending else timestamp
            decay = math.exp(-(stop - now) / TURN_LAG_S)
            change += target * (stop - now) + (omega - target) * TURN_LAG_S * (1 - decay)
            omega = target + (omega - target) * decay
            now = stop
        if commit:
            self.time, self.omega, self.target, self.pending = now, omega, target, pending
        return change

    def predict(self, timestamp):
        return wrap(self.angle + self._turn(timestamp, False)) if self.angle is not None else None

    def observe(self, timestamp, observed, marker='rear_rail'):
        """Returns heading, yaw rate, source and seconds since the last trusted reading."""
        change = self._turn(timestamp, True)
        if self.angle is not None:
            self.angle = wrap(self.angle + change)
        if self.candidate is not None:
            self.candidate = self.candidate[0], wrap(self.candidate[1] + change)
        age = timestamp - self.last_seen
        if observed is not None:
            agrees = (self.angle is None or age > DEAD_RECKONING_S
                      or abs(wrap(observed - self.angle)) < GATE_RAD + GATE_RAD_PER_S * age)
            confirmed = (self.candidate is not None and timestamp - self.candidate[0] <= CONFIRM_S
                         and abs(wrap(observed - self.candidate[1])) < CONFIRM_RAD)
            if agrees or confirmed:
                self.angle, self.last_seen, self.candidate = wrap(observed), timestamp, None
                return self.angle, self.omega, marker, 0.
            self.candidate = timestamp, wrap(observed)
        if self.angle is None or age > DEAD_RECKONING_S:
            return None, None, 'unknown', None
        return self.angle, self.omega, 'turn_estimate', round(age, 2)

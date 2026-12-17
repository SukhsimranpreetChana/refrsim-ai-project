"""Localize 4414 from the field tags in its third-person view."""

import math

import numpy as np
from PIL import Image
from scipy.optimize import least_squares

from frsim_field_tags import WORLD_CORNERS, detect_tags


FIELD_SIZE = (1280, 692)
OPTICAL_CENTER = np.array([639.5, 375.5])
FOCAL_LENGTH_PX = 553.59
YAW, PITCH = np.deg2rad([180.062, -29.009])
# Straight behind the robot. Until 2026-12-16 it was 3.744 m back and 0.067 m to one side, so live positions were 0.10 m
# and 0.07 m off in every match with a replay (954 and 972 frames of two matches, and the start of all 40 that day).
FOLLOW_OFFSET = np.array([3.640, 2.5263, 0.])
# The follow camera trails the robot like a low-pass filter with this time constant (972 frames of a recorded match:
# 0.033 m left with it, 0.15 m without). At 3 m/s the robot is 0.36-0.48 m ahead of where the camera alone puts it.
FOLLOW_LAG_S = .15
HOME_CLEAR_X_M = 4.742  # Alliance line plus 0.5 m for the bumper footprint.


def camera_basis(yaw, pitch):
    forward = np.array([np.cos(pitch) * np.cos(yaw), np.sin(pitch), np.cos(pitch) * np.sin(yaw)])
    right = np.array([-np.sin(yaw), 0., np.cos(yaw)])
    return np.stack((right, -np.cross(right, forward), forward))


def image_and_field_points(landmarks, side_sign=1):
    world = np.concatenate([WORLD_CORNERS[tag] for tag in landmarks])
    # Rotate Blue's field coordinates into the calibrated camera convention.
    world *= (side_sign, 1, side_sign)
    pixels = np.array(list(landmarks.values()), dtype=float)
    pixels += .4 * np.sign(pixels - pixels.mean(axis=1, keepdims=True))
    return pixels.reshape(-1, 2), world


def locate_camera(pixels, world, basis, focal):
    directions = np.column_stack(((pixels - OPTICAL_CENTER) / focal, np.ones(len(pixels))))
    rays = directions @ basis
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    # Find the camera center by minimizing distances from field corners to their rays.
    projection = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    rhs = np.einsum('ijk,ik->ij', projection, world)
    return np.linalg.lstsq(projection.reshape(-1, 3), rhs.ravel(), rcond=None)[0]


def project(world, center, basis, focal):
    camera = (world - center) @ basis.T
    return OPTICAL_CENTER + focal * camera[:, :2] / np.maximum(camera[:, 2:3], .1), camera[:, 2]


def fit_camera(landmarks, side_sign=1):
    pixels, world = image_and_field_points(landmarks, side_sign)
    basis = camera_basis(YAW, PITCH)
    center = locate_camera(pixels, world, basis, FOCAL_LENGTH_PX)
    predicted, depths = project(world, center, basis, FOCAL_LENGTH_PX)
    if np.any(depths <= 0):
        return center, np.full(len(landmarks), np.inf)
    return center, np.linalg.norm(predicted - pixels, axis=1).reshape(-1, 4).mean(axis=1)


def fit_calibrated(landmarks, side_sign=1):
    if not landmarks:
        return None, 0
    if len(landmarks) == 1:
        points = next(iter(landmarks.values()))
        if np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1).min() >= 10:
            center, errors = fit_camera(landmarks, side_sign)
            if 2.12 <= center[1] <= 2.87 and errors[0] <= 1.2:
                return center - FOLLOW_OFFSET, 1
        return None, 1

    working = landmarks.copy()
    center, errors = fit_camera(working, side_sign)
    while len(working) > 2 and errors.max() > 2.5:
        del working[list(working)[int(np.argmax(errors))]]
        center, errors = fit_camera(working, side_sign)
    if 2.15 <= center[1] <= 2.85 and errors.max() <= 2.5:
        return center - FOLLOW_OFFSET, len(working)
    return None, len(working)


def rail_pixel(rgb):
    # The green rail stays near the center of 4414's follow camera.
    left, top = 440, 215
    red, green, blue = rgb[top:525, left:840].astype(np.int16).transpose(2, 0, 1)
    y, x = np.nonzero((green >= 105) & (green - red >= 36) & (green - blue >= 28))
    if len(x) < 25:
        return None
    points = np.column_stack((x, y))
    low, middle, high = np.percentile(points, [5, 50, 95], axis=0)
    if np.any(high - low > (210, 110)):
        return None
    return middle + (left, top)


def adjusted_camera(landmarks, previous, side_sign):
    pixels, world = image_and_field_points(landmarks, side_sign)
    centers = pixels.reshape(-1, 4, 2).mean(axis=1)
    if np.ptp(centers, axis=0).max() < 33:
        return None, None, None

    lower = np.array([math.pi - .28, -.95, 360.])
    upper = np.array([math.pi + .28, -.25, 900.])

    def model(values):
        yaw, pitch, focal = values
        basis = camera_basis(yaw, pitch)
        center = locate_camera(pixels, world, basis, focal)
        predicted, depth = project(world, center, basis, focal)
        return center, basis, predicted, depth

    def residual(values):
        center, _, predicted, depth = model(values)
        # Keep the fit near the measured follow-camera height when two tags
        # leave depth weakly constrained. Favor the calibrated focal length.
        return np.r_[(predicted - pixels).ravel(), np.minimum(depth - .1, 0) * 20,
                     (center[1] - FOLLOW_OFFSET[1]) * 1.5, (values[2] - FOCAL_LENGTH_PX) / 180]

    result = least_squares(residual, previous, bounds=(lower, upper),
                           loss='soft_l1', f_scale=2., max_nfev=30)
    center, basis, predicted, depth = model(result.x)
    errors = np.linalg.norm(predicted - pixels, axis=1).reshape(-1, 4).mean(axis=1)
    if np.any(depth <= 0) or not 1.5 <= center[1] <= 4.3:
        errors[:] = np.inf
    return center, result.x, errors


def fit_adjusted(landmarks, pixel, previous, side_sign=1):
    working = landmarks.copy()
    while len(working) >= 2:
        center, params, errors = adjusted_camera(working, previous, side_sign)
        if errors is None:
            return None, None, None
        if errors.max() <= 2.2:
            break
        del working[list(working)[int(np.argmax(errors))]]
    else:
        return None, None, None

    # Use the robot itself when the calibrated camera offset is unreliable.
    yaw, pitch, focal = params
    basis = camera_basis(yaw, pitch)
    ray = np.r_[(pixel - OPTICAL_CENTER) / focal, 1.] @ basis
    if ray[1] >= -.16:
        return None, None, None
    robot = center + (.58 - center[1]) / ray[1] * ray
    chase_distance = np.linalg.norm((robot - center)[[0, 2]])
    if not 2.0 <= chase_distance <= 5.8 or abs(robot[0]) > 8 or abs(robot[2]) > 3.8:
        return None, None, None
    return robot, params, center


def classify_zone(home_x, margin):
    if home_x >= HOME_CLEAR_X_M + margin:
        return True
    if home_x <= HOME_CLEAR_X_M - margin:
        return False
    return None


class ZoneTracker:
    def __init__(self, side_sign=1):
        self.side_sign = side_sign
        self.last_multi_tag = None
        self.adjusted_params = (YAW, PITCH, FOCAL_LENGTH_PX)
        self.projection = None

    def set_projection(self, center, yaw, pitch, focal):
        signs = (self.side_sign, 1., self.side_sign)
        self.projection = (center * signs, camera_basis(yaw, pitch) * signs, focal)

    def recover_camera(self, landmarks, gray, rgb):
        rail = rail_pixel(rgb)
        if rail is None:
            return None, len(landmarks)
        if len(landmarks) >= 2:
            robot, params, center = fit_adjusted(landmarks, rail, self.adjusted_params, self.side_sign)
            if robot is not None:
                self.adjusted_params = params
                self.set_projection(center, *params)
                return robot, len(landmarks)

        # Small distant tags can merge into a few pixels at the normal size.
        scale = 1.25
        enlarged = Image.fromarray(gray).resize((1600, 865), Image.Resampling.BICUBIC)
        detected = detect_tags(np.asarray(enlarged))
        landmarks = {**{tag: corners / scale for tag, corners in detected.items()}, **landmarks}
        if len(landmarks) >= 2:
            robot, params, center = fit_adjusted(landmarks, rail, self.adjusted_params, self.side_sign)
            if robot is not None:
                self.adjusted_params = params
                self.set_projection(center, *params)
                return robot, len(landmarks)
        return None, len(landmarks)

    def observe(self, gray, timestamp, *, rgb=None):
        self.projection = None
        landmarks = detect_tags(gray)
        robot, count = fit_calibrated(landmarks, self.side_sign)
        if robot is not None:
            x, _, z = robot
            if count >= 2:
                self.last_multi_tag = (timestamp, x)
                self.set_projection(robot + FOLLOW_OFFSET, YAW, PITCH, FOCAL_LENGTH_PX)
                return classify_zone(x, .30), x * self.side_sign, z * self.side_sign, 'multiple_tags', count
            return classify_zone(x, .50), x * self.side_sign, z * self.side_sign, 'one_tag', count

        if rgb is not None:
            robot, count = self.recover_camera(landmarks, gray, rgb)
            if robot is not None:
                x, _, z = robot
                return classify_zone(x, .75), x * self.side_sign, z * self.side_sign, 'adjusted_camera', count

        if self.last_multi_tag is not None:
            old_time, old_x = self.last_multi_tag
            elapsed = timestamp - old_time
            if 0 < elapsed <= .36:
                # Account for position error and distance traveled since the last fix.
                zone = classify_zone(old_x, .65 + 5.5 * elapsed)
                if zone is not None:
                    return zone, None, None, 'recent_tags', count
        return None, None, None, 'unknown', count

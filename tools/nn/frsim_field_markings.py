"""Recover a follow-camera pose from field markings visible through the HUB net."""

import numpy as np

from frsim_camera import FOCAL_LENGTH_PX, FOLLOW_OFFSET, OPTICAL_CENTER, PITCH, YAW, camera_basis
from frsim_field_tags import FIELD_CONSTANTS, js_value


INCH = .0254
HALF_WIDTH = js_value(FIELD_CONSTANTS, 'FIELD_W') / 2
HUB_X = js_value(FIELD_CONSTANTS, 'FIELD_L') / 2 - (158.6 + 47 / 2) * INCH
ARM_HEIGHT = (22.25 + 26.25) / 2 * INCH
SEARCH_RADIUS = 1.30


def sample(mask, points, centers, basis):
    camera = (points - centers[:, None]) @ basis.T
    pixels = OPTICAL_CENTER + FOCAL_LENGTH_PX * camera[..., :2] / np.maximum(camera[..., 2:3], .1)
    u, v = np.moveaxis(np.rint(pixels).astype(int), -1, 0)
    valid = (camera[..., 2] > .1) & (0 <= u) & (u < mask.shape[1]) & (0 <= v) & (v < mask.shape[0])
    found = np.zeros_like(valid)
    found[valid] = mask[v[valid], u[valid]]
    return found


def trench_strips(side):
    strips = []
    for wall in (-1, 1):
        # Fixed arm on +Z, hinged arm on -Z. Sample near the wall, away from the pivot.
        extension, front = (8.66, 3) if wall > 0 else (3.25, 2)
        tip = HALF_WIDTH + extension * INCH
        z = wall * np.r_[np.linspace(tip - 1.12, tip - .07, 22), np.linspace(tip + .08, tip + .35, 8)]
        strips.extend(np.column_stack((np.full_like(z, -side * (HUB_X - front * INCH)),
                                       np.full_like(z, ARM_HEIGHT), z)))
    return np.array(strips)


ARMS = {side: trench_strips(side) for side in (-1, 1)}


def locate_markings(rgb, prior, side):
    """Match a thin center stripe and both far trench arms to the calibrated view."""
    x, z = prior
    sign = np.array([side, 1, side])
    offset = FOLLOW_OFFSET * sign
    basis = camera_basis(YAW, PITCH) * sign
    xs = np.arange(-90, 91) * .025
    xs = xs[np.abs(xs - x) <= SEARCH_RADIUS]
    if not len(xs):
        return None

    red, green, blue = np.moveaxis(rgb, -1, 0)
    lo = np.minimum(red, np.minimum(green, blue))
    hi = np.maximum(red, np.maximum(green, blue))
    white = (lo >= 157) & (hi - lo <= 35)
    zline = np.r_[np.linspace(z - 2.4, z - .80, 26), np.linspace(z + .80, z + 2.4, 26)]
    line = np.column_stack((np.zeros_like(zline), np.full_like(zline, .012), zline))
    centers = np.column_stack((xs, np.zeros_like(xs), np.full_like(xs, z))) + offset
    on_line = sample(white, line, centers, basis).reshape(-1, 2, 26).mean(axis=2).min(axis=1)
    off_line = sum(sample(white, line + [dx, 0, 0], centers, basis).mean(axis=1) for dx in (-.09, .09)) / 2
    contrast = on_line - .65 * off_line
    matching_x = xs[(on_line >= .40) & (contrast >= max(.36, contrast.max() - .06))]
    if not len(matching_x) or np.ptp(matching_x) > .15:
        return None

    color = ((red >= 91) & (red.astype(np.int16) - np.maximum(green, blue) >= 59) if side < 0
             else (blue >= 105) & (blue.astype(np.int16) - np.maximum(red, green) >= 49))
    line_x = (matching_x[0] + matching_x[-1]) / 2
    zs = np.arange(-140, 141) * .025
    zs = zs[np.abs(zs - z) <= SEARCH_RADIUS]
    robots = np.array([(cx, 0., cz) for cx in line_x + np.arange(-.045, .046, .03) for cz in zs])
    centers = robots + offset
    arms = ARMS[side]
    hits = sample(color, arms, centers, basis).reshape(-1, 2, 30)
    inside, beyond = hits[:, :, :22].mean(axis=2), hits[:, :, 22:].mean(axis=2)
    above_below = np.concatenate((arms + [0, -.13, 0], arms + [0, .13, 0]))
    spill = sample(color, above_below, centers, basis).reshape(-1, 2, 2, 30)[:, :, :, :22].mean(axis=(1, 2, 3))
    score = inside.mean(axis=1) - .62 * beyond.mean(axis=1) - .51 * spill
    supported = (inside.min(axis=1) >= .56) & (beyond.max(axis=1) <= .37)
    if not supported.any():
        return None
    matched = robots[supported & (score >= max(.43, score[supported].max() - .055))]
    if not len(matched) or np.ptp(matched[:, 2]) > .31:
        return None
    return np.mean(matched, axis=0), basis

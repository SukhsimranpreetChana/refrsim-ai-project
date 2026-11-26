"""Read the AprilTags drawn on the FRSim field in a normalized video frame."""

import ast
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError


def js_value(source, name):
    value = source.split(f'const {name} = ', 1)[1].split(';', 1)[0].strip()
    return ast.literal_eval(value)


FIELD_FILES = Path(__file__).resolve().parents[2] / 'js'
FIELD_RENDERER = (FIELD_FILES / 'field.js').read_text(encoding='utf-8')
FIELD_CONSTANTS = (FIELD_FILES / 'constants.js').read_text(encoding='utf-8')
BIT_X = js_value(FIELD_RENDERER, 'TAG_BIT_X')
BIT_Y = js_value(FIELD_RENDERER, 'TAG_BIT_Y')
TAG_CODES = np.array(js_value(FIELD_RENDERER, 'TAG36H11'), dtype=np.int64)
TAG_BITS = (TAG_CODES[:, None] >> np.arange(35, -1, -1)) & 1

BLACK_CORNERS = np.array(((0, 0), (8, 0), (8, 8), (0, 8)))
SAMPLE_CELLS = np.array([(x + .5, y + .5, 1.) for y in range(-1, 9) for x in range(-1, 9)])
BLACK_BORDER = np.ones((8, 8), dtype=bool)
BLACK_BORDER[1:-1, 1:-1] = False
WHITE_BORDER = np.ones((10, 10), dtype=bool)
WHITE_BORDER[1:-1, 1:-1] = False


def field_corners():
    half_length = js_value(FIELD_CONSTANTS, 'FIELD_L') / 2
    half_width = js_value(FIELD_CONSTANTS, 'FIELD_W') / 2
    half_tag = 6.5 * .0254 / 2
    corners = {}
    for tag, x, z, y, yaw_deg in js_value(FIELD_CONSTANTS, 'APRILTAGS'):
        yaw = np.deg2rad(yaw_deg)
        normal = np.array([np.cos(yaw), 0., -np.sin(yaw)])
        right = np.array([-np.sin(yaw), 0., -np.cos(yaw)]) * half_tag
        up = np.array([0., half_tag, 0.])
        center = np.array([x - half_length, y, half_width - z]) + .003 * normal
        corners[tag] = center + np.array([-right + up, right + up, right - up, -right - up])
    return corners


WORLD_CORNERS = field_corners()


def outer_corners(mask):
    y, x = np.nonzero(mask)
    points = np.column_stack((x, y))
    try:
        points = points[ConvexHull(points).vertices]
    except QhullError:
        return None
    if len(points) < 4:
        return None
    while len(points) > 4:
        incoming = points - np.roll(points, 1, axis=0)
        outgoing = np.roll(points, -1, axis=0) - points
        triangle = np.abs(incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0])
        points = np.delete(points, np.argmin(triangle), axis=0)
    edges = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)
    if edges.min() < 5 or edges.max() > 3 * edges.min():
        return None
    return points


def decode_tag(gray, corners):
    x, y = BLACK_CORNERS.T
    u, v = corners.T
    ones, zeros = np.ones(4), np.zeros(4)
    system = np.empty((8, 8))
    system[::2] = np.column_stack((x, y, ones, zeros, zeros, zeros, -x * u, -y * u))
    system[1::2] = np.column_stack((zeros, zeros, zeros, x, y, ones, -x * v, -y * v))
    try:
        warp = np.append(np.linalg.solve(system, corners.ravel()), 1).reshape(3, 3)
    except np.linalg.LinAlgError:
        return None
    points = SAMPLE_CELLS @ warp.T
    if np.any(np.abs(points[:, 2]) < 1e-8):
        return None
    coords = (points[:, :2] / points[:, 2:3]).T[::-1]
    sampled = ndimage.map_coordinates(gray, coords, order=1, mode='constant').reshape(10, 10)
    inner = sampled[1:-1, 1:-1]
    white, black = np.median(sampled[WHITE_BORDER]), np.median(inner[BLACK_BORDER])
    threshold = (white + black) / 2
    if (white - black < 36 or np.mean(sampled[WHITE_BORDER] > threshold) < .72
            or np.mean(inner[BLACK_BORDER] < threshold) < .85):
        return None

    colors = inner >= threshold
    best = None
    for rotation in range(4):
        bits = np.rot90(colors, rotation)[BIT_Y, BIT_X]
        distances = np.count_nonzero(TAG_BITS != bits, axis=1)
        index = int(np.argmin(distances))
        errors = distances[index]
        tag = index + 1
        if tag in WORLD_CORNERS and errors <= 1 and (best is None or errors < best[2]):
            best = (tag, np.roll(corners, -rotation, axis=0), errors)
    return best


def detect_tags(gray):
    top = round(gray.shape[0] * 91 / 692)
    labels, count = ndimage.label(gray[top:] < 103)
    found = {}
    for label, region in enumerate(ndimage.find_objects(labels, max_label=count), 1):
        if region is None:
            continue
        y, x = region
        width, height = x.stop - x.start, y.stop - y.start
        if min(width, height) < 7 or max(width, height) > min(115, 2.8 * min(width, height)):
            continue
        mask = labels[region] == label
        if not .24 * width * height <= np.count_nonzero(mask) <= .82 * width * height:
            continue
        corners = outer_corners(mask)
        if corners is None:
            continue
        tag = decode_tag(gray, corners + [x.start, y.start + top])
        if tag is not None and (tag[0] not in found or tag[2] < found[tag[0]][1]):
            found[tag[0]] = tag[1:]
    return {tag: corners for tag, (corners, _) in found.items()}

from unittest import TestCase

import numpy as np

from frsim_camera import FOCAL_LENGTH_PX, project
from frsim_live_vision import (BUMP_HEIGHT, BUMP_HALF_DEPTH, FUEL_RADIUS, HUB_X, START, LiveVision, fuel_surface_depth,
                               hopper_fill, visible_fuel)


# The follow camera where the robot starts, from a live log.
CAMERA = (np.array([-7.387, 2.517, -3.640]),
          np.array([[-.0011, 0., 1.], [-.4849, -.8745, -.0005], [.8745, -.4849, .0009]]), FOCAL_LENGTH_PX)


def picture(points, size=(692, 1280)):
    """Yellow FUEL at (x, z) on grey carpet, as the follow camera sees it, the nearest drawn last."""
    image = np.full((*size, 3), 120, np.uint8)
    pixels, depth = project(np.array([[x, FUEL_RADIUS, z] for x, z in points]), *CAMERA)
    rows, columns = np.mgrid[:size[0], :size[1]]
    for k in np.argsort(-depth):
        image[np.hypot(columns - pixels[k, 0], rows - pixels[k, 1]) <= FUEL_RADIUS * CAMERA[2] / depth[k]] = 225, 205, 45
    return image


class PackedFuelTest(TestCase):
    def test_a_packed_pile_is_counted_where_it_lies(self):
        # The staged rows look like one yellow patch. Until 2026-12-16 live vision found none of them, so the FUEL map
        # erased the pile the robot was driving to.
        staged = [(x, z) for x in np.arange(-.87, .88, .155) for z in np.arange(-2.4, 1.3, .155)]
        found, camera = visible_fuel(picture(staged), CAMERA, None)
        self.assertAlmostEqual(len(found) / len(staged), 1., delta=.15)
        x, z = np.array(found).T
        self.assertTrue((np.abs(x) < 1.1).all() and (z > -2.65).all() and (z < 1.5).all(), 'none beside or behind the pile')
        self.assertEqual(camera['size'], (1280, 692))

    def test_separate_fuel_is_found_once_each(self):
        apart = [(x, z) for x in (-2.2, -1.4, -.6) for z in (-1.8, -.9, 0.)]  # clear of the robot
        found, _ = visible_fuel(picture(apart), CAMERA, None)
        self.assertEqual(len(found), len(apart))
        for point in apart:
            self.assertLess(min(np.hypot(*(np.array(point) - f)) for f in found), .12)


class HopperTest(TestCase):
    def test_the_whole_hopper_is_read_whichever_way_the_robot_faces(self):
        robot = -3.747, -3.640      # under CAMERA
        def load(points):
            image = np.full((692, 1280, 3), 45, np.uint8)
            pixels, depth = project(np.array(points), *CAMERA)
            rows, columns = np.mgrid[:692, :1280]
            for (u, v), d in zip(pixels, depth):
                image[np.hypot(columns - u, rows - v) <= FUEL_RADIUS * CAMERA[2] / d] = 225, 205, 45
            return image
        spots = [(robot[0] + a, b, robot[1] + c) for a in np.arange(-.4, .41, .13) for c in np.arange(-.4, .41, .13)
                 for b in (.25, .4, .55)]
        self.assertLess(hopper_fill(load(spots[:1]), CAMERA, robot), .15)
        self.assertGreater(hopper_fill(load(spots), CAMERA, robot), .7)
        left = hopper_fill(load([s for s in spots if s[2] < robot[1]]), CAMERA, robot)
        right = hopper_fill(load([s for s in spots if s[2] > robot[1]]), CAMERA, robot)
        self.assertLess(abs(left - right), .25, 'the same load on either side reads about the same')
        self.assertIsNone(hopper_fill(load(spots), None, robot))
        self.assertIsNone(hopper_fill(load(spots), CAMERA, (None, None)))


class StartingHeadingTest(TestCase):
    def see(self, x, z, phase):
        vision = LiveVision()
        vision.tracker = type('Tracker', (), {'projection': None, 'observe': lambda *a, **k: (True, x, z, 'field_tags', 4)})()
        from PIL import Image
        return vision.observe(Image.new('RGB', (1280, 692), (120, 120, 120)), 10., phase=phase)

    def test_the_heading_is_known_where_frsim_puts_the_robot(self):
        self.assertEqual(self.see(-3.643, -3.707, 'auto')['yaw_rad'], START['yaw'])
        for x, z, phase in ((-3.643, -3.40, 'auto'), (-3.643, 3.707, 'auto'), (-3.643, -3.707, 'shift2')):
            self.assertIsNone(self.see(x, z, phase)['yaw_rad'])


class FuelProjectionTest(TestCase):
    def test_ball_centers_on_both_bump_faces_project_to_the_raised_surface(self):
        for hub in (-HUB_X, HUB_X):
            for dx in (-.37, -.09, .10, .34):
                with self.subTest(hub=hub, dx=dx):
                    center = np.array([hub + np.sign(dx) * 3.1, 2.53, 1.55])
                    elevation = BUMP_HEIGHT * (1 - abs(dx) / BUMP_HALF_DEPTH)
                    point = np.array([hub + dx, FUEL_RADIUS + elevation, 1.52])
                    rays = ((point - center) / 4.3)[None, :]
                    np.testing.assert_allclose(fuel_surface_depth(center, rays), [4.3])

    def test_ball_under_the_trench_projects_to_the_carpet(self):
        center = np.array([-7., 2.53, 3.35])
        point = np.array([-HUB_X, FUEL_RADIUS, 3.35])
        np.testing.assert_allclose(fuel_surface_depth(center, (point - center)[None, :]), [1.])

"""GPU-versus-CPU parity checks.  Skipped when CuPy or a CUDA device is missing.

These tests render small frames with the real kernels and compare them with
values predicted by the NumPy reference in ``gr_physics``.
"""
import contextlib
import dataclasses
import functools
import io
import math
import os
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np

import gr_physics as phys
import gr_raytracer as tracer

try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import cupy
        HAVE_CUDA = cupy.cuda.runtime.getDeviceCount() > 0
except Exception:  # missing package, driver or DLL
    HAVE_CUDA = False

WIDTH, HEIGHT = 640, 360
ORDER_COLOURS = np.array([[45, 255, 80], [255, 55, 220], [45, 190, 255], [255, 185, 35], [235, 235, 235]])


@functools.lru_cache(maxsize=1)
def shared_renderer():
    """One renderer per process, with a small sky: its texture is tested on
    the CPU and is the slowest part of the start-up."""
    parser = tracer.build_parser()
    args = parser.parse_args(["--render-width", str(WIDTH), "--render-height", str(HEIGHT)])
    tracer.check_args(parser, args)
    small_sky = functools.partial(phys.make_sky_texture, width=1024, height=512, stars=6000)
    with mock.patch.object(phys, "make_sky_texture", small_sky):
        return tracer.Renderer(args, log=lambda *_: None)


def pixel_ray(view: tracer.View, x: int, y: int, camera_r: float, width: int = WIDTH, height: int = HEIGHT):
    """Reference camera model: local direction cosine, orbital-plane tangent,
    impact parameter and axial angular momentum of a pixel-centre ray."""
    er, forward, right, up = phys.camera_basis(view.yaw, view.pitch)
    tan_y = math.tan(math.radians(view.fov) / 2.0)
    tan_x = tan_y * width / height
    px = ((x + 0.5) / width * 2.0 - 1.0) * tan_x
    py = (1.0 - (y + 0.5) / height * 2.0) * tan_y
    d = forward + px * right + py * up
    d /= np.linalg.norm(d)
    mu = float(d @ er)
    tangent = d - mu * er
    tangent /= np.linalg.norm(tangent)
    scale = camera_r / math.sqrt(1.0 - 2.0 / camera_r)
    return er, tangent, scale * math.sqrt(1.0 - mu * mu), -scale * (er[2] * d[0] - er[0] * d[2])


def plane_crossing(er, tangent) -> float:
    """Orbital angle at which the ray first crosses the equatorial plane."""
    crossing = math.atan2(-er[1], tangent[1])
    return crossing if crossing > 0.0 else crossing + math.pi


def primary_hit_radius(er, tangent, impact: float, camera_r: float):
    return phys.radius_at_angle(impact, plane_crossing(er, tangent), camera_r, step=0.004)


def averaged_pixels(view: tracer.View, camera_r: float) -> np.ndarray:
    """Mask of the band around the critical ray where the kernel averages many
    samples instead of taking the pixel centre."""
    y, x = np.mgrid[:HEIGHT, :WIDTH]
    radius = np.hypot(x - 0.5 * (WIDTH - 1), y - 0.5 * (HEIGHT - 1))  # in pixels
    pixels_per_unit = 0.5 * HEIGHT / math.tan(math.radians(view.fov) / 2.0)
    return np.abs(radius - math.tan(phys.critical_angle(camera_r)) * pixels_per_unit) < 3.0


def disk_mask(order_image: np.ndarray) -> np.ndarray:
    distance = np.abs(order_image[:, :, None, :].astype(int) - ORDER_COLOURS[None, None]).sum(axis=3)
    return distance.min(axis=2) < 12


@unittest.skipUnless(HAVE_CUDA, "CuPy with a CUDA device is required")
class GpuTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.renderer = shared_renderer()
        cls.args = cls.renderer.a
        cls.view = dataclasses.replace(tracer.view_from_args(cls.args), grid=False)

    def render(self, **changes) -> np.ndarray:
        return self.renderer.render(dataclasses.replace(self.view, **changes))

    @contextlib.contextmanager
    def resolution(self, width: int, height: int):
        self.renderer.set_resolution(width, height)
        try:
            yield
        finally:
            self.renderer.set_resolution(WIDTH, HEIGHT)


class GeodesicTableTests(GpuTestCase):
    def test_transfer_table_matches_quadrature(self):
        impacts, exit_angle = self.renderer.sky_grid.impacts(), self.renderer.pexit.get()
        excess = impacts / phys.B_CRIT - 1.0
        checked = np.flatnonzero(excess > 2.0e-3)[:-1:257]
        self.assertGreater(checked.size, 80)
        for index in checked:
            reference = phys.exit_angle_quadrature(impacts[index], self.args.camera_r, self.args.background_r)
            self.assertAlmostEqual(float(exit_angle[index]), reference, delta=1.0e-5)
        # Next to the critical ray the exit angle grows like -ln(b/b_c - 1),
        # which also means that no ray there was mistaken for a captured one.
        near = (excess > 3.0e-6) & (excess < 1.0e-3)
        slope = np.polyfit(np.log(excess[near]), exit_angle[near], 1)[0]
        self.assertAlmostEqual(slope, -1.0, delta=2.0e-3)
        # Continuous from row to row: no step-sized stairs.
        self.assertLess(float(np.abs(np.diff(exit_angle, 2)).max()), 1.0e-5)

    def test_path_tables_match_reference_orbits(self):
        a, r = self.args, self.renderer
        path, delay, impacts = r.path.get(), r.delay.get(), r.path_grid.impacts()
        compared = 0
        for index in (300, 1200, 3000, 5000, 6500, 7500):
            for column in (40, 150, 260):
                reference = phys.trace_to_angle(impacts[index], column * r.dphi, a.camera_r, step=0.002)
                stored = float(path[index, column])
                if reference is None:
                    self.assertEqual(stored, 0.0)
                elif stored > 0.0:  # rows stop once the ray recedes past 2 r_out
                    self.assertAlmostEqual(1.0 / stored, reference[0], delta=2.0e-5 * reference[0])
                    self.assertAlmostEqual(float(delay[index, column]), reference[1], delta=2.0e-5 * reference[1])
                    compared += 1
        self.assertGreater(compared, 8)

    def test_high_order_images_have_the_reference_position(self):
        # A strip through the hole with about 2e-5 rad per pixel.  On its centre
        # row the ray crosses the disk plane at 90, 270, 450, ... degrees.
        width, height, a = 16384, 16, self.args
        half = 0.175  # tan of the half width; the shadow edge is at 0.170
        view = dataclasses.replace(self.view, thick=False, order_colors=True, pitch=math.radians(20.0),
                                   fov=math.degrees(2.0 * math.atan(half * height / width)))
        with self.resolution(width, height):
            row = self.renderer.render(view)[height // 2].astype(int)
        columns = np.arange(width // 2, width)
        theta = np.arctan(((columns + 0.5) / width * 2.0 - 1.0) * half)
        scale = a.camera_r / math.sqrt(1.0 - 2.0 / a.camera_r)

        def on_disk(column, order):
            b = scale * math.sin(theta[column - width // 2])
            radius = phys.radius_at_angle(b, (order + 0.5) * math.pi, a.camera_r, step=0.004)
            return radius is not None and a.disk_rin <= radius <= a.disk_rout

        def edge(order, inside, outside):
            while abs(outside - inside) > 1:
                middle = (inside + outside) // 2
                inside, outside = (middle, outside) if on_disk(middle, order) else (inside, middle)
            return inside

        critical = width // 2 + int(np.searchsorted(theta, phys.critical_angle(a.camera_r)))
        second = next(c for c in range(critical, width, 4) if on_disk(c, 2))
        first, last = edge(2, second, critical), edge(2, second, second + 200)
        drawn = np.flatnonzero(np.abs(row - ORDER_COLOURS[2]).sum(axis=1) < 12)
        drawn = drawn[drawn > width // 2]
        self.assertGreater(last - first, 10)
        self.assertLessEqual(abs(int(drawn[0]) - first), 1)
        self.assertLessEqual(abs(int(drawn[-1]) - last), 1)
        # The third-order ring is thinner than a pixel even here, but present.
        self.assertGreater(int(row[critical:first - 2, 0].max()), 60)


class ImageTests(GpuTestCase):
    def test_frame_format(self):
        frame, other = self.render(), self.render(disk=False)
        self.assertFalse(np.shares_memory(frame, other))
        self.assertEqual(frame.shape, (HEIGHT, WIDTH, 3))
        self.assertEqual(frame.dtype, np.uint8)
        self.assertGreater(int(frame.max()), 200)

    def test_shadow_has_the_analytic_angular_size(self):
        frame = self.render(disk=False, pitch=0.0)
        black = (frame[HEIGHT // 2] == 0).all(axis=1)
        r = self.args.camera_r
        theta = math.asin(phys.B_CRIT * math.sqrt(1.0 - 2.0 / r) / r)
        tan_x = math.tan(math.radians(self.view.fov) / 2.0) * WIDTH / HEIGHT
        expected = math.tan(theta) / tan_x * WIDTH
        # The two edge pixels are anti-aliased, so they may be partly lit.
        self.assertLessEqual(int(black.sum()), expected)
        self.assertGreaterEqual(int(black.sum()), expected - 2.0)
        columns = np.flatnonzero(black)
        self.assertAlmostEqual(0.5 * (columns[0] + columns[-1]), 0.5 * (WIDTH - 1), delta=0.6)

    def predicted_disk_pixels(self, view: tracer.View, shade):
        """(x, y, expected sRGB triple) for pixels whose primary image lies
        well inside the disk, using only the CPU reference."""
        a = self.args
        samples, averaged = [], averaged_pixels(view, a.camera_r)
        for y in range(8, HEIGHT, 23):
            for x in range(8, WIDTH, 37):
                er, tangent, b, lam = pixel_ray(view, x, y, a.camera_r)
                radius = primary_hit_radius(er, tangent, b, a.camera_r)
                if radius is None or not a.disk_rin + 0.4 < radius < a.disk_rout - 0.4 or averaged[y, x]:
                    continue
                linear = np.asarray(shade(radius, b, lam), dtype=float)
                samples.append((x, y, np.rint(255.0 * phys.srgb_encode(linear))))
        self.assertGreater(len(samples), 40)
        return samples

    def assert_pixels(self, frame, samples, tolerance=2):
        worst = max(float(np.abs(frame[y, x].astype(float) - expected).max()) for x, y, expected in samples)
        self.assertLessEqual(worst, tolerance)

    def test_gray_disk_matches_cpu_flux_shift_and_limb_darkening(self):
        view = dataclasses.replace(self.view, color_mode=0, thick=False, pitch=math.radians(25.0), yaw=0.4)
        a = self.args

        def shade(radius, b, lam):
            g = phys.schwarzschild_g_factor(radius, lam, a.camera_r, view.rotation_sign)
            limb = phys.limb_darkening(phys.emission_cosine(radius, b, lam, view.rotation_sign))
            intensity = phys.disk_flux_profile(radius, a.disk_rin) * g**4 * limb
            return np.full(3, 1.0 - math.exp(-view.exposure * intensity))

        self.assert_pixels(self.renderer.render(view), self.predicted_disk_pixels(view, shade))

    def test_blackbody_disk_matches_cpu_colour(self):
        view = dataclasses.replace(self.view, color_mode=1, thick=False, pitch=math.radians(40.0),
                                   rotation_sign=-1.0, limb_darkening=False)
        a = self.args
        reference_luminance = math.exp(phys.blackbody_log_luminance(view.tmax))

        def shade(radius, b, lam):
            g = phys.schwarzschild_g_factor(radius, lam, a.camera_r, view.rotation_sign)
            temperature = view.tmax * phys.disk_flux_profile(radius, a.disk_rin) ** 0.25 * g
            rgb = phys.blackbody_linear_srgb(temperature)[0] / reference_luminance
            return 1.0 - np.exp(-view.exposure * rgb)

        self.assert_pixels(self.renderer.render(view), self.predicted_disk_pixels(view, shade))

    def test_edge_on_rim_matches_cpu_shift_and_limb_darkening(self):
        # Exactly edge-on, every centre-row ray that reaches r_out hits the
        # wedge's outer rim first, so the pixel is fixed by r = r_out alone.
        view = dataclasses.replace(self.view, color_mode=0, pitch=0.0)
        a = self.args
        flux = phys.disk_flux_profile(a.disk_rout, a.disk_rin)
        frame = self.renderer.render(view)
        worst = 0.0
        for x in range(100, WIDTH - 99, 20):
            _, _, b, lam = pixel_ray(view, x, HEIGHT // 2, a.camera_r)
            g = phys.schwarzschild_g_factor(a.disk_rout, lam, a.camera_r)
            limb = phys.limb_darkening(phys.rim_emission_cosine(a.disk_rout, b, lam))
            expected = round(255.0 * float(phys.srgb_encode(1.0 - math.exp(-view.exposure * flux * g**4 * limb))))
            worst = max(worst, float(np.abs(frame[HEIGHT // 2, x].astype(float) - expected).max()))
        self.assertLessEqual(worst, 2)

    def test_unshifted_disk_depends_on_radius_only(self):
        view = dataclasses.replace(self.view, color_mode=0, thick=False, relativity=False,
                                   limb_darkening=False, pitch=math.radians(30.0))
        a = self.args

        def shade(radius, b, lam):
            return np.full(3, 1.0 - math.exp(-view.exposure * phys.disk_flux_profile(radius, a.disk_rin)))

        frame = self.renderer.render(view).copy()
        self.assert_pixels(frame, self.predicted_disk_pixels(view, shade))
        mask = disk_mask(self.render(order_colors=True, thick=False, pitch=view.pitch))
        mask &= mask[:, ::-1] & ~averaged_pixels(view, a.camera_r)
        difference = np.abs(frame.astype(int) - frame[:, ::-1].astype(int))[mask]
        self.assertLessEqual(int(difference.max()), 2)

    def test_approaching_side_is_brighter_and_reverses_with_spin(self):
        settings = dict(color_mode=0, pitch=math.radians(15.0))
        mask = disk_mask(self.render(order_colors=True, pitch=settings["pitch"]))
        mask &= mask[:, ::-1] & ~averaged_pixels(self.view, self.args.camera_r)
        prograde = self.render(**settings).astype(int)
        retrograde = self.render(rotation_sign=-1.0, **settings).astype(int)
        left = mask.copy()
        left[:, WIDTH // 2:] = False
        # Spin about +y: the left side of the image moves towards the camera.
        self.assertGreater(prograde[left].mean(), 1.3 * prograde[left[:, ::-1]].mean())
        # Reversing the spin is the mirror image.
        self.assertLessEqual(int(np.abs(prograde - retrograde[:, ::-1])[mask].max()), 2)

    def test_image_orders(self):
        orders = self.render(order_colors=True, thick=False, pitch=math.radians(20.0))
        primary = (np.abs(orders.astype(int) - ORDER_COLOURS[0]).sum(axis=2) < 12)
        secondary = (np.abs(orders.astype(int) - ORDER_COLOURS[1]).sum(axis=2) < 12)
        self.assertGreater(int(primary.sum()), 20 * int(secondary.sum()))
        self.assertGreater(int(secondary.sum()), 50)
        limited = self.render(order_colors=True, thick=False, pitch=math.radians(20.0), max_order=0)
        self.assertEqual(int((np.abs(limited.astype(int) - ORDER_COLOURS[1]).sum(axis=2) < 12).sum()), 0)

    def test_thick_and_thin_disks_agree_away_from_edge_on(self):
        pitch = math.radians(35.0)
        thick = disk_mask(self.render(order_colors=True, pitch=pitch))
        thin = disk_mask(self.render(order_colors=True, pitch=pitch, thick=False))
        self.assertLess(int((thick ^ thin).sum()), 0.02 * int(thin.sum()))

    def test_outer_rim_is_continuous_through_edge_on(self):
        # Seen edge-on, the wedge's outer rim at this column is the near side
        # of the r_out circle; its apparent height follows from flat geometry
        # because the ray never comes closer than ~12 M.
        a = self.args
        width, height, column = 1920, 1080, 1400
        with self.resolution(width, height):
            tan_y = math.tan(math.radians(self.view.fov) / 2.0)
            tan_alpha = ((column + 0.5) / width * 2.0 - 1.0) * tan_y * width / height
            alpha = math.atan(tan_alpha)
            distance = a.camera_r * math.cos(alpha) - math.sqrt(
                a.disk_rout**2 - (a.camera_r * math.sin(alpha)) ** 2)
            half_height = a.disk_rout * math.tan(math.radians(self.view.half_opening_deg))
            expected = 2.0 * half_height / distance / (2.0 * tan_y / height * math.cos(alpha))
            counts = []
            for elevation in (0.0, 0.05, 0.1, 0.15, 0.2, 0.24, 0.26, 0.3):
                frame = self.render(order_colors=True, pitch=math.radians(elevation))
                counts.append(int(disk_mask(frame[:, column:column + 1]).sum()))
        self.assertAlmostEqual(counts[0], expected, delta=0.15 * expected)
        for before, after in zip(counts, counts[1:]):
            self.assertLessEqual(abs(after - before), 2, counts)

    def test_supersampling_only_changes_edges(self):
        aliased = self.render(pitch=math.radians(20.0)).astype(int)
        smooth = self.render(pitch=math.radians(20.0), ssaa=3).astype(int)
        difference = np.abs(aliased - smooth).max(axis=2)
        self.assertGreater(int(difference.max()), 20)
        self.assertLess(float((difference > 12).mean()), 0.08)

    def test_photon_ring_is_not_broken_into_dashes(self):
        # Above the disk the second-order ring must be lit all along at one
        # sample per pixel, although it is less than 0.1 px wide at the top.
        with self.resolution(1280, 720):
            frame = self.render(order_colors=True, thick=False, pitch=math.radians(12.0), fov=45.0).astype(int)
        radius = math.tan(phys.critical_angle(self.args.camera_r)) / math.tan(math.radians(22.5)) * 360.0
        blue = []
        for angle in np.radians(np.arange(35.0, 90.0, 0.5)):
            x, y = 639.5 + radius * math.cos(angle), 359.5 - radius * math.sin(angle)
            patch = frame[int(y) - 2:int(y) + 4, int(x) - 2:int(x) + 4]
            blue.append(int((patch[..., 2] - patch[..., 0]).max()))
        self.assertGreater(min(blue), 25)

    def test_turbulent_disk_matches_cpu_pattern(self):
        a, lut = self.args, phys.build_turbulence_lut(self.args.seed)
        for time, sign in ((0.0, 1.0), (12345.6, -1.0)):
            view = dataclasses.replace(self.view, color_mode=0, thick=False, limb_darkening=False, relativity=False,
                                       pitch=math.radians(35.0), yaw=0.3, turbulence=0.6, time=time, rotation_sign=sign)
            frame, worst, count = self.renderer.render(view), 0.0, 0
            averaged = averaged_pixels(view, a.camera_r)
            for y in range(8, HEIGHT, 31):
                for x in range(8, WIDTH, 41):
                    er, tangent, b, _ = pixel_ray(view, x, y, a.camera_r)
                    phi = plane_crossing(er, tangent)
                    hit = phys.trace_to_angle(b, phi, a.camera_r, step=0.004)
                    if (hit is None or not a.disk_rin + 0.4 < hit[0] < a.disk_rout - 0.4
                            or averaged[y, x]):
                        continue
                    n = math.cos(phi) * er + math.sin(phi) * tangent
                    pattern = phys.disk_turbulence(lut, hit[0], math.atan2(n[0], n[2]), time - hit[1], sign)
                    flux = phys.disk_flux_profile(hit[0], a.disk_rin) * phys.turbulent_flux_factor(0.6, pattern)
                    expected = 255.0 * float(phys.srgb_encode(1.0 - math.exp(-view.exposure * flux)))
                    worst, count = max(worst, abs(float(frame[y, x, 0]) - expected)), count + 1
            self.assertGreater(count, 25)
            self.assertLessEqual(worst, 2.0)

    def test_time_only_matters_with_turbulence(self):
        self.assertTrue(np.array_equal(self.render(time=0.0), self.render(time=77.0)))
        self.assertFalse(np.array_equal(self.render(time=0.0, turbulence=0.5), self.render(time=77.0, turbulence=0.5)))

    def test_split_launches_give_the_same_frame(self):
        whole = self.render(ssaa=2)
        with mock.patch.object(tracer, "RAYS_PER_LAUNCH", 50000):
            self.assertTrue(np.array_equal(self.render(ssaa=2), whole))


class PostProcessingTests(GpuTestCase):
    def test_bloom_matches_cpu_reference(self):
        linear = np.random.default_rng(4).uniform(0.0, 1.0, (54, 95, 3)).astype(np.float32) ** 4
        linear[20:26, 40:50] = 0.999
        with self.resolution(95, 54):
            self.renderer._bloom(self.renderer.cp.asarray(linear), 0.35)
            result = self.renderer.read().astype(float)
        expected = np.rint(255.0 * phys.srgb_encode(phys.apply_bloom(linear, 0.35)))
        self.assertLessEqual(float(np.abs(result - expected).max()), 1.0)

    def test_bloom_brightens_the_shadow_and_vanishes_smoothly(self):
        plain, faint, strong = (self.render(bloom=s).astype(int) for s in (0.0, 1.0e-6, 0.3))
        self.assertLessEqual(int(np.abs(plain - faint).max()), 1)
        shadow = (plain == 0).all(axis=2)
        self.assertGreater(int(shadow.sum()), 1000)
        self.assertGreater(int(strong[shadow].max()), 20)

    def test_resampling_to_the_window(self):
        self.renderer.trace(self.view)
        full = self.renderer.read().copy()
        same = self.renderer.present((WIDTH, HEIGHT))
        self.assertTrue(np.array_equal(same[..., 2::-1], full))  # BGRA -> RGB
        self.assertTrue((same[..., 3] == 255).all())
        half = self.renderer.present((WIDTH // 2, HEIGHT // 2))[..., 2::-1].astype(float)
        # Tent of half-width 2 around each output pixel: weights 1/8, 3/8, 3/8, 1/8.
        padded = np.pad(phys.srgb_decode(full / 255.0), ((1, 1), (1, 1), (0, 0)), mode="edge")
        rows = sum(w * padded[i:i + HEIGHT:2][:HEIGHT // 2] for i, w in enumerate((0.125, 0.375, 0.375, 0.125)))
        expected = sum(w * rows[:, i:i + WIDTH:2][:, :WIDTH // 2] for i, w in enumerate((0.125, 0.375, 0.375, 0.125)))
        self.assertLessEqual(float(np.abs(half - 255.0 * phys.srgb_encode(expected)).max()), 1.0)
        self.assertEqual(self.renderer.present((1001, 333)).shape, (333, 1001, 4))
        # A screenshot must not overwrite the frame that is on display.
        self.assertFalse(np.shares_memory(self.renderer.present((64, 36)), self.renderer.read()))


class ViewerTests(GpuTestCase):
    def run_viewer(self, script, *argv):
        """Run the real event loop on SDL's dummy driver.  ``script`` is called
        with the frame number after every flip and returns events to post."""
        with mock.patch.dict(os.environ, SDL_VIDEODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1"):
            try:
                import pygame
            except ImportError:
                self.skipTest("pygame-ce is not installed")
            frames, traced, flip = [0], [], pygame.display.flip

            def on_flip():
                flip()
                for event in script(pygame, frames[0]):
                    pygame.event.post(event)
                frames[0] += 1

            trace = self.renderer.trace
            with (mock.patch.object(pygame.display, "flip", on_flip),
                  mock.patch.object(tracer, "Renderer", lambda a: self.renderer),
                  mock.patch.object(self.renderer, "trace", lambda v: (traced.append(dataclasses.replace(v)), trace(v))),
                  contextlib.redirect_stdout(io.StringIO())):
                try:
                    tracer.main(["--render-width", str(WIDTH), "--render-height", str(HEIGHT), *argv])
                finally:
                    self.renderer.set_resolution(WIDTH, HEIGHT)
            return traced

    def test_every_key_works_and_still_frames_are_not_retraced(self):
        names = ("F12 c h z x j v l k o p a t PAGEUP PAGEDOWN SPACE t b b MINUS EQUALS COMMA PERIOD F1 F2 TAB r").split()

        def script(pygame, frame):
            step, phase = divmod(frame, 3)  # two idle frames after every key
            if step == len(names):
                return [pygame.event.Event(pygame.QUIT)]
            return [] if phase else [pygame.event.Event(pygame.KEYDOWN, key=getattr(pygame, "K_" + names[step]))]

        before = os.getcwd()
        with tempfile.TemporaryDirectory() as folder:
            os.chdir(folder)
            try:
                traced = self.run_viewer(script)
                saved = [name for name in os.listdir(folder) if name.startswith("screenshot_")]
            finally:
                os.chdir(before)
        self.assertEqual(len(saved), 1)
        # The turbulence runs for a few frames; everything else is one trace per change.
        self.assertLess(len(traced), len(names) + 16)
        self.assertGreater(max(v.time for v in traced), 0.0)

    def test_order_limit_and_exposure_keys(self):
        def script(pygame, frame):
            press = lambda **event: [pygame.event.Event(pygame.KEYDOWN, **event)]
            # On a Turkish keyboard "=" is Shift+0, so only the text identifies it.
            steps = [press(key=pygame.K_p), press(key=pygame.K_0, unicode="="), press(key=pygame.K_ESCAPE)]
            return steps[min(frame, 2)]

        traced = self.run_viewer(script, "--max-order", "5")
        self.assertEqual([v.max_order for v in traced[1:]], [5, 0, 0])
        self.assertGreater(traced[-1].exposure, traced[0].exposure)


if __name__ == "__main__":
    unittest.main()

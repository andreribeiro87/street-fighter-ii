"""Engine-boundary checks that do not need a display."""

from __future__ import annotations

import unittest

from street_fighter_ii.engine.headless import HeadlessEngine
from street_fighter_ii.engine.pygame_engine import fit_rect
from street_fighter_ii.game.rules import LOGICAL_HEIGHT, LOGICAL_WIDTH


class LetterboxTests(unittest.TestCase):
    """Regression: the window was stretched and pillarboxed instead of fitted."""

    def test_exact_multiple_fills_the_window(self) -> None:
        self.assertEqual(
            fit_rect(1152, 672, LOGICAL_WIDTH, LOGICAL_HEIGHT), (0, 0, 1152, 672)
        )

    def test_aspect_ratio_is_preserved(self) -> None:
        content_ratio = LOGICAL_WIDTH / LOGICAL_HEIGHT
        for window in [
            (1600, 900),
            (800, 600),
            (1280, 720),
            (1000, 1000),
            (1920, 1080),
        ]:
            _x, _y, width, height = fit_rect(*window, LOGICAL_WIDTH, LOGICAL_HEIGHT)
            self.assertAlmostEqual(
                width / height, content_ratio, places=2, msg=str(window)
            )

    def test_content_never_exceeds_the_window(self) -> None:
        for window in [(1600, 900), (800, 600), (300, 200), (384, 224), (2000, 400)]:
            x, y, width, height = fit_rect(*window, LOGICAL_WIDTH, LOGICAL_HEIGHT)
            self.assertGreaterEqual(x, 0)
            self.assertGreaterEqual(y, 0)
            self.assertLessEqual(x + width, window[0])
            self.assertLessEqual(y + height, window[1])

    def test_extra_height_becomes_letterbox_bars(self) -> None:
        x, y, width, height = fit_rect(1152, 700, LOGICAL_WIDTH, LOGICAL_HEIGHT)
        self.assertEqual((x, width), (0, 1152))
        self.assertEqual(height, 672)
        self.assertEqual(y, 14, "leftover space must be split evenly top and bottom")

    def test_extra_width_becomes_pillarbox_bars(self) -> None:
        x, _y, width, height = fit_rect(1600, 900, LOGICAL_WIDTH, LOGICAL_HEIGHT)
        self.assertEqual(height, 896)
        self.assertEqual(width, 1536)
        self.assertEqual(x, 32)

    def test_window_smaller_than_canvas_still_fits(self) -> None:
        _x, _y, width, height = fit_rect(300, 200, LOGICAL_WIDTH, LOGICAL_HEIGHT)
        self.assertLessEqual(width, 300)
        self.assertLessEqual(height, 200)
        self.assertAlmostEqual(width / height, LOGICAL_WIDTH / LOGICAL_HEIGHT, places=2)

    def test_degenerate_sizes_are_safe(self) -> None:
        self.assertEqual(fit_rect(0, 0, LOGICAL_WIDTH, LOGICAL_HEIGHT), (0, 0, 0, 0))


class HeadlessEngineTests(unittest.TestCase):
    def test_draw_calls_are_recorded_and_frames_counted(self) -> None:
        engine = HeadlessEngine()
        engine.open("test", LOGICAL_WIDTH, LOGICAL_HEIGHT)
        engine.load_image("x", "x.png")
        engine.begin_frame()
        engine.draw_image("x", (0, 0, 4, 4), (10, 10))
        engine.draw_rect((0, 0, 2, 2), (255, 0, 0))
        engine.draw_ellipse((0, 0, 4, 4), (0, 255, 0))
        engine.draw_text("hi", (0, 0))
        engine.end_frame()
        self.assertEqual(engine.frames, 1)
        self.assertEqual(len(engine.records), 4)

    def test_unknown_image_fails_loudly(self) -> None:
        engine = HeadlessEngine()
        engine.open("test", LOGICAL_WIDTH, LOGICAL_HEIGHT)
        engine.begin_frame()
        with self.assertRaises(KeyError):
            engine.draw_image("missing", (0, 0, 1, 1), (0, 0))


if __name__ == "__main__":
    unittest.main()


class BitmapFontTests(unittest.TestCase):
    """The arcade font rip is a 16-column grid of 8x8 glyphs from ASCII space."""

    def test_headless_engine_records_the_font(self) -> None:
        engine = HeadlessEngine()
        engine.open("test", LOGICAL_WIDTH, LOGICAL_HEIGHT)
        engine.load_bitmap_font("font.arcade", "font.png", origin=(1, 1), glyph=(8, 8))
        self.assertIn("font.arcade", engine.bitmap_fonts)
        self.assertEqual(engine.bitmap_fonts["font.arcade"][1], (8, 8))

    def test_measure_text_scales_with_size(self) -> None:
        engine = HeadlessEngine()
        engine.open("test", LOGICAL_WIDTH, LOGICAL_HEIGHT)
        engine.load_bitmap_font("font.arcade", "font.png")
        small = engine.measure_text("ABC", size=8)
        large = engine.measure_text("ABC", size=16)
        self.assertEqual(small[0] * 2, large[0])
        self.assertEqual(large[1], 16)

    def test_text_fits_the_logical_canvas(self) -> None:
        engine = HeadlessEngine()
        engine.open("test", LOGICAL_WIDTH, LOGICAL_HEIGHT)
        engine.load_bitmap_font("font.arcade", "font.png")
        for text, size in [
            ("STREET FIGHTER II", 16),
            ("Multiplayer on local network", 8),
            ("W/S or arrows to choose - Enter to confirm", 8),
            ("RYU WINS THE ROUND", 8),
        ]:
            width, _height = engine.measure_text(text, size=size)
            self.assertLessEqual(width, LOGICAL_WIDTH, f"{text!r} overflows the canvas")

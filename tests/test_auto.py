"""End-to-end checks for automatic screenshot recognition."""

from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageOps

from line_app.auto import recognize_auto

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "samples/unboxed/code.png"
PRINT = ROOT / "samples/unboxed/printed_consolas.png"
HAND = ROOT / "reports/punctuation/mixed_line_example.png"
GRID = ROOT / "samples/grid.png"
if not GRID.exists():
    GRID = next((ROOT / "samples/grid_generated").glob("grid_05_*.png"))


class AutoTests(unittest.TestCase):
    def test_grid_with_margins(self):
        with Image.open(GRID) as grid:
            padded = ImageOps.expand(grid.convert("L"), (11, 20, 15, 7), fill=255)
        for image in (padded, ImageOps.invert(padded)):
            result = recognize_auto(image)
            self.assertEqual(result["mode"], "grid")
            self.assertEqual(result["cells"], 5)
            self.assertEqual(result["text"], "A-7#9")

    def test_grid_inference_and_validation(self):
        for cells in range(2, 9):
            with self.subTest(cells=cells):
                row = Image.new("L", (60 * cells, 60), 255)
                draw = ImageDraw.Draw(row)
                for i in range(cells):
                    draw.rectangle((60 * i, 0, 60 * i + 59, 59), outline=0)
                    draw.text((60 * i + 22, 20), "3", fill=0, font_size=22)
                self.assertEqual(recognize_auto(row)["cells"], cells)
        for count in (0, 9, True, 2.5):
            with self.assertRaises(ValueError):
                recognize_auto(row, "grid", cells=count)

    def test_label_and_handwriting(self):
        for source, mode, text in ((PRINT, "printed", "Ab07+Q-#/%"),
                                   (HAND, "handwritten", "AB.05,AB:97;6Q")):
            with self.subTest(mode=mode), Image.open(source) as image:
                result = recognize_auto(image)
                self.assertEqual(result["mode"], mode)
                self.assertEqual(result["text"], text)
                self.assertEqual(len(result["glyphs"]), len(text))

    def test_code_with_blank_lines(self):
        with Image.open(CODE) as image:
            result = recognize_auto(ImageOps.invert(image))
            self.assertEqual(result["mode"], "code")
            self.assertIn("\n\ndef total(items):\n    count = 0", result["text"])
            self.assertEqual(result["text"], recognize_auto(image, "code")["text"])

    def test_dark_image_on_a_white_web_page(self):
        with Image.open(CODE) as image:
            padded = ImageOps.expand(ImageOps.invert(image), (12, 17, 20, 13), fill=255)
            original = recognize_auto(image, "code")
            captured = recognize_auto(padded)
        self.assertEqual(captured["mode"], "code")
        self.assertEqual(captured["text"], original["text"])
        x, y, a, b = original["boxes"][0]
        self.assertEqual(captured["boxes"][0], (x + 12, y + 17, a + 12, b + 17))

    def test_notebook(self):
        with Image.open(CODE) as image:
            page = Image.new("L", (image.width + 80, image.height + 60), 255)
            draw = ImageDraw.Draw(page)
            draw.rectangle((10, 10, image.width + 49, image.height + 9), fill=249)
            draw.line((40, 10, 40, image.height + 9), fill=226)
            page.paste(image, (50, 10))
            draw.text((50, image.height + 17), "output", fill=0)
        result = recognize_auto(page)
        self.assertEqual(result["mode"], "code")
        self.assertNotIn("output", result["text"])
        self.assertIn("count += v ** 2", result["text"])

    def test_mode_override_and_fallback(self):
        with Image.open(PRINT) as image, patch("line_app.auto.recognize_code", side_effect=ValueError):
            self.assertEqual(recognize_auto(image)["mode"], "printed")
            with self.assertRaises(ValueError):
                recognize_auto(image, "code")
            with self.assertRaises(ValueError):
                recognize_auto(image, "unknown")

    def test_empty_input(self):
        for shade in (0, 128, 255):
            with self.assertRaises(ValueError):
                recognize_auto(Image.new("L", (400, 90), shade))

    def test_dense_unreadable_image(self):
        stripes = Image.frombytes("L", (1024, 512), b"\0\xff" * (512 * 512))
        with self.assertRaises(ValueError):
            recognize_auto(stripes)

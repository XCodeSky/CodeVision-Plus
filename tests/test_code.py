"""Regression tests for code layout, whitespace, and page selection."""

import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from line_app import recognize_line
from line_app.code import recognize_code
from line_app.code_pdf import render_code_page

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "unboxed" / "code.png"
EXPECTED = '''import numpy as np

def total(items):
    count = 0
    for i, v in enumerate(items):
        if v >= 2:
            count += v ** 2
    return count

a = np.array([0, 1, 2, 3])
print(f"sum = {total(a)}")'''


class CodeTests(unittest.TestCase):
    def test_indentation_and_quotes(self):
        with Image.open(SAMPLE) as image:
            for source in (image, ImageOps.invert(image)):
                result = recognize_line(source, "code")
                self.assertEqual(result["text"], EXPECTED)
                self.assertEqual(result["lines"], EXPECTED.splitlines())
                self.assertEqual(len(result["glyphs"]), len(result["boxes"]))
                self.assertEqual(result["glyphs"][-1]["line"], 11)
                self.assertEqual("".join(g["char"] for g in result["glyphs"]),
                                 "".join(EXPECTED.split()))

    def test_multiple_cells_exclude_numbers_and_output(self):
        with Image.open(SAMPLE) as image:
            page = Image.new("L", (image.width + 80, 2 * image.height + 120), 255)
            draw = ImageDraw.Draw(page)
            for y in (10, image.height + 80):
                draw.rectangle((10, y, image.width + 49, y + image.height - 1), fill=249)
                draw.line((40, y, 40, y + image.height - 1), fill=226)
                draw.text((19, y + 12), "1", fill=75)
                page.paste(image, (50, y))
                draw.text((50, y + image.height + 5), "sum = 13", fill=0)
        self.assertEqual(recognize_code(page, require_blocks=True)["text"],
                         EXPECTED + "\n\n" + EXPECTED)

    def test_missing_input(self):
        with self.assertRaises(ValueError):
            recognize_code(Image.new("L", (200, 60), 255))
        with Image.open(SAMPLE) as image, self.assertRaises(ValueError):
            recognize_code(image, require_blocks=True)

    def test_pdf_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "example.pdf"
            Image.new("RGB", (100, 50), "white").save(path)
            page, pixels = render_code_page(path, 1)
            self.assertEqual(page, 1)
            self.assertEqual(pixels.mode, "L")
            self.assertIsNone(render_code_page(path, choose_page=lambda count: None))
            for page in (0, 2):
                with self.assertRaises(ValueError):
                    render_code_page(path, page)

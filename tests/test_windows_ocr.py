"""System OCR integration tests independent of language packs or installed fonts."""

import unittest
from unittest.mock import patch

from PIL import Image

from line_app import windows_ocr as ocr


def _word(text, n, x, y, width):
    return dict(text=text, line=n, x=x, y=y, width=width, height=20)


class SystemTextTests(unittest.TestCase):
    def test_mixed_lines_and_word_bounds(self):
        image = Image.new("L", (180, 60), 255)
        image.putpixel((10, 10), 0)
        results = {
            "zh-Hans-CN": [
                _word("中", 1, 10, 12, 20), _word("文", 1, 30, 12, 20),
                _word("。", 1, 51, 12, 20), _word("HellO", 2, 11, 68, 40),
            ],
            "en-US": [_word("Hello", 1, 12, 68, 42), _word("world!", 1, 64, 68, 50)],
        }
        with patch.object(ocr.os, "name", "nt"), patch.object(ocr, "_read_languages", return_value=results):
            result = ocr.recognize_system(image)
        self.assertEqual(result["mode"], "text")
        self.assertEqual(result["text"], "中文。\nHello world!")
        self.assertEqual(result["language"], "mixed")
        self.assertEqual(result["words"][0], dict(text="中", line=1, x=1, y=2, width=10, height=10))
        self.assertEqual(result["words"][-1]["line"], 2)

    def test_english_only(self):
        words = [_word("One", 1, 8, 20, 20), _word("two", 1, 36, 20, 20)]
        self.assertEqual(ocr._select_rows({"en-US": words}), ("en-US", [words]))
        with self.assertRaises(ValueError):
            ocr._select_rows({"en-US": []})

    def test_blank_image_does_not_start_ocr(self):
        with patch.object(ocr.os, "name", "nt"), patch.object(ocr, "_read_languages") as read:
            with self.assertRaises(ValueError):
                ocr.recognize_system(Image.new("L", (200, 50), 255))
            read.assert_not_called()

    def test_unsupported_system(self):
        with patch.object(ocr.os, "name", "posix"), self.assertRaises(ValueError):
            ocr.recognize_system(Image.new("L", (200, 50), 255))

"""Local browser protocol and reader selection, without desktop integration changes."""

import base64
from io import BytesIO
import hashlib
import json
from pathlib import Path
import struct
import unittest
from unittest.mock import patch

from PIL import Image

from browser import host

ROOT = Path(__file__).resolve().parents[1]


def encoded_image(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def message(payload):
    raw = json.dumps(payload).encode()
    return struct.pack("<I", len(raw)) + raw


class BrowserTests(unittest.TestCase):
    def test_origin_and_permissions(self):
        manifest = json.loads((ROOT / "browser/extension/manifest.json").read_text(encoding="utf-8"))
        digest = hashlib.sha256(base64.b64decode(manifest["key"])).hexdigest()
        identifier = "".join(chr(97 + int(c, 16)) for c in digest[:32])
        self.assertEqual(host.ORIGIN, f"chrome-extension://{identifier}/")
        self.assertNotIn("host_permissions", manifest)
        self.assertEqual(set(manifest["permissions"]), {"nativeMessaging", "activeTab", "storage"})
        for path in manifest["icons"].values():
            self.assertTrue((ROOT / "browser/extension" / path).is_file())

    def test_stream_and_unicode(self):
        image = Image.new("L", (30, 16), 255)
        image.putpixel((4, 4), 0)
        request = {"id": 11, "mode": "text", "png": encoded_image(image)}
        reply = {"mode": "text", "text": "第一行\n    hello"}
        reader = BytesIO(message(request) + message(dict(request, id=12, png="?")))
        writer = BytesIO()
        with patch("line_app.windows_ocr.recognize_system", return_value=reply):
            host.serve(reader, writer)
        writer.seek(0)
        first = json.loads(writer.read(struct.unpack("<I", writer.read(4))[0]))
        self.assertEqual(first["text"], reply["text"])
        self.assertTrue(first["ok"])
        second = json.loads(writer.read(struct.unpack("<I", writer.read(4))[0]))
        self.assertEqual(second, {"id": 12, "ok": False, "error": "invalid"})
        self.assertEqual(writer.read(), b"")

    def test_invalid_input(self):
        for bad in (b"", b"xyz", struct.pack("<I", host.MAX_REQUEST + 1), b"\x02\x00\x00\x00!"):
            writer = BytesIO()
            host.serve(BytesIO(bad), writer)
            self.assertFalse(writer.getvalue())
        for mode, cells in (("other", None), ("auto", 5), ("grid", 20), ("grid", True)):
            request = {"id": 1, "mode": mode, "cells": cells, "png": ""}
            self.assertEqual(host.handle(request)["error"], "invalid")
        with patch.object(host, "recognize") as read:
            for dims, error in [((100, 100), "noText"), ((4097, 5), "sizeError")]:
                png = encoded_image(Image.new("L", dims, 255))
                self.assertEqual(host.handle({"id": 3, "png": png})["error"], error)
            read.assert_not_called()

    def test_sparse_system_guesses_do_not_replace_handwriting(self):
        guesses = {"text": "random guesses across strokes", "words": [
            {"line": 1, "x": 17, "width": 32, "height": 17}
        ], "mode": "text"}
        with Image.open(ROOT / "reports/punctuation/mixed_line_example.png") as image:
            with patch("line_app.windows_ocr.recognize_system", return_value=guesses):
                result = host.recognize(image.convert("L"))
        self.assertEqual(result["mode"], "handwritten")
        self.assertEqual(result["text"], "AB.05,AB:97;6Q")

    def test_paragraph(self):
        words = [{"line": 1, "x": 0, "width": 100, "height": 17}]
        result = {"text": "Read these words", "words": words, "mode": "text"}
        image = Image.new("L", (110, 30), 255)
        image.paste(0, (20, 5, 90, 16))
        with patch("line_app.windows_ocr.recognize_system", return_value=result):
            self.assertEqual(host.recognize(image), result)

    def test_fallback_without_language_pack(self):
        with Image.open(ROOT / "samples/unboxed/code.png") as image:
            with patch("line_app.windows_ocr.recognize_system", side_effect=ValueError):
                result = host.recognize(image.convert("L"))
        self.assertEqual(result["mode"], "code")
        self.assertIn("\n\n", result["text"])
        self.assertIn("\n            count += v ** 2", result["text"])

"""Native messaging host for the CodeVision Plus browser extension."""

import base64
from io import BytesIO
import json
import os
from pathlib import Path
import re
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

ORIGIN = "chrome-extension://kokjmhgikgkhgdhjgjfhgdanfegkhkad/"
MAX_REQUEST = 25 * 1024 * 1024
MAX_REPLY = 1024 * 1024
MODES = ("auto", "code", "grid", "handwritten", "printed", "text")
CODE = re.compile(r"(?:\b(?:import|def|class|function|return|print|const|let|var)\b"
                  r"|[=(){}\[\]<>_]|[a-zA-Z]\.\w+\()")
HAN = re.compile(r"[\u3400-\u9fff]{3,}")
WORDS = re.compile(r"[A-Za-z]{2,}")


def _covers_text(image, words):
    """Reject sparse OCR guesses on a line of irregular handwritten strokes."""
    import numpy as np

    if not words:
        return False
    if len({word["line"] for word in words}) >= 3:
        return True
    gray = np.asarray(image)
    signal = np.abs(gray.astype(np.float32) - np.float32(np.median(gray)))
    ink = (signal > max(22, .22 * signal.max())).any(axis=0)
    covered = np.zeros_like(ink)
    for word in words:
        pad = round(.2 * word["height"])
        start = max(0, word["x"] - pad)
        covered[start:word["x"] + word["width"] + pad] = True
    return np.count_nonzero(covered & ink) >= .82 * max(1, np.count_nonzero(ink))


def recognize(image, mode="auto", cells=None):
    from line_app.auto import _grid_frame, _paper, recognize_auto
    from line_app.windows_ocr import recognize_system

    if mode == "text":
        return recognize_system(image)
    if mode != "auto":
        return recognize_auto(image, mode, cells)

    # Check for paragraphs before the more expensive character models.
    import numpy as np
    from line_app.code_blocks import find_code_blocks
    if find_code_blocks(np.asarray(image)) != [(0, 0, *image.size)]:
        try:
            return recognize_auto(image, "code")
        except ValueError:
            pass
    if _grid_frame(_paper(np.asarray(image))[1]):
        return recognize_auto(image, "grid")
    try:
        system = recognize_system(image)
    except ValueError:
        system = None
    text = system["text"] if system else ""
    latin = WORDS.findall(text)
    has_han = bool(HAN.search(text) or re.fullmatch(r"[\u3400-\u9fff]{1,2}[。！？]?", text))
    code_like = bool(CODE.search(text))
    reliable = bool(system and _covers_text(image, system["words"]))
    if reliable and not code_like and (has_han or len(latin) >= 3):
        return system
    try:
        result = recognize_auto(image)
    except ValueError:
        if system and (has_han or latin):
            return system
        raise

    if reliable and result["mode"] not in {"grid", "code"}:
        if has_han or len(latin) >= 3:
            return system
        if not code_like and " " in text and len(text) >= 4:
            return system
        if result["mode"] == "handwritten" and re.fullmatch(r"[A-Za-z]{4,}[.!?]?", text):
            return system
    return result


def handle(request):
    from PIL import Image

    if not isinstance(request, dict) or type(request.get("id")) is not int:
        return {"ok": False, "error": "invalid"}
    response = {"id": request["id"], "ok": False}
    mode = request.get("mode", "auto")
    cells = request.get("cells")
    if (mode not in MODES or not isinstance(request.get("png"), str) or
            cells is not None and (mode != "grid" or type(cells) is not int or not 2 <= cells <= 8)):
        return dict(response, error="invalid")
    try:
        pixels = base64.b64decode(request["png"], validate=True)
        with Image.open(BytesIO(pixels), formats=("PNG",)) as decoded:
            if (decoded.width * decoded.height > 8_000_000 or max(decoded.size) > 4096
                    or min(decoded.size) < 4):
                return dict(response, error="sizeError")
            image = decoded.convert("L")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return dict(response, error="invalid")
    lo, hi = image.getextrema()
    if hi - lo < 12:
        return dict(response, error="noText")
    try:
        result = recognize(image, mode, cells)
    except ValueError:
        return dict(response, error={"grid": "gridError", "text": "systemError"}.get(mode, "noText"))
    except (ImportError, OSError):
        return dict(response, error="unavailable")
    if not result["text"].strip():
        return dict(response, error="noText")
    return dict(response, ok=True, text=result["text"], mode=result["mode"],
                review=any(g["suspicious"] for g in result.get("glyphs", [])))


def serve(reader, writer):
    while True:
        header = reader.read(4)
        if len(header) != 4:
            return
        size, = struct.unpack("<I", header)
        if not 0 < size <= MAX_REQUEST:
            return
        raw = reader.read(size)
        if len(raw) != size:
            return
        request = None
        try:
            request = json.loads(raw)
            answer = handle(request)
        except Exception:
            # Do not echo paths, screenshots or internal errors to the page.
            number = request.get("id") if isinstance(request, dict) else None
            answer = {"id": number if type(number) is int else None, "ok": False, "error": "failed"}
        data = json.dumps(answer, ensure_ascii=False).encode("utf-8")
        if len(data) >= MAX_REPLY:
            data = json.dumps({"id": answer.get("id"), "ok": False, "error": "sizeError"}).encode()
        writer.write(struct.pack("<I", len(data)) + data)
        writer.flush()
        del raw, request, data, answer


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] != ORIGIN:
        raise SystemExit("Start this host from CodeVision Plus.")
    import msvcrt

    for stream in (sys.stdin, sys.stdout):
        msvcrt.setmode(stream.fileno(), os.O_BINARY)
    # The browser expects exclusively length-prefixed output, including at startup.
    pipe = sys.stdout.buffer
    sys.stdout = sys.stderr
    serve(sys.stdin.buffer, pipe)

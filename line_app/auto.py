"""Choose an existing reader for a cropped screenshot without writing it to disk."""

import numpy as np

from grid_app.config import ASPECT_TOLERANCE, MAX_CELLS, MIN_CELLS
from grid_app.labels import CHARACTERS
from grid_app.predictor import ModelFileError, join_text, predict_cells
from grid_app.splitting import BlankCellError, GridShapeError, check_shape, prepare_cells

from .code import _row_spans, recognize_code
from .code_blocks import find_code_blocks
from .handwritten import _default_model, recognize_handwritten
from .printed import recognize_printed


def _paper(gray):
    white = np.median(gray)
    if white < 128:
        white = 255 - white
        gray = 255 - gray
    contrast = white - np.quantile(gray, .002)
    return gray, gray < white - max(20, .20 * contrast)


def _panel(gray):
    """Remove the opposite-colored page around a dark or light screenshot."""
    h, w = gray.shape
    center = np.median(gray[h // 4:h - h // 4, w // 4:w - w // 4])
    background = gray >= center - 45 if center >= 128 else gray <= center + 45
    rows = np.flatnonzero(background.sum(axis=1) > .20 * w)
    cols = np.flatnonzero(background.sum(axis=0) > .20 * h)
    if len(rows) < .3 * h or len(cols) < .3 * w:
        return None
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    left, right = int(cols[0]), int(cols[-1]) + 1
    if (left, top, right, bottom) == (0, 0, w, h):
        return None
    return left, top, right, bottom


def _grid_frame(mask):
    """Find a row with a horizontal border and equally spaced vertical dividers."""
    height, width = mask.shape
    if height < 24 or width < 40:
        return None
    # Allow small gaps in the row projections from antialiasing and deskewing.
    rows = np.flatnonzero(mask.sum(axis=1) >= .19 * width)
    if len(rows) < 2:
        return None
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    span = bottom - top
    if span < 22:
        return None
    band = mask[top:bottom]
    cols = np.flatnonzero(band.sum(axis=0) >= .52 * span)
    if len(cols) < 3:
        return None
    edge = max(3, round(.08 * span))
    ends = (band[:edge], band[-edge:])
    rims = np.flatnonzero(ends[0].any(axis=0) & ends[1].any(axis=0))
    if not len(rims):
        return None
    left = int(min(cols[0], rims[0]))
    right = int(max(cols[-1], rims[-1])) + 1
    if band[:, left:right].mean() > .45:
        return None
    cells = round((right - left) / span)
    if not MIN_CELLS <= cells <= MAX_CELLS:
        return None
    if abs((right - left) / (cells * span) - 1) > ASPECT_TOLERANCE:
        return None
    anchors = np.linspace(left, right - 1, cells + 1)
    if max(np.min(abs(cols - x)) for x in anchors[1:-1]) > .09 * span:
        return None
    if min(abs(left - cols[0]), abs(right - 1 - cols[-1])) > .09 * span:
        return None
    for strip in ends:
        if strip[:, left:right].any(axis=0).mean() < .50:
            return None
    return left, top, right, bottom, cells


def _read_grid(gray, frame, cells):
    if frame:
        left, top, right, bottom, count = frame
        gray = gray[top:bottom, left:right]
    else:
        count = round(gray.shape[1] / gray.shape[0])
    if cells is not None:
        count = cells
    if isinstance(count, bool) or not isinstance(count, int) or not MIN_CELLS <= count <= MAX_CELLS:
        raise ValueError(f"Select a grid with {MIN_CELLS} to {MAX_CELLS} cells.")
    try:
        check_shape(gray.shape[1], gray.shape[0], count)
        inputs, _ = prepare_cells(gray.astype(np.float32), count)
    except GridShapeError as error:
        raise ValueError("Select one complete row of square cells.") from error
    except BlankCellError as error:
        empty = ", ".join(map(str, error.positions))
        raise ValueError(f"Empty grid cells: {empty}") from error
    try:
        model, labels = _default_model()
    except ModelFileError as error:
        raise ValueError("The grid recognition model is unavailable.") from error
    glyphs = predict_cells(model, labels, inputs)
    return {"glyphs": glyphs, "text": join_text(glyphs), "cells": count}


def _read_printed(gray):
    result = recognize_printed(gray)
    # The label reader emits only letters, numbers and symbols. Restore visible
    # gaps between words without treating normal glyph bearings as spaces.
    boxes = np.asarray(result["boxes"])
    height = np.percentile(boxes[:, 3] - boxes[:, 1], 80)
    min_gap = height * (.50 if result["font"] == "Consolas" else .34)
    text = []
    for i, symbol in enumerate(result["text"]):
        if i and boxes[i, 0] - boxes[i - 1, 2] > min_gap:
            text.append(" ")
        text.append(symbol)
    result["text"] = "".join(text)
    return result


def _read(mode, gray, frame, cells):
    if mode == "grid":
        result = _read_grid(gray, frame, cells)
    elif mode == "printed":
        result = _read_printed(gray)
    elif mode == "handwritten":
        result = recognize_handwritten(gray)
    elif mode == "code":
        result = recognize_code(gray)
    else:
        raise ValueError(f"Unknown recognition mode: {mode}")
    confidence = float(np.mean([item["score"] for item in result["glyphs"]]))
    return {**result, "confidence": confidence, "mode": mode}


def _looks_like_code(result):
    text = result["text"]
    return ("\n" in text or any(c not in CHARACTERS + " " for c in text)
            or text.startswith(("import ", "from ", "return ", "class ", "def ")))


def recognize_auto(image, mode="auto", cells=None):
    """Read one screenshot. Confidence is the selected model's mean glyph score.

    Use an explicit mode to override selection, optionally supplying a grid count.
    Scores from different model families do not share a common calibration.
    """
    gray = np.asarray(image.convert("L"))
    if min(gray.shape) < 4 or np.ptp(gray) < 24:
        raise ValueError("No visible characters in the selection.")
    paper, mask = _paper(gray)
    inspect_grid = mode in {"auto", "grid"}
    frame = _grid_frame(mask) if inspect_grid else None
    left = top = 0
    if not frame:
        panel = _panel(gray)
        if panel:
            left, top, right, bottom = panel
            if inspect_grid:
                # A dark web page may merge visually with a grid's outer border.
                padded = gray[max(0, top - 1):bottom + 1, max(0, left - 1):right + 1]
                sheet, ink = _paper(padded)
                frame = _grid_frame(ink)
                if frame:
                    return _read("grid", sheet, frame, cells)
            gray = gray[top:bottom, left:right]
            paper, mask = _paper(gray)
            frame = _grid_frame(mask) if inspect_grid else None
    if np.count_nonzero(mask) < 3 or min(gray.shape) < 4:
        raise ValueError("No visible characters in the selection.")

    result = _select(gray, mode, cells, paper, mask, frame)
    if (left or top) and "boxes" in result:
        result["boxes"] = [(x + left, y + top, a + left, b + top)
                           for x, y, a, b in result["boxes"]]
    return result


def _select(gray, mode, cells, paper, mask, frame):
    # Bound the number of components and the potential glyph batch before
    # running the readers on noisy photos or very dense full-page captures.
    runs = np.count_nonzero(mask[:, 1:] & ~mask[:, :-1])
    if runs > 70000 or (mode == "printed" and runs > 6000):
        raise ValueError("Select a smaller area containing just the text.")
    if mode == "grid" or (mode == "auto" and frame):
        return _read("grid", paper, frame, cells)

    height, width = gray.shape
    notebook = mode in {"auto", "code"} and find_code_blocks(gray) != [(0, 0, width, height)]
    rows = _row_spans(mask)
    if mode in {"auto", "code"} and not notebook:
        pitch = max(2.5, .55 * np.percentile(rows[:, 1] - rows[:, 0], 80))
        if len(rows) * width / pitch > 6000:
            raise ValueError("Select a smaller area containing just the text.")
    if mode != "auto":
        return _read(mode, gray, None, cells)

    def attempt(reader):
        try:
            return _read(reader, gray, None, None)
        except (ValueError, ModelFileError, OSError, ImportError):
            return None

    # A good fit to a proportional font is stronger evidence than the code
    # model's predictions on a handful of misaligned character cells.
    printed = None
    if not notebook and len(rows) == 1 and runs <= 6000:
        printed = attempt("printed")
        if printed and printed["confidence"] >= .74 and printed["font"] != "Consolas":
            return printed
    code = attempt("code")
    if code and (notebook or (code["confidence"] >= .93 and _looks_like_code(code))):
        return code
    if printed and printed["confidence"] >= .63:
        return printed
    if code and code["confidence"] >= .96:
        return code
    handwritten = attempt("handwritten")
    best = handwritten or printed or code
    if best:
        return best
    raise ValueError("No readable characters in the selection.")

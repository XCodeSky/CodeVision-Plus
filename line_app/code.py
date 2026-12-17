"""Read monospaced code from screenshots, preserving visible whitespace."""

from functools import lru_cache

import numpy as np
from PIL import Image

from grid_app.config import PROJECT_ROOT, quiet_tensorflow
from .code_blocks import code_block_pixels, find_code_blocks

MODEL_PATH = PROJECT_ROOT / "models" / "code_character_classifier.keras"
ALPHABET = "".join(chr(i) for i in range(32, 127))


@lru_cache(maxsize=1)
def _model():
    quiet_tensorflow()
    import keras

    try:
        return keras.models.load_model(MODEL_PATH, compile=False)
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot load the code recognition model: {MODEL_PATH.name}") from error


def _ink(gray):
    background = np.median(gray)
    values = gray.astype(np.float32) - background
    if background >= 128:
        values = -values
    contrast = float(values.max())
    if contrast < 24:
        raise ValueError("No visible code in this image.")
    return np.clip((values / contrast - 0.16) / 0.84, 0, 1)


def _runs(mask):
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return edges.reshape(-1, 2)


def _row_spans(ink):
    occupied = (ink > 0.10).any(axis=1)
    spans = _runs(occupied)
    if not len(spans):
        raise ValueError("No visible code in this image.")
    height = np.percentile(np.diff(spans, axis=1), 80)
    merged = []
    for top, bottom in spans:
        if merged and top - merged[-1][1] < 0.13 * height:
            merged[-1][1] = bottom
        else:
            merged.append([top, bottom])
    return np.asarray(merged)


def _grid(ink, spans):
    # A regular gap between columns creates a strong peak at the font pitch.
    height = float(np.percentile(spans[:, 1] - spans[:, 0], 76))
    projection = ink.sum(axis=0)
    size = 1 << max(10, (8 * len(projection)).bit_length())
    spec = np.fft.rfft(projection, n=size)
    pitches = size / np.arange(1, len(spec))
    valid = np.flatnonzero((pitches > max(2.5, 0.38 * height)) & (pitches < 1.08 * height))
    if not len(valid):
        raise ValueError("The code is too small to read.")
    strength = np.abs(spec[1:][valid]) * np.exp(-4 * (pitches[valid] / height - 0.68) ** 2)
    best = valid[strength.argmax()]
    pitch = pitches[best]
    phase = (0.5 - np.angle(spec[best + 1]) / (2 * np.pi)) * pitch + 0.5
    left = np.flatnonzero(projection > .10)[0]
    start = phase + np.floor((left - phase + .12 * pitch) / pitch) * pitch
    return float(pitch), float(start)


def _baseline(row):
    mask = row > .18
    bottoms = len(row) - np.argmax(mask[::-1], axis=0)
    counts = np.bincount(bottoms[mask.any(axis=0)], minlength=len(row) + 1)
    return int(np.argmax(np.convolve(counts, [0.4, 1, 0.4], mode="same")))


def _baselines(ink, spans, pitch):
    bases = np.array([top + _baseline(ink[top:bottom]) for top, bottom in spans])
    # A line containing only a closing bracket has no flat-bottomed letters.
    # Its lowest stroke is below the baseline by about a third of an em cell.
    for i, (top, bottom) in enumerate(spans):
        width = (ink[top:bottom] > .18).any(axis=0).sum()
        if width < 2 * pitch and bottom - top > 1.53 * pitch:
            bases[i] = round(bottom - .35 * pitch)
    if len(spans) >= 3:
        # Round and descending characters can dominate a short line. Reuse
        # the common baseline offset of rows with a similar visible height.
        heights = spans[:, 1] - spans[:, 0]
        for i, height in enumerate(heights):
            similar = np.abs(heights - height) < 0.13 * pitch
            offsets = bases[similar] - spans[similar, 0]
            if len(offsets) >= 3:
                center = np.median(offsets) + spans[i, 0]
                if abs(bases[i] - center) > .18 * pitch:
                    bases[i] = round(center)
    return bases.tolist()


def _cells(ink, spans, pitch, start):
    tiles, positions = [], []
    baselines = _baselines(ink, spans, pitch)
    scale = pitch / 14
    height = np.percentile(spans[:, 1] - spans[:, 0], 80)
    vertical = scale * max(1.0, height / (1.77 * pitch))
    for line, (top, bottom) in enumerate(spans):
        row = ink[top:bottom]
        base = baselines[line] - top
        end = np.flatnonzero((row > .10).any(axis=0))[-1] + 1
        count = max(1, round((end - start + 0.15 * pitch) / pitch))
        raster = Image.fromarray(row).transform(
            (14 * count, 28), Image.Transform.AFFINE,
            (scale, 0, start, 0, vertical, base - 21 * vertical),
            resample=Image.Resampling.BILINEAR,
        )
        cells = np.asarray(raster).reshape(28, count, 14).transpose(1, 0, 2)
        for col, cell in enumerate(cells):
            core = cell[:, 2:-2]
            if core.max() < 0.13 or core.sum() < 0.7:
                continue
            tiles.append(cell / max(.16, cell.max()))
            positions.append((line, col))
    return tiles, positions, baselines


def _score_cells(cells, height_ratio):
    # Align the apparent character height after resampling the screenshot.
    # A second interpolation avoids aliasing on small, hinted fonts.
    batch = np.stack(cells)
    if height_ratio < 1.49:
        shifted = np.pad(batch[:, :-1], ((0, 0), (1, 0), (0, 0)))
        return np.asarray(_model()(shifted[..., None], training=False))
    ys = np.clip((np.arange(28) + .5 - 21) * 1.10 + 20, 0, 27)
    indices = ys.astype(int)
    fraction = (ys - indices).astype(np.float32)[None, :, None]
    adjusted = batch[:, indices] * (1 - fraction) + batch[:, np.minimum(27, indices + 1)] * fraction
    # Highlighted code can have faint strokes even on high-contrast pages.
    variants = np.concatenate((adjusted, np.sqrt(batch)), axis=0)
    scores = np.asarray(_model()(variants[..., None], training=False))
    return scores.reshape(2, len(batch), -1).mean(axis=0)


def _resolve_case(cells, scores):
    # Estimate the font's x-height from confident lowercase characters.
    # Compare the upper edge, since a descender can distort total height.
    labels = np.array(list(ALPHABET))[scores.argmax(axis=1)]
    anchors = np.isin(labels, list("acemnrstuvwxz")) & (scores.max(axis=1) > .90)
    if anchors.sum() < 4:
        return
    top = (np.stack(cells)[:, :, 2:-2].max(axis=2) > .32).argmax(axis=1)
    x_top = np.median(top[anchors])
    for i in np.flatnonzero(np.isin(labels, list("COSUVWXZ")) & (top >= x_top - .5)):
        lower = ALPHABET.index(labels[i].lower())
        if scores[i, lower] > .15:
            scores[i, lower] *= 4
            scores[i] /= scores[i].sum()


def _read_block(gray, box):
    ink = _ink(code_block_pixels(gray, box))
    spans = _row_spans(ink)
    pitch, start = _grid(ink, spans)
    cells, positions, bases = _cells(ink, spans, pitch, start)
    if not cells:
        raise ValueError("No readable characters in the code block.")
    height_ratio = np.percentile(spans[:, 1] - spans[:, 0], 80) / pitch
    scores = _score_cells(cells, height_ratio)
    _resolve_case(cells, scores)
    lines = [[] for _ in spans]
    glyphs = []
    for (line, col), row in zip(positions, scores):
        best = np.argsort(row)[-3:][::-1]
        candidates = [(ALPHABET[i], float(row[i])) for i in best]
        char, score = candidates[0]
        if char == " ":
            continue
        line_chars = lines[line]
        line_chars.extend([" "] * (col - len(line_chars)))
        line_chars.append(char)
        left = max(0, round(start + col * pitch))
        right = min(ink.shape[1], round(start + (col + 1) * pitch))
        top, bottom = map(int, spans[line])
        bounds = (box[0] + left, box[1] + top, box[0] + right, box[1] + bottom)
        glyphs.append((line, bounds, {"char": char, "score": score, "candidates": candidates,
                                      "suspicious": score < 0.82}))
    return lines, glyphs, bases, pitch


def recognize_code(image, font=None, *, require_blocks=False):
    """Return ASCII text and character locations without running any code."""
    if isinstance(image, Image.Image):
        image = image.convert("L")
    gray = np.asarray(image)
    if gray.ndim != 2 or min(gray.shape) < 4 or not np.isfinite(gray).all():
        raise ValueError("Use a nonempty grayscale code image.")
    gray = gray.clip(0, 255).astype(np.uint8)
    lines, boxes, results = [], [], []
    blocks = find_code_blocks(gray)
    if require_blocks and blocks == [(0, 0, gray.shape[1], gray.shape[0])]:
        raise ValueError("未找到带行号的代码输入区。可截取代码正文，再用代码截图模式识别。")
    for block in blocks:
        rows, glyphs, bases, pitch = _read_block(gray, block)
        if lines:
            lines.append("")
        steps = np.diff(bases)
        adjacent = steps[(steps > 1.5 * pitch) & (steps < 3.1 * pitch)]
        spacing = float(np.median(adjacent)) if len(adjacent) else 2.2 * pitch
        line_numbers = []
        for i, row in enumerate(rows):
            if i:
                gap = (bases[i] - bases[i - 1]) / spacing
                lines.extend([""] * max(0, round(gap) - 1))
            lines.append("".join(row))
            line_numbers.append(len(lines))
        for line, bounds, glyph in glyphs:
            boxes.append(bounds)
            results.append({**glyph, "line": line_numbers[line], "position": len(results) + 1})
    if not results:
        raise ValueError("No readable code in the image.")
    return {"text": "\n".join(lines), "glyphs": results, "boxes": boxes, "lines": lines}

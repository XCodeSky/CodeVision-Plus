"""Recognize handwritten rows with the existing grid model and a punctuation adapter."""

from functools import lru_cache

import numpy as np

from grid_app.config import LOW_SCORE, SMALL_MARGIN
from grid_app.handwriting import CANVAS_CAP, glyph_canvas
from grid_app.labels import CHARACTERS
from grid_app.predictor import load_grid_model
from grid_app.splitting import to_model_input

from .layout import extract_lines
from .punctuation import recognize_punctuation
from .segmentation import segment_line
from .touching import split_touching


@lru_cache(maxsize=1)
def _default_model():
    return load_grid_model()


def _guess_geometry(boxes):
    """Infer one baseline and a common reference height for the line."""
    left, top, right, bottom = np.asarray(boxes, dtype=np.float32).T
    heights = bottom - top
    centers = (left + right) / 2
    reference_x = float(np.median(centers))
    offsets = centers - reference_x
    scale = max(1.0, float(np.quantile(heights, 0.80)))
    main_strokes = heights >= 0.42 * scale
    if not np.any(main_strokes):
        main_strokes = heights == heights.max()
    baseline = float(np.median(bottom[main_strokes]))
    best_slope = 0.0
    best_score = -np.inf
    tolerance = max(1.0, 0.13 * scale)
    slopes = (0.0,) if len(boxes) < 3 else np.linspace(-0.10, 0.10, 17)
    for slope in slopes:
        leveled = bottom[main_strokes] - slope * offsets[main_strokes]
        for anchor in leveled:
            distances = np.abs(leveled - anchor)
            score = float(np.maximum(0, 1 - distances / tolerance).sum())
            score -= 0.22 * abs(float(slope)) / 0.10
            if score > best_score:
                near = distances <= tolerance
                baseline = float(np.median(leveled[near]))
                best_slope, best_score = float(slope), score
    baselines = baseline + best_slope * offsets
    near_baseline = main_strokes & (np.abs(bottom - baselines) <= 2 * tolerance)
    if np.any(near_baseline):
        scale = max(scale * 0.72, float(np.quantile((baselines - top)[near_baseline], 0.82)))
    scale = max(scale, float(np.quantile(right - left, 0.85)) * 0.52)
    return baselines, scale


def _remove_neighboring_fragments(boxes, baselines, height):
    # Reject outlying fragments only when a substantial line remains.
    kept = []
    for box, baseline in zip(boxes, baselines):
        _, top, _, bottom = box
        center = (top + bottom) / 2
        if (baseline - height <= center <= baseline + 0.34 * height
                and bottom >= baseline - 0.73 * height
                and top <= baseline + 0.18 * height):
            kept.append(box)
    if len(kept) >= 5 and len(boxes) - len(kept) >= 2:
        return kept
    return boxes


def _candidate_batches(ink, boxes, baselines, ref_height):
    batches = []
    for cap_fraction in (0.40, 0.46, 0.52):
        # Keep glyph heights relative to the line while allowing for different writing sizes.
        adjusted_height = ref_height * CANVAS_CAP / cap_fraction
        cells = []
        for (left, top, right, bottom), baseline in zip(boxes, baselines):
            crop = ink[top:bottom, left:right] / 255.0
            canvas, _ = glyph_canvas(crop, top, float(baseline), adjusted_height)
            cells.append(to_model_input(canvas))
        batches.append(np.stack(cells)[..., np.newaxis])
    return np.concatenate(batches, axis=0)


def _score_glyphs(model, ink, boxes, baselines, ref_height):
    batch = _candidate_batches(ink, boxes, baselines, ref_height)
    scores = np.asarray(model(batch, training=False))
    if scores.shape != (len(batch), len(CHARACTERS)):
        raise ValueError("The handwriting model returned an incompatible score array.")
    variants = scores.reshape(-1, len(boxes), len(CHARACTERS))
    return np.average(variants, axis=0, weights=[1.0, 2.0, 1.0])


def _centers(boxes):
    return [(left + right) / 2 for left, _, right, _ in boxes]


def _covered_by_mark(box, marks, ref_height):
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    for (a, b, c, d), mark in marks:
        narrow_pair = mark["char"] in ";:" and width <= 0.58 * ref_height and height <= 1.17 * ref_height
        if height > 0.90 * ref_height and not narrow_pair:
            continue
        overlap = max(0, min(right, c) - max(left, a)) * max(0, min(bottom, d) - max(top, b))
        if overlap >= 0.80 * width * height:
            return True
    return False


def _recognize_row(raw_ink, model, characters):
    raw_ink = np.asarray(raw_ink, dtype=np.float32)
    ink, boxes = segment_line(255.0 - raw_ink)
    baselines, ref_height = _guess_geometry(boxes)
    cleaned = _remove_neighboring_fragments(boxes, baselines, ref_height)
    if len(cleaned) != len(boxes):
        boxes = cleaned
        baselines, ref_height = _guess_geometry(boxes)

    anchors = _centers(boxes)

    def levels(bounds):
        return np.interp(_centers(bounds), anchors, baselines)

    def score(bounds, candidate_baselines):
        return _score_glyphs(model, ink, bounds, candidate_baselines, ref_height)

    boxes = split_touching(ink, boxes, baselines, ref_height, score)
    marks = recognize_punctuation(raw_ink, boxes, levels(boxes), ref_height)
    regular = [box for box in boxes if not _covered_by_mark(box, marks, ref_height)]
    results = list(marks)
    if regular:
        for box, row in zip(regular, score(regular, levels(regular))):
            best = np.argsort(row)[::-1][:3]
            candidates = [(characters[index], float(row[index])) for index in best]
            char, confidence = candidates[0]
            results.append((box, {
                "char": char, "score": confidence, "candidates": candidates,
                "suspicious": confidence < LOW_SCORE or confidence - candidates[1][1] < SMALL_MARGIN,
            }))
    return sorted(results, key=lambda entry: (entry[0][0] + entry[0][2], entry[0][0]))


def recognize_handwritten(image, model=None, characters=None):
    """Recognize a grayscale image containing one or more handwritten rows."""
    if model is None:
        model, labels = _default_model()
        if characters is None:
            characters = labels
    if characters is None:
        characters = CHARACTERS
    if tuple(characters) != tuple(CHARACTERS):
        raise ValueError("The handwriting model must use the project's 67-character label order.")

    glyphs, boxes, lines = [], [], []
    for left, top, ink in extract_lines(image):
        row = _recognize_row(ink, model, characters)
        if not row:
            continue
        lines.append("".join(glyph["char"] for _, glyph in row))
        for (a, b, c, d), glyph in row:
            boxes.append((int(a + left), int(b + top), int(c + left), int(d + top)))
            glyphs.append({**glyph, "position": len(glyphs) + 1, "line": len(lines)})
    if not lines:
        raise ValueError("No visible handwritten characters were found.")
    return {"text": "\n".join(lines), "glyphs": glyphs, "boxes": boxes, "lines": lines}

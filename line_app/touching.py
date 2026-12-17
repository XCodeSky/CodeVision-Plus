"""Classifier-guided cuts for unusually wide joined handwriting."""

from dataclasses import dataclass

import numpy as np

from grid_app.labels import CHARACTERS

_WIDE_GLYPHS = frozenset("MWmw%#+")
_BROAD_HAND_GLYPHS = _WIDE_GLYPHS | frozenset("Uu")
_FLAT_GLYPHS = frozenset("-")
_MAX_CUTS = 9
_MAX_PIECES = 4


@dataclass
class _Candidate:
    bounds: tuple
    left: int
    right: int
    score_index: int


def _seam_columns(mask, height, typical_width):
    """Find low-ink columns with room for ink on both sides."""
    width = mask.shape[1]
    min_width = max(2, round(0.15 * height))
    if width < 2 * min_width + 1:
        return []
    crossings = (mask[:, :-1] & mask[:, 1:]).sum(axis=0)
    projection = mask.sum(axis=0)
    best = []
    crossing_limit = 0.22 if width < 1.40 * height else 0.30
    for x in range(min_width, width - min_width + 1):
        crossing = int(crossings[x - 1])
        if crossing > max(2, crossing_limit * height):
            continue
        cost = crossing + 0.22 * float(projection[x - 1] + projection[x])
        subdivision_distance = abs(x / typical_width - round(x / typical_width))
        cost += 0.06 * height * subdivision_distance
        best.append((cost, x))
    gap = max(2, round(0.10 * height))
    chosen = []
    for _, x in sorted(best):
        if all(abs(x - old) >= gap for old in chosen):
            chosen.append(x)
        if len(chosen) >= _MAX_CUTS:
            break
    return [(x, float(crossings[x - 1]) / height) for x in sorted(chosen)]


def _tight_bounds(mask, bounds, start, end, height):
    """Return the ink bounds within one proposed segment."""
    rows, columns = np.where(mask[:, start:end])
    if len(rows) < max(5, 0.23 * height):
        return None
    piece_height = int(rows.max() - rows.min()) + 1
    if piece_height < max(3, 0.32 * height):
        return None
    left, top, _, _ = bounds
    return (left + start + int(columns.min()), top + int(rows.min()),
            left + start + int(columns.max()) + 1, top + int(rows.max()) + 1)


def _low_cost(score, bounds, height):
    index = int(np.argmax(score))
    char = CHARACTERS[index]
    confidence = float(score[index])
    left, top, right, bottom = bounds
    width_ratio = (right - left) / height
    allowed_width = 1.10 if char in _WIDE_GLYPHS else 0.78
    if char in _FLAT_GLYPHS:
        allowed_width = 1.16
    excess_width = max(0.0, width_ratio - allowed_width)
    small_height = max(0.0, 0.42 - (bottom - top) / height)
    if char in _FLAT_GLYPHS:
        small_height = 0.0
    return -np.log(max(confidence, 1e-6)) + 3.0 * excess_width + 2.1 * small_height


def _choose(original, candidates, seams, predictions, height):
    original_score = predictions[original.score_index]
    original_char = CHARACTERS[int(np.argmax(original_score))]
    original_confidence = float(np.max(original_score))
    width = original.bounds[2] - original.bounds[0]
    original_cost = _low_cost(original_score, original.bounds, height)
    if original_char in _BROAD_HAND_GLYPHS and original_confidence >= 0.50 and width <= 1.67 * height:
        return [original.bounds]
    if original_char in _FLAT_GLYPHS and original_confidence >= 0.55:
        return [original.bounds]

    edges = {}
    for part in candidates:
        confidence = float(np.max(predictions[part.score_index]))
        if confidence >= 0.39:
            edges.setdefault(part.left, []).append(part)
    best = {(0, 0): (0.0, [])}
    for left in sorted(edges):
        for size in range(_MAX_PIECES):
            state = best.get((left, size))
            if state is None:
                continue
            cost, pieces = state
            for part in edges[left]:
                edge_cost = _low_cost(predictions[part.score_index], part.bounds, height)
                if part.right in seams:
                    edge_cost += 0.31 + 1.75 * seams[part.right]
                key = (part.right, size + 1)
                new_total = cost + edge_cost
                if key not in best or new_total < best[key][0]:
                    best[key] = new_total, [*pieces, part.bounds]

    solutions = [best[(original.right, n)] for n in range(2, _MAX_PIECES + 1)
                 if (original.right, n) in best]
    if not solutions:
        return [original.bounds]
    split_cost, split_boxes = min(solutions, key=lambda solution: solution[0])
    margin = 0.37 if width < 1.10 * height else 0.16
    if split_cost + margin >= original_cost:
        return [original.bounds]
    return split_boxes


def split_touching(ink, boxes, baselines, ref_height, score_boxes):
    """Reconsider wide components using one batched call to the existing classifier.

    Boxes use exclusive bounds. score_boxes accepts boxes and their baseline
    values and returns softmax scores in the existing 67-character order.
    """
    boxes = [tuple(int(v) for v in box) for box in boxes]
    if not boxes or ref_height < 5:
        return boxes
    height = float(ref_height)
    widths = np.array([right - left for left, _, right, _ in boxes])
    normal_widths = widths[(widths > 0.17 * height) & (widths < 0.95 * height)]
    typical_width = (float(np.clip(np.median(normal_widths), 0.40 * height, 0.66 * height))
                     if len(normal_widths) else 0.54 * height)
    minimum_width = max(0.87 * height, 1.40 * typical_width)
    centers = np.array([(left + right) / 2 for left, _, right, _ in boxes])
    baselines = np.asarray(baselines, dtype=float)
    offsets = centers - centers.mean()
    denominator = float(offsets @ offsets)
    baseline_slope = float(np.clip((offsets @ baselines) / denominator, -0.2, 0.2)) if denominator else 0.0

    proposals = {}
    evaluation_boxes = []
    evaluation_baselines = []

    def submit(bounds, start, end, center, baseline):
        candidate_center = (bounds[0] + bounds[2]) / 2
        proposal = _Candidate(bounds, start, end, len(evaluation_boxes))
        evaluation_boxes.append(bounds)
        evaluation_baselines.append(baseline + (candidate_center - center) * baseline_slope)
        return proposal

    for index, (bounds, baseline, center) in enumerate(zip(boxes, baselines, centers)):
        left, top, right, bottom = bounds
        width = right - left
        if width < minimum_width or bottom - top < 0.45 * height:
            continue
        patch = ink[top:bottom, left:right]
        mask = patch >= max(16, 0.23 * float(patch.max()))
        seams = dict(_seam_columns(mask, height, typical_width))
        if not seams:
            continue
        boundaries = [0, *seams, width]
        pieces = []
        for i, start in enumerate(boundaries[:-1]):
            for end in boundaries[i + 1:]:
                if (start, end) == (0, width) or end - start < max(2, 0.15 * height):
                    continue
                if end - start > 1.30 * height:
                    break
                trimmed = _tight_bounds(mask, bounds, start, end, height)
                if trimmed:
                    pieces.append(submit(trimmed, start, end, center, baseline))
        if pieces:
            proposals[index] = (submit(bounds, 0, width, center, baseline), pieces, seams)
    if not proposals:
        return boxes

    predictions = np.asarray(score_boxes(evaluation_boxes, np.array(evaluation_baselines)))
    if predictions.shape != (len(evaluation_boxes), len(CHARACTERS)):
        raise ValueError("The touching decoder requires one 67-class score row per box.")
    result = []
    for index, bounds in enumerate(boxes):
        pieces = _choose(*proposals[index], predictions, height) if index in proposals else [bounds]
        result.extend(pieces)
    return result


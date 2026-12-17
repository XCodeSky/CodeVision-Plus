"""Locate visually separate characters in a single unframed line."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from grid_app.handwriting import label_components
from grid_app.splitting import to_bright_strokes


@dataclass
class _Region:
    left: int
    top: int
    right: int
    bottom: int
    labels: tuple[int, ...]
    area: int

    @property
    def width(self):
        return self.right - self.left

    @property
    def height(self):
        return self.bottom - self.top

    @property
    def center(self):
        return (self.left + self.right) / 2

    def absorb(self, other):
        self.left = min(self.left, other.left)
        self.top = min(self.top, other.top)
        self.right = max(self.right, other.right)
        self.bottom = max(self.bottom, other.bottom)
        self.labels += other.labels
        self.area += other.area


def _components(mask):
    labels, count = label_components(mask)
    y, x = np.nonzero(labels)
    ids = labels[y, x]
    area = np.bincount(ids, minlength=count + 1)
    left = np.full(count + 1, labels.shape[1])
    top = np.full(count + 1, labels.shape[0])
    right = np.zeros(count + 1, dtype=int)
    bottom = np.zeros(count + 1, dtype=int)
    np.minimum.at(left, ids, x)
    np.minimum.at(top, ids, y)
    np.maximum.at(right, ids, x + 1)
    np.maximum.at(bottom, ids, y + 1)
    return labels, [
        _Region(int(left[i]), int(top[i]), int(right[i]), int(bottom[i]), (i,), int(area[i]))
        for i in range(1, count + 1)
    ]


def _overlap(left_a, right_a, left_b, right_b):
    return min(right_a, right_b) - max(left_a, left_b)


def _is_forward_slash(region, labels):
    if not 0.22 * region.height <= region.width <= 0.93 * region.height:
        return False
    if region.area > 0.45 * region.width * region.height:
        return False
    box = labels[region.top:region.bottom, region.left:region.right]
    y, x = np.nonzero(box == region.labels[0])
    return x.size > 2 and np.corrcoef(x, y)[0, 1] < -0.80


def _merge_percent_signs(regions, labels):
    available = [True] * len(regions)
    for index, slash in enumerate(regions):
        if not available[index] or not _is_forward_slash(slash, labels):
            continue
        sides = ([], [])
        height = slash.height
        for position, loop in enumerate(regions):
            if position == index or not available[position]:
                continue
            dx = (loop.center - slash.center) / height
            dy = ((loop.top + loop.bottom) / 2 - (slash.top + slash.bottom) / 2) / height
            if not (0.10 <= abs(dx) <= 0.72 and 0.12 <= abs(dy) <= 0.55 and dx * dy > 0):
                continue
            if not (0.18 <= loop.height / height <= 0.63 and 0.55 <= loop.width / loop.height <= 1.65):
                continue
            if loop.area < 0.30 * loop.width * loop.height:
                continue
            edge_delta = abs(loop.top - slash.top) if dx < 0 else abs(loop.bottom - slash.bottom)
            if edge_delta > 0.20 * height:
                continue
            score = edge_delta / height + abs(abs(dx) - 0.27) + abs(abs(dy) - 0.27)
            sides[dx > 0].append((score, position))
        if all(sides):
            left = min(sides[0])[1]
            right = min(sides[1])[1]
            if 0.60 <= regions[left].height / regions[right].height <= 1.67:
                slash.absorb(regions[left])
                slash.absorb(regions[right])
                available[left] = False
                available[right] = False
    return [region for region, keep in zip(regions, available) if keep]


def _merge_detached_parts(regions, reference_height, reference_area):
    bodies, detached = [], []
    for region in regions:
        is_dash = (
            region.width >= 2 * region.height
            and region.width >= max(3, 0.20 * reference_height)
        )
        is_small = (
            region.height < 0.38 * reference_height
            and region.width < 0.40 * reference_height
            and region.area < 0.35 * reference_area
            and not is_dash
        )
        (detached if is_small else bodies).append(region)

    # Attach a displaced dot while retaining independent small glyphs.
    for part in detached:
        choices = []
        for body in bodies:
            dx = _overlap(part.left, part.right, body.left, body.right)
            dy = _overlap(part.top, part.bottom, body.top, body.bottom)
            center_gap = abs(part.center - body.center)
            vertically_aligned = dx >= 0.30 * min(part.width, body.width)
            slightly_offset = (
                dx >= -0.06 * reference_height
                and center_gap <= max(body.width / 2, 0.18 * reference_height)
            )
            if -0.48 * reference_height <= dy <= 0.18 * reference_height and (vertically_aligned or slightly_offset):
                choices.append((max(0, -dx) + 0.4 * max(0, -dy) + 0.2 * center_gap, body))
        if choices:
            min(choices, key=lambda candidate: candidate[0])[1].absorb(part)
        elif part.area >= 0.18 * reference_area and part.height >= 2:
            bodies.append(part)
    return bodies


def _join_overlaid_parts(regions, reference_height):
    ordered = sorted(regions, key=lambda r: (r.center, r.left))
    joined = []
    for region in ordered:
        if joined:
            previous = joined[-1]
            dx = _overlap(previous.left, previous.right, region.left, region.right)
            dy = _overlap(previous.top, previous.bottom, region.top, region.bottom)
            shared_width = dx >= 0.60 * min(previous.width, region.width)
            similar_centers = abs(previous.center - region.center) < 0.25 * reference_height
            if shared_width and similar_centers and -0.26 * reference_height <= dy <= 1:
                previous.absorb(region)
                continue
        joined.append(region)
    return joined


def _reject_distinct_lines(regions, reference_height):
    if len(regions) < 2:
        return
    runs = []
    for region in sorted(regions, key=lambda r: r.top):
        if not runs or region.top > runs[-1][1]:
            runs.append([region.top, region.bottom])
        else:
            runs[-1][1] = max(runs[-1][1], region.bottom)
    strong = [run for run in runs if run[1] - run[0] >= 0.55 * reference_height]
    if any(b[0] - a[1] > 0.24 * reference_height for a, b in zip(strong, strong[1:])):
        raise ValueError("Use an image cropped to a single horizontal line.")


def segment_line(image):
    """Return bright grayscale strokes and exclusive (left, top, right, bottom) bounds.

    The input contains one horizontal line of visually separable glyphs.
    """
    if isinstance(image, Image.Image):
        image = image.convert("L")
    gray = np.asarray(image, dtype=np.float32)
    if gray.ndim != 2 or min(gray.shape) < 3 or not np.isfinite(gray).all():
        raise ValueError("Use a nonempty grayscale image.")
    if gray.min() < 0 or gray.max() > 255:
        raise ValueError("Image intensities must be between 0 and 255.")

    ink = to_bright_strokes(gray)
    pixels = ink.ravel()
    upper = min(pixels.size, max(3, round(0.001 * pixels.size)))
    peak = float(np.partition(pixels, -upper)[-upper])
    if peak < 15:
        raise ValueError("No visible characters in the image.")
    threshold = max(10, 0.23 * peak)
    labels, regions = _components(ink >= threshold)

    if not regions:
        raise ValueError("No visible characters in the image.")
    reference_area = float(np.percentile([r.area for r in regions], 80))
    regions = [r for r in regions if r.area >= max(2, 0.017 * reference_area)]
    if not regions:
        raise ValueError("No visible characters in the image.")
    regions = _merge_percent_signs(regions, labels)
    reference_height = float(np.percentile([r.height for r in regions], 80))
    regions = _merge_detached_parts(regions, reference_height, reference_area)
    regions = _join_overlaid_parts(regions, reference_height)
    if not regions:
        raise ValueError("No visible characters in the image.")
    _reject_distinct_lines(regions, reference_height)

    accepted = np.zeros(int(labels.max()) + 1, dtype=bool)
    for region in regions:
        accepted[list(region.labels)] = True
    # Retain the antialiased edge around the accepted foreground, but discard isolated specks.
    mask = accepted[labels]
    adjacent = mask.copy()
    adjacent[1:] |= mask[:-1]
    adjacent[:-1] |= mask[1:]
    adjacent[:, 1:] |= mask[:, :-1]
    adjacent[:, :-1] |= mask[:, 1:]
    ink = np.where(adjacent, ink, 0).astype(np.float32, copy=False)

    boxes = [(r.left, r.top, r.right, r.bottom) for r in sorted(regions, key=lambda r: (r.center, r.left))]
    return ink, boxes


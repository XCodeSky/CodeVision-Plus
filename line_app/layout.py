"""Locate and isolate handwriting rows without a fixed image aspect ratio."""

import numpy as np
from PIL import Image

from grid_app.splitting import to_bright_strokes

from .segmentation import _components


def _centers(regions):
    return np.array([(r.center, (r.top + 2 * r.bottom) / 3) for r in regions])


def _main_span(xs, height):
    ordered = np.sort(xs)
    groups = np.split(ordered, np.flatnonzero(np.diff(ordered) > 5.5 * height) + 1)
    primary = max(groups, key=len)
    return float(primary[0]), float(primary[-1])


def _tracks(regions, height):
    points = _centers(regions)
    center_x = float(np.median(points[:, 0]))
    xs = points[:, 0] - center_x
    ys = points[:, 1]
    step = max(1.0, height / 8)
    radius = np.arange(-8, 9, dtype=float)
    kernel = np.exp(-0.5 * (radius / 1.2) ** 2)
    best = None
    for slope in np.linspace(-0.13, 0.13, 27):
        leveled = ys - slope * xs
        origin = float(leveled.min()) - 8 * step
        indices = np.rint((leveled - origin) / step).astype(int)
        density = np.convolve(np.bincount(indices, minlength=int(indices.max()) + 9), kernel, mode="same")
        strength = float(density @ density) / (1 + 0.08 * abs(slope) / 0.13)
        if best is None or strength > best[0]:
            best = strength, float(slope), leveled, density, origin

    _, slope, leveled, density, origin = best
    left = np.r_[0, density[:-1]]
    right = np.r_[density[1:], 0]
    peaks = np.flatnonzero((density >= left) & (density > right))
    accepted = []
    for peak in sorted(peaks, key=lambda i: density[i], reverse=True):
        anchor = origin + int(peak) * step
        support = np.abs(leveled - anchor) < 0.52 * height
        if not np.any(support):
            continue
        if accepted and (support.sum() < 2 or density[peak] < max(1.65, 0.12 * density.max())):
            continue
        if any(
            abs(peak - other) * step < 0.94 * height
            or density[min(peak, other):max(peak, other) + 1].min()
               >= 0.70 * min(density[peak], density[other])
            for other in accepted
        ):
            continue
        accepted.append(peak)
    if not accepted:
        return center_x, [(slope, float(np.median(leveled)))]

    anchors = origin + step * np.asarray(sorted(accepted))
    membership = np.argmin(np.abs(leveled[:, None] - anchors), axis=1)
    tracks = []
    for index, anchor in enumerate(anchors):
        active = (membership == index) & (np.abs(leveled - anchor) < 0.58 * height)
        if np.count_nonzero(active) >= 3:
            left, right = _main_span(xs[active], height)
            main = active & (xs >= left) & (xs <= right)
            if np.count_nonzero(main) >= 3:
                active = main
        row_x, row_y = xs[active], ys[active]
        local_slope = slope
        if row_x.size >= 4 and np.ptp(row_x) >= 3 * height:
            candidate = float(np.clip(np.polyfit(row_x, row_y, 1)[0], -0.16, 0.16))
            local_slope = 0.6 * slope + 0.4 * candidate
        track_y = float(np.median(row_y - local_slope * row_x)) if row_y.size else float(anchor)
        tracks.append((local_slope, track_y))
    return center_x, tracks


def _strip(ink, labels, regions, height):
    padding = max(3, int(round(0.14 * height)))
    left = max(0, min(region.left for region in regions) - padding)
    top = max(0, min(region.top for region in regions) - padding)
    right = min(ink.shape[1], max(region.right for region in regions) + padding)
    bottom = min(ink.shape[0], max(region.bottom for region in regions) + padding)
    allowed = np.zeros(int(labels.max()) + 1, dtype=bool)
    for region in regions:
        allowed[list(region.labels)] = True
    mask = allowed[labels[top:bottom, left:right]]
    edges = mask.copy()
    edges[1:] |= mask[:-1]
    edges[:-1] |= mask[1:]
    edges[:, 1:] |= mask[:, :-1]
    edges[:, :-1] |= mask[:, 1:]
    patch = np.where(edges, ink[top:bottom, left:right], 0)
    # Pad so a glyph touching an image edge still has dark background at the border.
    pad_left = max(0, 3 - (min(region.left for region in regions) - left))
    pad_top = max(0, 3 - (min(region.top for region in regions) - top))
    pad_right = max(0, 3 - (right - max(region.right for region in regions)))
    pad_bottom = max(0, 3 - (bottom - max(region.bottom for region in regions)))
    if any((pad_top, pad_bottom, pad_left, pad_right)):
        patch = np.pad(patch, ((pad_top, pad_bottom), (pad_left, pad_right)))
    return left - pad_left, top - pad_top, patch


def _attach_small(region, cores, groups, height):
    choices = []
    for index, host in enumerate(cores):
        horizontal = min(host.right, region.right) - max(host.left, region.left)
        vertical = max(host.top - region.bottom, region.top - host.bottom, 0)
        if horizontal >= 0.20 * min(host.width, region.width) and vertical < 0.45 * height:
            choices.append((vertical + 0.3 * abs(host.center - region.center), groups[index]))
    return min(choices)[1] if choices else None


def _remove_clipped_tracks(lines, cores, groups, row_height, image_height):
    if len(lines) < 2:
        return lines
    weights = np.bincount(groups, weights=[r.area for r in cores], minlength=len(lines))
    largest = float(weights.max())
    kept = []
    for index, line in enumerate(lines):
        if not line:
            continue
        body = [r for r, group in zip(cores, groups) if group == index]
        if not body or len(body) > 3 or weights[index] > 0.28 * largest:
            kept.append(line)
            continue
        # A weak edge peak with nearby cut strokes can be part of an adjacent cropped row.
        cut_top = any(r.top == 0 for r in line)
        cut_bottom = any(r.bottom == image_height for r in line)
        near_top = np.median([r.top for r in body]) < 0.2 * row_height
        near_bottom = np.median([image_height - r.bottom for r in body]) < 0.2 * row_height
        if not ((cut_top and near_top) or (cut_bottom and near_bottom)):
            kept.append(line)
    return kept


def extract_lines(image):
    """Return top-to-bottom (left, top, bright ink) crops in image coordinates."""
    if isinstance(image, Image.Image):
        image = image.convert("L")
    gray = np.asarray(image, dtype=np.float32)
    if gray.ndim != 2 or min(gray.shape) < 3 or not np.isfinite(gray).all():
        raise ValueError("Use a nonempty grayscale image.")
    if gray.min() < 0 or gray.max() > 255:
        raise ValueError("Image intensities must be between 0 and 255.")
    ink = to_bright_strokes(gray)
    flat = ink.ravel()
    rank = min(flat.size, max(3, round(0.0006 * flat.size)))
    peak = float(np.partition(flat, -rank)[-rank])
    sparse = peak < 12
    if sparse:
        rank = min(rank, 12)
        peak = float(np.partition(flat, -rank)[-rank])
    if peak < 12:
        raise ValueError("No visible handwriting in the image.")
    labels, regions = _components(ink >= max(9.0, 0.19 * peak))
    regions = [r for r in regions if r.area >= 2]
    if not regions:
        raise ValueError("No visible handwriting in the image.")

    normal = [
        r for r in regions if r.width < 9 * r.height and r.height < 9 * r.width
        and r.area >= 4
    ]
    if not normal:
        normal = regions
    interior = [r for r in normal if r.top > 0 and r.bottom < gray.shape[0]]
    if len(interior) >= max(2, min(6, len(normal) // 4)):
        normal = interior
    height = max(2.0, float(np.quantile([r.height for r in normal], 0.70)))
    area = float(np.quantile([r.area for r in normal], 0.60))
    cores = [
        r for r in normal if 0.42 * height <= r.height < 1.85 * height
        and r.area >= 0.20 * area and r.width <= 4 * height
    ]
    if not cores:
        if sparse:
            return [_strip(ink, labels, regions, height)]
        return [(0, 0, ink)]

    origin, tracks = _tracks(cores, height)
    offsets = np.array([r.center - origin for r in cores])
    ys = _centers(cores)[:, 1]
    distances = np.abs(ys[:, None] - np.asarray([s * offsets + y for s, y in tracks]).T)
    initial = np.argmin(distances, axis=1)
    spans = []
    for i in range(len(tracks)):
        supported = offsets[(initial == i) & (distances[:, i] < 0.65 * height)]
        spans.append(_main_span(supported, height) if len(supported) else (-np.inf, np.inf))
    left, right = np.asarray(spans).T

    def horizontal_cost(x):
        gap = np.maximum(left - x, x - right)
        return np.clip((gap - 0.40 * height) * 0.24, 0.0, 0.72 * height)

    groups = np.argmin(distances + np.vstack([horizontal_cost(x) for x in offsets]), axis=1)
    core_group = {r.labels[0]: int(group) for r, group in zip(cores, groups)}
    lines = [[] for _ in tracks]
    for region in regions:
        if region.width > 4.5 * height and region.height < 0.18 * height:
            continue
        x = region.center - origin
        ys = np.asarray([slope * x + y for slope, y in tracks])
        small = region.height < 0.43 * height and region.area < 0.6 * area
        cy = (region.top + 2 * region.bottom) / 3
        group = core_group.get(region.labels[0])
        if group is not None and abs(cy - ys[group]) > 0.90 * height:
            continue
        if group is None and small:
            group = _attach_small(region, cores, groups, height)
        if group is None:
            if small:
                ys = ys + 0.22 * height
            distance = np.abs(ys - cy)
            group = int((distance + horizontal_cost(x)).argmin())
            touches_edge = region.top == 0 or region.bottom == gray.shape[0]
            limit = 0.73 if small else 0.85
            if touches_edge:
                limit = 0.53
            if distance[group] > limit * height:
                continue
        lines[group].append(region)
    kept = _remove_clipped_tracks(lines, cores, groups, height, gray.shape[0])
    if not kept:
        if sparse:
            return [_strip(ink, labels, regions, height)]
        return [(0, 0, ink)]
    if len(kept) == 1 and not sparse:
        selected = {r.labels[0] for r in kept[0]}
        rejected = [r for r in regions if r.labels[0] not in selected]
        if all(r.area < 0.2 * area for r in rejected):
            return [(0, 0, ink)]
    return [_strip(ink, labels, line, height) for line in kept]


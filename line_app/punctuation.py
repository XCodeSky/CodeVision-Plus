"""Recognize small baseline marks alongside the existing character model."""

from functools import lru_cache

import numpy as np
from PIL import Image

from grid_app.config import PROJECT_ROOT

from .segmentation import _components

PUNCTUATION = ".,;:"
NEGATIVE = "other"
MODEL_PATH = PROJECT_ROOT / "models" / "line_punctuation_prototypes.npz"
FEATURE_SIZE = 16


def _bounds(regions):
    return (min(part.left for part in regions), min(part.top for part in regions),
            max(part.right for part in regions), max(part.bottom for part in regions))


def feature(pixels, box, baseline, height):
    """Return shape and line-relative geometry for a cropped mark."""
    left, top, right, bottom = box
    width, glyph_height = right - left, bottom - top
    scale = FEATURE_SIZE / max(width, glyph_height)
    size = (max(1, round(width * scale)), max(1, round(glyph_height * scale)))
    crop = pixels[top:bottom, left:right]
    patch = Image.fromarray((crop / max(1.0, float(crop.max())) * 255).astype(np.uint8))
    canvas = Image.new("L", (FEATURE_SIZE, FEATURE_SIZE))
    canvas.paste(patch.resize(size, Image.Resampling.BILINEAR),
                 ((FEATURE_SIZE - size[0]) // 2, (FEATURE_SIZE - size[1]) // 2))
    shape = np.asarray(canvas, dtype=np.float32).ravel() / 255.0
    geometry = np.asarray([width / height, glyph_height / height,
                           (bottom - baseline) / height], dtype=np.float32)
    return shape, geometry


@lru_cache(maxsize=1)
def _load_prototypes():
    try:
        with np.load(MODEL_PATH, allow_pickle=False) as data:
            labels = data["labels"]
            shapes = data["shapes"]
            geometry = data["geometry"]
    except (OSError, ValueError, KeyError) as exc:
        raise ValueError("Could not load the punctuation templates. Download models/line_punctuation_prototypes.npz again.") from exc
    if (set(labels) != {*PUNCTUATION, NEGATIVE} or shapes.shape != (len(labels), FEATURE_SIZE ** 2)
            or geometry.shape != (len(labels), 3)):
        raise ValueError("The punctuation template file is incompatible.")
    return labels, shapes, geometry


def _rank(shape, geometry, characters, bank):
    labels, shapes, positions = bank
    distances = (0.68 * np.abs(shapes - shape).mean(axis=1)
                 + np.abs(positions - geometry) @ np.asarray([0.22, 0.30, 0.19], dtype=np.float32))
    ranked = []
    for label in characters:
        choices = distances[labels == label]
        cost = float(np.partition(choices, 2)[:3].mean())
        ranked.append((label, cost))
    return sorted(ranked, key=lambda item: item[1])


def _rank_mark(shape, geometry, characters, bank):
    ranked = _rank(shape, geometry, (*characters, NEGATIVE), bank)
    other = next(cost for label, cost in ranked if label == NEGATIVE)
    return [(label, cost) for label, cost in ranked if label != NEGATIVE], other


def _line_baseline(boxes, baselines):
    centers = np.asarray([(box[0] + box[2]) / 2 for box in boxes], dtype=np.float32)
    unique = np.unique(centers)
    if len(unique) < 2:
        return 0.0, float(np.median(baselines))
    middle = float(np.mean(centers))
    slope, elevation = np.linalg.lstsq(
        np.column_stack((centers - middle, np.ones_like(centers))), baselines, rcond=None,
    )[0]
    return float(slope), float(elevation - slope * middle)


def _area_covered(region, box):
    left, top, right, bottom = box
    width = max(0, min(region.right, right) - max(region.left, left))
    height = max(0, min(region.bottom, bottom) - max(region.top, top))
    return width * height / (region.width * region.height)


def _percent_parts(regions, labels, height):
    parts = set()
    for slash in regions:
        if not (0.42 * height <= slash.height
                and 0.30 * slash.height <= slash.width <= 1.0 * slash.height):
            continue
        ys, xs = np.where(labels[slash.top:slash.bottom, slash.left:slash.right] == slash.labels[0])
        if xs.size < 4 or np.ptp(xs) == 0 or np.ptp(ys) == 0 or np.corrcoef(xs, ys)[0, 1] > -0.67:
            continue
        left, right = [], []
        slash_center = (slash.top + slash.bottom) / 2
        for loop in regions:
            dx = (loop.center - slash.center) / height
            dy = ((loop.top + loop.bottom) / 2 - slash_center) / height
            if (0.13 <= abs(dx) <= 0.65 and 0.09 <= abs(dy) <= 0.48 and dx * dy > 0
                    and 0.14 * height <= loop.height <= 0.47 * height
                    and 0.50 * loop.height <= loop.width <= 1.80 * loop.height):
                (left if dx < 0 else right).append(loop)
        if left and right:
            parts.update(item.labels[0] for item in (*left, slash, *right))
    return parts


def _near_body(region, bodies, height):
    gaps = [
        max(box[0] - region.right, region.left - box[2], 0)
        for box in bodies if _area_covered(region, box) < 0.50
    ]
    return 0.035 * height <= min(gaps, default=float("inf")) <= 0.70 * height


def _masked_pixels(ink, labels, regions, box):
    clean = np.zeros((box[3] - box[1], box[2] - box[0]), dtype=np.float32)
    left, top, right, bottom = box
    for part in regions:
        r = np.s_[part.top:part.bottom, part.left:part.right]
        t = np.s_[part.top - top:part.bottom - top, part.left - left:part.right - left]
        clean[t] = np.maximum(clean[t], np.where(labels[r] == part.labels[0], ink[r], 0))
    return clean


def recognize_punctuation(ink, boxes, baselines, ref_height):
    """Return ordered punctuation boxes and their ranked recognition results."""
    if len(boxes) == 0 or ref_height < 6:
        return []
    ink = np.asarray(ink, dtype=np.float32)
    slope, intercept = _line_baseline(boxes, baselines)
    peak = float(ink.max())
    if peak < 25:
        return []
    labels, regions = _components(ink >= max(14.0, 0.23 * peak))
    regular = [box for box in boxes if box[3] - box[1] >= 0.63 * ref_height]
    if not regular:
        return []

    small = []
    percent = _percent_parts(regions, labels, ref_height)
    for region in regions:
        if (region.labels[0] in percent or region.width > 0.66 * ref_height
                or region.height > 0.88 * ref_height
                or region.area < max(1, round(0.0011 * ref_height ** 2))
                or region.area < 0.22 * region.width * region.height
                or (region.width > 1.9 * region.height and region.width > 0.22 * ref_height)
                or not _near_body(region, regular, ref_height)):
            continue
        if any(
            _area_covered(region, box) >= 0.76
            and (box[2] - box[0] >= 0.76 * ref_height
                 or box[3] - box[1] > 1.17 * ref_height
                 or any(
                     other is not region and other.height > 0.62 * ref_height and _area_covered(other, box) >= 0.74
                     for other in regions
                 ))
            for box in regular
        ):
            continue
        local_base = slope * region.center + intercept
        top = (region.top - local_base) / ref_height
        bottom = (region.bottom - local_base) / ref_height
        if -1.08 <= top <= 0.24 and -0.82 <= bottom <= 0.59:
            small.append((region, top, bottom))

    if not small:
        return []
    bank = _load_prototypes()
    hypotheses = []
    for lower_idx, (lower, lower_top, lower_bottom) in enumerate(small):
        if lower_top > -0.62 and lower_bottom >= -0.31 and lower.height < 0.88 * ref_height:
            box = _bounds((lower,))
            pixels = _masked_pixels(ink, labels, (lower,), box)
            shape, geometry = feature(
                pixels, (0, 0, pixels.shape[1], pixels.shape[0]),
                slope * lower.center + intercept - box[1], ref_height,
            )
            ranked, other = _rank_mark(shape, geometry, ".,", bank)
            overhead = any(
                0.035 * ref_height < lower.top - upper.bottom < 0.47 * ref_height
                and abs(upper.center - lower.center) <= 0.24 * ref_height
                and upper.height <= 0.32 * ref_height
                for upper, _, _ in small
            )
            if ranked[0][1] < 0.142 and ranked[0][1] <= other - 0.004 and (
                (ranked[0][0] == "," and ranked[0][1] < 0.111 and not overhead
                 and lower_bottom > 0.072 and lower.height <= 0.78 * ref_height)
                or (ranked[0][0] == "." and lower.height <= 0.35 * ref_height
                    and 0.45 * lower.height <= lower.width <= 1.65 * lower.height)
            ):
                hypotheses.append((ranked[0][1] + 0.035, (lower_idx,), box, ranked))

        if lower_bottom < -0.33 or lower_top > 0.13:
            continue
        for upper_idx, (upper, upper_top, upper_bottom) in enumerate(small):
            if lower_idx == upper_idx:
                continue
            if (upper.height > 0.34 * ref_height or upper.width > 0.41 * ref_height
                    or upper_bottom > -0.26 or upper_top > -0.39
                    or abs(upper.center - lower.center) > 0.18 * ref_height
                    or not max(1, 0.045 * ref_height) <= lower.top - upper.bottom <= 0.61 * ref_height):
                continue
            box = _bounds((lower, upper))
            pixels = _masked_pixels(ink, labels, (lower, upper), box)
            center = (lower.center + upper.center) / 2
            shape, geometry = feature(
                pixels, (0, 0, pixels.shape[1], pixels.shape[0]),
                slope * center + intercept - box[1], ref_height,
            )
            ranked, other = _rank_mark(shape, geometry, ";:", bank)
            tall_lower = lower.height >= 0.40 * ref_height
            slim_stem = (lower.width < 0.57 * lower.height
                         and (lower_bottom < 0.25 or abs(upper.center - lower.center) > 0.14 * ref_height))
            rounded_dots = (lower.height <= 0.34 * ref_height
                            and 0.62 * lower.height <= lower.width <= 1.7 * lower.height
                            and max(lower.area, upper.area) <= 3.2 * min(lower.area, upper.area))
            if (ranked[0][1] < 0.142 and ranked[0][1] <= other - 0.009
                    and ((ranked[0][0] == ":" and rounded_dots)
                         or (ranked[0][0] == ";" and (not tall_lower or not slim_stem)))):
                # Give a plausible paired mark priority over its isolated lower stroke.
                hypotheses.append((ranked[0][1] - 0.06, (lower_idx, upper_idx), box, ranked))

    results = []
    used = set()
    for _, indices, box, ranked in sorted(hypotheses, key=lambda item: item[0]):
        if used.intersection(indices):
            continue
        if any(min(other[2], box[2]) - max(other[0], box[0]) > 0.65 * min(other[2] - other[0], box[2] - box[0])
               for other, _ in results):
            continue
        candidates = [(label, float(np.exp(-5.0 * cost))) for label, cost in ranked]
        results.append((box, {
            "char": candidates[0][0],
            "score": candidates[0][1],
            "candidates": candidates,
            "suspicious": candidates[0][1] < 0.60 or candidates[0][1] - candidates[1][1] < 0.13,
        }))
        used.update(indices)
    return sorted(results, key=lambda item: (item[0][0] + item[0][2]) / 2)


"""Recognize printed glyphs using the installed Windows font files."""

from functools import lru_cache
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from grid_app.labels import CHARACTERS
from .segmentation import segment_line


FONTS = {
    "Arial": "arial.ttf",
    "Calibri": "calibri.ttf",
    "Times New Roman": "times.ttf",
    "Consolas": "consola.ttf",
    "Segoe UI": "segoeui.ttf",
    "Verdana": "verdana.ttf",
}
TEMPLATE_SIZE = 64
FEATURE_SIZE = 24


def _font_path(filename):
    return Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / filename


def available_fonts():
    """Return the supported font families installed on this computer."""
    return tuple(name for name, filename in FONTS.items() if _font_path(filename).is_file())


def _feature(pixels):
    glyph = Image.fromarray(np.asarray(pixels, dtype=np.uint8))
    pixels = np.asarray(glyph.resize((FEATURE_SIZE, FEATURE_SIZE), Image.Resampling.BILINEAR),
                        dtype=np.float32)
    peak = max(float(pixels.max()), 1.0)
    return (pixels / peak).ravel()


@lru_cache(maxsize=len(FONTS))
def _templates(name):
    font = ImageFont.truetype(str(_font_path(FONTS[name])), TEMPLATE_SIZE)
    features, geometry, bearings = [], [], []
    origin, baseline = TEMPLATE_SIZE, TEMPLATE_SIZE
    for char in CHARACTERS:
        image = Image.new("L", (TEMPLATE_SIZE * 3, TEMPLATE_SIZE * 3))
        ImageDraw.Draw(image).text((origin, baseline), char, fill=255, font=font, anchor="ls")
        ink = np.asarray(image)
        ys, xs = np.where(ink >= 36)
        top, bottom = int(ys.min()), int(ys.max()) + 1
        left, right = int(xs.min()), int(xs.max()) + 1
        features.append(_feature(ink[top:bottom, left:right]))
        geometry.append((right - left, top - baseline, bottom - baseline))
        bearings.append((left - origin, font.getlength(char) - right + origin))
    return np.stack(features), np.asarray(geometry, dtype=np.float32), np.asarray(bearings)


def _shape_distances(observed, expected):
    observed_energy = (observed ** 2).sum(axis=1)[:, None]
    expected_energy = (expected ** 2).sum(axis=1)[None, :]
    energy = observed_energy + expected_energy
    return np.clip(1 - 2 * (observed @ expected.T) / np.maximum(energy, 1e-6), 0, 1)


def _hypotheses(bounds, geometry, distances):
    glyphs = np.linspace(0, len(bounds) - 1, min(16, len(bounds)), dtype=int)
    candidates = np.argsort(distances[glyphs], axis=1)[:, :6]
    observed = bounds[glyphs, None, :]
    expected = geometry[candidates]
    height_ratio = (observed[..., 2] - observed[..., 1]) / (expected[..., 2] - expected[..., 1])
    width_ratio = observed[..., 0] / expected[..., 0]
    scale = height_ratio ** .72 * width_ratio ** .28
    baseline = (observed[..., 1] + observed[..., 2] -
                scale * (expected[..., 1] + expected[..., 2])) / 2
    return scale.ravel(), baseline.ravel()


def _all_costs(bounds, geometry, shape, scales, baselines):
    scales, baselines = np.asarray(scales)[:, None, None], np.asarray(baselines)[:, None, None]
    observed_width, observed_top, observed_bottom = bounds.T
    expected_width, expected_top, expected_bottom = geometry.T
    width = np.abs(np.log((observed_width[:, None] + 1) / (scales * expected_width + 1)))
    height = np.abs(np.log((observed_bottom - observed_top)[:, None] + 1) -
                    np.log(scales * (expected_bottom - expected_top) + 1))
    center = np.abs(
        ((observed_top + observed_bottom) / 2)[:, None] -
        (baselines + scales * (expected_top + expected_bottom) / 2)
    ) / np.maximum(scales * TEMPLATE_SIZE, 1)
    return shape + 0.33 * width + 0.42 * height + 1.55 * center


def _font_fit(features, bounds, name):
    templates, geometry, _ = _templates(name)
    shape = _shape_distances(features, templates)
    scales, baselines = _hypotheses(bounds, geometry, shape)
    costs = _all_costs(bounds, geometry, shape, scales, baselines)
    best = int(costs.min(axis=2).mean(axis=1).argmin())
    current = costs[best]
    scale, baseline = float(scales[best]), float(baselines[best])

    # Refitting one baseline and scale keeps case-dependent glyph size in the comparison.
    for _ in range(2):
        selected = geometry[current.argmin(axis=1)]
        expected_y = selected[:, 1:].ravel()
        observed_y = bounds[:, 1:].ravel()
        fit, *_ = np.linalg.lstsq(np.column_stack((expected_y, np.ones(len(expected_y)))),
                                 observed_y, rcond=None)
        if fit[0] <= 0:
            break
        proposal = _all_costs(bounds, geometry, shape, [fit[0]], [fit[1]])[0]
        if proposal.min(axis=1).mean() >= current.min(axis=1).mean():
            break
        current = proposal
        scale, baseline = float(fit[0]), float(fit[1])
    return current, scale, baseline


def _projected_fit(ink, name, scale, baseline):
    """Decode alternative boundaries through touching or kerned glyphs."""
    templates, geometry, _ = _templates(name)
    mask = ink >= max(18, float(ink.max()) * .23)
    foreground = np.flatnonzero(mask.any(axis=0))
    if len(foreground) == 0:
        return None
    first, end = int(foreground[0]), int(foreground[-1]) + 1
    if end - first > 1800:
        return None
    widths = np.unique(np.maximum(1, (geometry[:, :1] * scale).round().astype(int) + np.arange(-2, 3)))
    on_column = mask.any(axis=0)
    next_ink = np.full(end + 1, end, dtype=int)
    for col in range(end - 1, first - 1, -1):
        next_ink[col] = col if on_column[col] else next_ink[col + 1]

    candidates = []
    for left in foreground:
        right_candidates = np.minimum(left + widths, end)
        after_gap = next_ink[right_candidates]
        for following in np.unique(after_gap):
            right = int(following)
            while right > left and not on_column[right - 1]:
                right -= 1
            if right > right_candidates.max():
                continue
            ys = np.flatnonzero(mask[:, left:right].any(axis=1))
            if ys.size:
                candidates.append((int(left), int(ys[0]), right, int(ys[-1]) + 1, int(following)))
    if not candidates:
        return None
    features = np.stack([
        _feature(ink[top:bottom, left:right]) for left, top, right, bottom, _ in candidates
    ])
    bounds = np.asarray([(right - left, top, bottom) for left, top, right, bottom, _ in candidates])
    costs = _all_costs(bounds, geometry, _shape_distances(features, templates),
                       [scale], [baseline])[0]

    sums = np.full(end + 1, np.inf)
    sums[first] = 0
    previous = {}
    for index, (left, _, right, _, following) in enumerate(candidates):
        if not np.isfinite(sums[left]):
            continue
        crossing = 0
        if right < end:
            crossing = np.count_nonzero(mask[:, right - 1] & mask[:, right])
        cost = sums[left] + costs[index].min() + .04 + crossing / max(2, TEMPLATE_SIZE * scale) * .9
        if cost < sums[following]:
            sums[following] = cost
            previous[following] = index
    if end not in previous:
        return None
    selected = []
    follow = end
    while follow != first:
        index = previous[follow]
        selected.append(index)
        follow = candidates[index][0]
    selected.reverse()
    return costs[selected], [candidates[index][:4] for index in selected]


def _use_font_spacing(costs, boxes, font, scale):
    """Use the preceding and following ink gaps for nearly identical vertical strokes."""
    _, _, bearings = _templates(font)
    capital_i, small_l = CHARACTERS.index("I"), CHARACTERS.index("l")
    best = costs.argmin(axis=1)
    adjusted = costs.copy()
    for index, chosen in enumerate(best):
        if chosen not in {capital_i, small_l} or abs(costs[index, capital_i] - costs[index, small_l]) > .055:
            continue
        for code in (capital_i, small_l):
            errors = []
            if index:
                gap = boxes[index][0] - boxes[index - 1][2]
                if abs(gap) <= .17 * TEMPLATE_SIZE * scale:
                    expected = scale * (bearings[best[index - 1], 1] + bearings[code, 0])
                    errors.append(abs(gap - expected))
            if index + 1 < len(best):
                gap = boxes[index + 1][0] - boxes[index][2]
                if abs(gap) <= .17 * TEMPLATE_SIZE * scale:
                    expected = scale * (bearings[code, 1] + bearings[best[index + 1], 0])
                    errors.append(abs(gap - expected))
            if errors:
                adjusted[index, code] += .10 * min(1.0, np.mean(errors) / max(1, 5 * scale))
    return adjusted


def recognize_printed(image, font=None):
    """Recognize a single line in a supported regular font."""
    installed = available_fonts()
    if not installed:
        raise ValueError("找不到支持的电脑字体。")
    if font is None or str(font).strip().casefold() in {"auto", "自动"}:
        candidates = installed
    else:
        aliases = {name.casefold(): name for name in installed}
        aliases.update({Path(FONTS[name]).stem.casefold(): name for name in installed})
        name = aliases.get(str(font).strip().casefold())
        if name is None:
            raise ValueError("不支持该字体。可用字体：" + "、".join(installed))
        candidates = (name,)

    ink, boxes = segment_line(image)
    if not boxes:
        raise ValueError("没有检测到可识别的字符。")
    features = np.stack([_feature(ink[top:bottom, left:right]) for left, top, right, bottom in boxes])
    bounds = np.asarray([(right - left, top, bottom) for left, top, right, bottom in boxes],
                        dtype=np.float32)
    fits = [(name, *_font_fit(features, bounds, name)) for name in candidates]
    name, costs, scale, baseline = min(fits, key=lambda item: item[1].min(axis=1).mean())
    if costs.min(axis=1).max() > .13:
        decoded = _projected_fit(ink, name, scale, baseline)
        if decoded is not None:
            alternative_costs, alternative_boxes = decoded
            if alternative_costs.min(axis=1).mean() < costs.min(axis=1).mean():
                costs, boxes = alternative_costs, alternative_boxes
    costs = _use_font_spacing(costs, boxes, name, scale)

    glyphs = []
    for position, row in enumerate(costs, start=1):
        indices = np.argsort(row)[:3]
        ranked = [(CHARACTERS[k], float(np.exp(-2.5 * row[k]))) for k in indices]
        glyphs.append({
            "position": position,
            "char": ranked[0][0],
            "score": ranked[0][1],
            "candidates": ranked,
            "suspicious": bool(row[indices[0]] > .28 or row[indices[1]] - row[indices[0]] < .06),
        })
    return {
        "text": "".join(item["char"] for item in glyphs),
        "glyphs": glyphs,
        "boxes": boxes,
        "font": name,
    }

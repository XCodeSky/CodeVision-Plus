"""Align handwritten pages to transcripts and prepare individual training glyphs."""

from pathlib import Path

import numpy as np
from PIL import Image

from .labels import CHARACTERS, DIGITS, LOWERCASE, UPPERCASE
from .splitting import to_model_input

CANVAS = 64
CANVAS_BASELINE = 0.625  # The baseline and cap height match median UJI geometry.
CANVAS_CAP = 0.31
INK_THRESHOLD = 0.35
MIN_AREA = 8

# Exclude glyphs whose bottom edges can extend below the baseline.
BASELINE_CHARS = set(UPPERCASE + DIGITS + LOWERCASE) - set("gjpqyfJQ79")
CAP_LETTERS = set(UPPERCASE) - set("JQ")
CAP_DIGITS = set(DIGITS) - set("79")
X_HEIGHT_CHARS = set("acemnorsuvwxz")

# Alignment penalties use the same units as negative log scores.
MAX_MERGE = 3
MAX_SPLIT = 3
MERGE_PENALTY = 2.0
SPLIT_PENALTY = 2.0
SKIP_PENALTY = 4.0
DOUBTFUL_CUT = 2.5


class HandwritingError(Exception):
    """Raised when the page and transcript cannot be aligned reliably."""


def read_transcript(path):
    """Return the writer ID and transcribed lines from a companion text file."""
    path = Path(path)
    writer = None
    lines = []
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        text = "".join(raw.split())
        if not text or not text.isascii():  # Skip non-ASCII instructions; '#' is a valid transcript label.
            continue
        if text.lower().startswith("writer="):
            writer = text.split("=", 1)[1]
            continue
        unknown = sorted(set(text) - set(CHARACTERS))
        if unknown:
            raise HandwritingError(f"{path.name}：有不支持的字符 {''.join(unknown)}")
        lines.append(text)
    if not writer:
        raise HandwritingError(f"{path.name}：缺少 writer=书写者编号 这一行（例如 writer=writer_01）")
    if not lines:
        raise HandwritingError(f"{path.name}：没有抄写内容")
    return writer, lines


def ink_map(rgb):
    """Return float32 ink intensity with 0 for paper and 1 for typical ink."""
    rgb = np.asarray(rgb, dtype=np.float32)
    paper = np.median(rgb.reshape(-1, 3), axis=0)
    distance = np.sqrt(((rgb - paper) ** 2).sum(axis=2))
    level = float(np.percentile(distance, 99.9))
    strokes = distance[distance > 0.5 * level]
    if level <= 0 or strokes.size == 0:
        return np.zeros(distance.shape, dtype=np.float32)
    peak = float(np.median(strokes))
    return np.clip(distance / peak, 0.0, 1.0).astype(np.float32)


def label_components(mask, diagonal=True):
    """Return component IDs and count using 4- or 8-neighbor connectivity."""
    height, width = mask.shape
    parent = [0]

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    runs = []
    previous = []
    reach = 0 if diagonal else 1  # Four-neighbor connectivity requires overlapping columns on adjacent rows.
    edges = np.zeros(width + 2, dtype=np.int8)
    for y in range(height):
        edges[1:-1] = mask[y]
        change = np.diff(edges)
        starts = np.flatnonzero(change == 1)
        ends = np.flatnonzero(change == -1)
        current = []
        k = 0
        for start, end in zip(starts, ends):
            label = len(parent)
            parent.append(label)
            while k < len(previous) and previous[k][1] < start + reach:
                k += 1
            j = k
            while j < len(previous) and previous[j][0] <= end - reach:
                a, b = find(label), find(previous[j][2])
                if a != b:
                    parent[max(a, b)] = min(a, b)
                j += 1
            current.append((start, end, label))
            runs.append((y, start, end, label))
        previous = current

    image = np.zeros((height, width), dtype=np.int32)
    final = {}
    for y, start, end, label in runs:
        number = final.setdefault(find(label), len(final) + 1)
        image[y, start:end] = number
    return image, len(final)


def center_x(blob):
    return (blob["left"] + blob["right"]) / 2


def center_y(blob):
    return (blob["top"] + blob["bottom"]) / 2


def blob_height(blob):
    return blob["bottom"] - blob["top"]


def _box_stats(labels, count):
    ys, xs = np.nonzero(labels)
    ids = labels[ys, xs]
    area = np.bincount(ids, minlength=count + 1)
    top = np.full(count + 1, labels.shape[0])
    np.minimum.at(top, ids, ys)
    bottom = np.zeros(count + 1, dtype=int)
    np.maximum.at(bottom, ids, ys + 1)
    left = np.full(count + 1, labels.shape[1])
    np.minimum.at(left, ids, xs)
    right = np.zeros(count + 1, dtype=int)
    np.maximum.at(right, ids, xs + 1)
    return top, bottom, left, right, area


def _merge_into(host, part):
    host["ids"] = host["ids"] | part["ids"]
    host["top"] = min(host["top"], part["top"])
    host["bottom"] = max(host["bottom"], part["bottom"])
    host["left"] = min(host["left"], part["left"])
    host["right"] = max(host["right"], part["right"])
    host["area"] += part["area"]


def make_blobs(labels, count):
    page_height, page_width = labels.shape
    top, bottom, left, right, area = _box_stats(labels, count)
    pieces = []
    for k in range(1, count + 1):
        tall, wide = bottom[k] - top[k], right[k] - left[k]
        if area[k] < MIN_AREA or tall > 0.5 * page_height or wide > 0.5 * page_width:
            continue
        pieces.append({"ids": {k}, "top": int(top[k]), "bottom": int(bottom[k]),
                       "left": int(left[k]), "right": int(right[k]), "area": int(area[k])})
    if not pieces:
        raise HandwritingError("图片里没有找到笔迹")
    unit = float(np.median([blob_height(p) for p in pieces]))
    typical_area = float(np.median([p["area"] for p in pieces]))

    def is_small(p):
        return blob_height(p) < 0.45 * unit and p["area"] < 0.3 * typical_area

    big = [p for p in pieces if not is_small(p)]
    small = [p for p in pieces if is_small(p)]
    margin = 0.15 * unit
    for part in sorted(small, key=lambda p: -p["area"]):
        cx = center_x(part)
        best, best_score = None, None
        for host in big:
            if not host["left"] - margin <= cx <= host["right"] + margin:
                continue
            gap = max(0, host["top"] - part["bottom"], part["top"] - host["bottom"])
            if gap > 0.7 * unit:
                continue
            score = abs(cx - center_x(host)) + 0.5 * gap
            if best is None or score < best_score:
                best, best_score = host, score
        if best is None:
            big.append(part)
        else:
            _merge_into(best, part)
    return big, unit


def _fit_line(points):
    xs = np.array([p[0] for p in points], dtype=float)
    ys = np.array([p[1] for p in points], dtype=float)
    if len(points) >= 3 and np.ptp(xs) > 1:
        slope = float(np.polyfit(xs, ys, 1)[0])
        slope = float(np.clip(slope, -0.15, 0.15))
        return slope, float(ys.mean() - slope * xs.mean())
    return 0.0, float(ys.mean())


def _local_baseline(line, x, count=8):
    """Estimate the local baseline from the lower quartile of nearby bottom edges."""
    near = sorted(line, key=lambda b: abs(center_x(b) - x))[:count]
    return float(np.percentile([b["bottom"] for b in near], 25))


def _grow(chain, remaining, unit, direction):
    while True:
        edge = max(chain, key=center_x) if direction > 0 else min(chain, key=center_x)
        best = None
        for blob in remaining:
            step = (center_x(blob) - center_x(edge)) * direction
            gap = blob["left"] - edge["right"] if direction > 0 else edge["left"] - blob["right"]
            if step <= 0 or gap > 6 * unit:
                continue
            beside = min(blob["bottom"], edge["bottom"]) - max(blob["top"], edge["top"])
            base = _local_baseline(chain, center_x(blob))
            zone_top, zone_bottom = base - 0.6 * unit, base + 0.2 * unit
            overlap = min(blob["bottom"], zone_bottom) - max(blob["top"], zone_top)
            if (beside < 0.4 * min(blob_height(blob), blob_height(edge))
                    and overlap < 0.4 * min(blob_height(blob), zone_bottom - zone_top)):
                continue
            if best is None or step < best[0]:
                best = (step, blob)
        if best is None:
            return
        chain.append(best[1])
        remaining[:] = [b for b in remaining if b is not best[1]]


def _same_line(a, b, unit):
    if np.mean([center_x(x) for x in a]) > np.mean([center_x(x) for x in b]):
        a, b = b, a
    a_right = max(x["right"] for x in a)
    b_left = min(x["left"] for x in b)
    if a_right - b_left > 0.5 * unit:
        return False
    if b_left - a_right > 12 * unit:
        return False
    return abs(_local_baseline(a, a_right) - _local_baseline(b, b_left)) < 0.5 * unit


def group_lines(blobs, line_count, unit):
    """Group components into rows in top-to-bottom, left-to-right order."""
    remaining = list(blobs)
    chains = []
    while remaining:
        seed = min(remaining, key=center_y)
        remaining = [b for b in remaining if b is not seed]
        chain = [seed]
        _grow(chain, remaining, unit, 1)
        _grow(chain, remaining, unit, -1)
        chains.append(chain)

    joined = True
    while joined:
        joined = False
        for i in range(len(chains)):
            for j in range(len(chains)):
                if i != j and _same_line(chains[i], chains[j], unit):
                    chains[i] = chains[i] + chains[j]
                    del chains[j]
                    joined = True
                    break
            if joined:
                break

    chains.sort(key=len, reverse=True)
    lines, extra = chains[:line_count], chains[line_count:]
    if len(lines) < line_count:
        raise HandwritingError(f"图片里只找到 {len(lines)} 行字，抄写文件里有 {line_count} 行")
    cores = [list(line) for line in lines]  # Use the original row groups when assigning detached components.
    for chain in extra:
        for blob in chain:
            distance = [abs(blob["bottom"] - _local_baseline(core, center_x(blob))) for core in cores]
            lines[int(np.argmin(distance))].append(blob)
    order = np.argsort([np.median([b["bottom"] for b in line]) for line in lines])
    return [sorted(lines[k], key=center_x) for k in order]


def _robust_baseline(points, unit):
    """Fit a baseline while excluding descenders and detached marks as outliers."""
    slope, intercept = _fit_line(points)
    for _ in range(4):
        kept = [(x, y) for x, y in points if -0.6 * unit < y - (slope * x + intercept) < 0.2 * unit]
        if len(kept) < 2:
            break
        slope, intercept = _fit_line(kept)
    return slope, intercept


def _reference_height(blobs, slope, intercept, unit):
    heights = []
    for blob in blobs:
        base = slope * center_x(blob) + intercept
        if abs(blob["bottom"] - base) < 0.25 * unit:
            heights.append(base - blob["top"])
    if not heights:
        return float(unit)
    return float(max(np.percentile(heights, 75), 0.5 * unit))


def _dilate(mask):
    tall = mask.copy()
    tall[1:, :] |= mask[:-1, :]
    tall[:-1, :] |= mask[1:, :]
    grown = tall.copy()
    grown[:, 1:] |= tall[:, :-1]
    grown[:, :-1] |= tall[:, 1:]
    return grown


def _paste(canvas, pixels, y, x):
    h, w = pixels.shape
    y0, x0 = max(y, 0), max(x, 0)
    y1, x1 = min(y + h, canvas.shape[0]), min(x + w, canvas.shape[1])
    if y0 < y1 and x0 < x1:
        target = canvas[y0:y1, x0:x1]
        np.maximum(target, pixels[y0 - y:y1 - y, x0 - x:x1 - x], out=target)
    return (y0, x0, y1, x1) == (y, x, y + h, x + w)


def make_spec(ids, region, mask=None):
    """Describe a glyph by component IDs, bounds, and an optional split mask."""
    return {"ids": set(ids), "region": tuple(int(v) for v in region), "mask": mask}


def extract_piece(ink, labels, spec, soft=False):
    """Return tight glyph pixels and their top-left offset, or None for an empty piece."""
    top, bottom, left, right = spec["region"]
    pad = 2 if soft else 0
    t, b = max(top - pad, 0), min(bottom + pad, labels.shape[0])
    l, r = max(left - pad, 0), min(right + pad, labels.shape[1])
    sub = labels[t:b, l:r]
    mask = np.isin(sub, list(spec["ids"]))
    if spec["mask"] is not None:
        own = np.zeros(sub.shape, dtype=bool)
        own[top - t:bottom - t, left - l:right - l] = spec["mask"]
        mask &= own
    if soft:
        mask = _dilate(mask) & ((sub == 0) | mask)  # Preserve antialiasing without adding pixels from other components.
    if not mask.any():
        return None
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    y0, y1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    pixels = np.where(mask, ink[t:b, l:r], 0.0)[y0:y1, c0:c1]
    return pixels.astype(np.float32), int(t + y0), int(l + c0)


def split_blob(mask, paths):
    """Return left-to-right masks for touching glyphs, or None if a piece is empty."""
    height, width = mask.shape
    columns = np.arange(width)[np.newaxis, :]
    segment = np.zeros(mask.shape, dtype=int)
    on_path = np.zeros(mask.shape, dtype=bool)
    for path in paths:
        limit = np.asarray(path)[:, np.newaxis]
        segment += columns >= limit
        on_path |= columns == limit
    rest = mask & ~on_path
    parts, count = label_components(rest, diagonal=False)
    owner = np.zeros(count + 1, dtype=int)
    for k in range(1, count + 1):
        votes = np.bincount(segment[parts == k], minlength=len(paths) + 1)
        owner[k] = int(votes.argmax())
    assigned = np.where(parts > 0, owner[parts], segment)
    pieces = [mask & (assigned == s) for s in range(len(paths) + 1)]
    if any(not piece.any() for piece in pieces):
        return None
    return pieces


def cut_path(mask, column, radius):
    """Find a minimum-cost cut with at most one column of drift between rows."""
    height, width = mask.shape
    lo, hi = max(1, column - radius), min(width - 1, column + radius)
    if lo > hi:
        return np.full(height, min(max(column, 0), width), dtype=int)
    xs = np.arange(lo, hi + 1)
    # Penalize crossing ink more heavily than drifting from the candidate column.
    cost = mask[:, lo:hi + 1].astype(np.float32) * 10.0 + 0.02 * np.abs(xs - column)
    total = cost[0].copy()
    came = np.zeros((height, len(xs)), dtype=np.int8)
    inf = np.float32(np.inf)
    for y in range(1, height):
        from_left = np.concatenate([[inf], total[:-1]]) + 0.1
        from_right = np.concatenate([total[1:], [inf]]) + 0.1
        options = np.stack([from_left, total, from_right])
        best = options.argmin(axis=0)
        total = options[best, np.arange(len(xs))] + cost[y]
        came[y] = best - 1
    path = np.zeros(height, dtype=int)
    k = int(total.argmin())
    for y in range(height - 1, -1, -1):
        path[y] = xs[k]
        k += int(came[y, k])
    return path


def _score_input(piece, slope, intercept, size):
    pixels, top, left = piece
    cell = np.zeros((size, size), dtype=np.float32)
    middle = left + pixels.shape[1] / 2
    cell_top = slope * middle + intercept - 0.64 * size
    _paste(cell, pixels * 255.0, int(round(top - cell_top)), int(round((size - pixels.shape[1]) / 2)))
    return to_model_input(cell)


def _region(group):
    return (min(b["top"] for b in group), max(b["bottom"] for b in group),
            min(b["left"] for b in group), max(b["right"] for b in group))


def align_line(blobs, text, ink, labels, scorer, unit):
    """Align glyph pieces to the transcript and return their negative log scores with penalties."""
    n, m = len(blobs), len(text)
    slope, intercept = _robust_baseline([(center_x(b), b["bottom"]) for b in blobs], unit)
    reference = _reference_height(blobs, slope, intercept, unit)
    size = max(16, int(round(reference / 0.44)))
    typical_area = float(np.median([b["area"] for b in blobs]))

    # Collect merge and split candidates, then score them in one batch.
    requests = {}
    for i in range(n):
        for k in range(1, MAX_MERGE + 1):
            if i + k > n:
                break
            group = blobs[i:i + k]
            if k > 1 and group[-1]["left"] - max(b["right"] for b in group[:-1]) > 0.5 * reference:
                break
            ids = set().union(*(b["ids"] for b in group))
            requests[("span", i, k)] = make_spec(ids, _region(group))
    cuts = {}
    for i, blob in enumerate(blobs):
        width = blob["right"] - blob["left"]
        if width < 0.5 * reference:
            continue
        step = max(1, int(round(reference / 10)))
        margin = int(round(0.2 * reference))
        region = _region([blob])
        top, bottom, left, right = region
        mask = np.isin(labels[top:bottom, left:right], list(blob["ids"]))
        radius = max(2, int(round(0.3 * reference)))
        paths, seen = {}, set()
        for c in range(margin, width - margin + 1, step):
            path = cut_path(mask, c, radius)
            if tuple(path) not in seen:
                seen.add(tuple(path))
                paths[c] = path
        options = {"two": [], "three": []}
        for c, path in paths.items():
            pieces = split_blob(mask, [path])
            if pieces is not None:
                options["two"].append(c)
                for s in range(2):
                    requests[("cut", i, c, s)] = make_spec(blob["ids"], region, pieces[s])
        if width >= 1.3 * reference:
            for a, path_a in paths.items():
                for b, path_b in paths.items():
                    if b - a < 0.3 * reference or not np.all(path_b > path_a):
                        continue
                    pieces = split_blob(mask, [path_a, path_b])
                    if pieces is not None:
                        options["three"].append((a, b))
                        for s in range(3):
                            requests[("cut3", i, a, b, s)] = make_spec(blob["ids"], region, pieces[s])
        if options["two"] or options["three"]:
            cuts[i] = options

    keys = list(requests)
    inputs = []
    valid = []
    for key in keys:
        piece = extract_piece(ink, labels, requests[key])
        valid.append(piece is not None)
        inputs.append(_score_input(piece, slope, intercept, size) if piece is not None
                      else np.zeros((32, 32), dtype=np.float32))
    scores = scorer(np.stack(inputs))
    table = {key: row for key, row, ok in zip(keys, scores, valid) if ok}

    # Track the minimum alignment cost for each (consumed components, matched labels) state.
    wanted = [CHARACTERS.index(c) for c in text]
    inf = float("inf")
    cost = np.full((n + 1, m + 1), inf)
    step_used = {}
    cost[0, 0] = 0.0

    def relax(i, j, value, how):
        if value < cost[i, j]:
            cost[i, j] = value
            step_used[(i, j)] = how

    for i in range(n + 1):
        for j in range(m + 1):
            here = cost[i, j]
            if here == inf:
                continue
            for k in range(1, MAX_MERGE + 1):
                key = ("span", i, k)
                if j >= m or key not in table:
                    break
                penalty = -table[key][wanted[j]]
                relax(i + k, j + 1, here + penalty + MERGE_PENALTY * (k - 1), ("span", i, j, k, [penalty]))
            if i < n and i in cuts:
                for t in range(2, MAX_SPLIT + 1):
                    if j + t > m:
                        break
                    best = _best_cut(table, i, cuts[i], wanted[j:j + t])
                    if best is not None:
                        total, positions, parts = best
                        relax(i + 1, j + t, here + total + SPLIT_PENALTY * (t - 1),
                              ("split", i, j, positions, parts))
            if i < n and blobs[i]["area"] < 0.3 * typical_area:
                relax(i + 1, j, here + SKIP_PENALTY, ("skip", i, j))

    if cost[n, m] == inf:
        raise HandwritingError(f"找到 {n} 块笔迹，要对上 {m} 个字，切开 / 合并 / 跳过都凑不上")

    # Backtrack from the final state to recover the selected glyph pieces.
    specs, penalties = [], []
    i, j = n, m
    while (i, j) != (0, 0):
        how = step_used[(i, j)]
        doubtful = False
        if how[0] == "span":
            _, i0, j0, k, parts = how
            pieces = [("span", i0, k)]
        elif how[0] == "split":
            _, i0, j0, positions, parts = how
            if len(positions) == 1:
                pieces = [("cut", i0, positions[0], s) for s in range(2)]
            else:
                pieces = [("cut3", i0, *positions, s) for s in range(3)]
            doubtful = max(parts) > DOUBTFUL_CUT
        else:
            _, i0, j0 = how
            pieces, parts = [], []
        for offset in reversed(range(len(pieces))):
            specs.append(dict(requests[pieces[offset]], char=text[j0 + offset], doubtful=doubtful))
            penalties.append(parts[offset])
        i, j = i0, j0
    specs.reverse()
    penalties.reverse()
    return specs, penalties


def _best_cut(table, i, options, wanted):
    """Return the lowest-cost cut and piece costs, or None if splitting fails."""
    if len(wanted) == 2:
        choices = [((c,), [("cut", i, c, s) for s in range(2)]) for c in options["two"]]
    else:
        choices = [(pair, [("cut3", i, *pair, s) for s in range(3)]) for pair in options["three"]]
    best = None
    for positions, keys in choices:
        rows = [table.get(key) for key in keys]
        if any(row is None for row in rows):
            continue
        parts = [-row[char] for row, char in zip(rows, wanted)]
        if best is None or sum(parts) < best[0]:
            best = (sum(parts), positions, parts)
    return best


def line_geometry(glyphs, unit):
    """Return the baseline slope, intercept, and estimated capital height."""
    points = [(g["cx"], g["bottom"]) for g in glyphs if g["char"] in BASELINE_CHARS]
    if len(points) < 2:
        points = [(g["cx"], g["bottom"]) for g in glyphs]
    slope, intercept = _robust_baseline(points, unit)
    for group in (CAP_LETTERS, CAP_DIGITS):
        heights = [slope * g["cx"] + intercept - g["top"] for g in glyphs if g["char"] in group]
        if len(heights) >= 2:
            return slope, intercept, float(np.median(heights))
    heights = [slope * g["cx"] + intercept - g["top"] for g in glyphs if g["char"] in X_HEIGHT_CHARS]
    if heights:
        return slope, intercept, 1.5 * float(np.median(heights))
    return slope, intercept, float(unit)


def glyph_canvas(pixels, top, baseline_y, cap_height):
    """Normalize glyphs to a shared baseline and capital height while preserving relative size."""
    scale = CANVAS_CAP * CANVAS / cap_height
    height, width = pixels.shape
    new_w, new_h = max(1, int(round(width * scale))), max(1, int(round(height * scale)))
    image = Image.fromarray(np.clip(pixels * 255.0, 0, 255).astype(np.uint8))
    method = Image.Resampling.BOX if scale <= 1 else Image.Resampling.LANCZOS
    small = np.asarray(image.resize((new_w, new_h), method), dtype=np.float32)
    canvas = np.zeros((CANVAS, CANVAS), dtype=np.float32)
    y = int(round(CANVAS_BASELINE * CANVAS + (top - baseline_y) * scale))
    x = int(round((CANVAS - new_w) / 2))
    complete = _paste(canvas, small, y, x)
    peak = float(canvas.max())
    if peak > 0:
        canvas = canvas / peak * 255.0
    return canvas.astype(np.uint8), complete


def process_page(image_path, transcript_path, scorer):
    """Return the writer ID and glyph records in reading order."""
    writer, texts = read_transcript(transcript_path)
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    ink = ink_map(rgb)
    labels, count = label_components(ink > INK_THRESHOLD)
    blobs, unit = make_blobs(labels, count)
    lines = group_lines(blobs, len(texts), unit)

    glyphs = []
    for number, (line_blobs, text) in enumerate(zip(lines, texts), start=1):
        try:
            specs, penalties = align_line(line_blobs, text, ink, labels, scorer, unit)
        except HandwritingError as exc:
            raise HandwritingError(f"第 {number} 行（{text}）：{exc}") from exc
        pieces = []
        for spec, penalty in zip(specs, penalties):
            pixels, top, left = extract_piece(ink, labels, spec, soft=True)
            pieces.append({"char": spec["char"], "pixels": pixels, "top": top, "left": left,
                           "bottom": top + pixels.shape[0], "cx": left + pixels.shape[1] / 2,
                           "penalty": float(penalty),
                           "cut": spec["mask"] is not None,
                           "doubtful": spec["doubtful"]})
        slope, intercept, cap = line_geometry(pieces, unit)
        for position, piece in enumerate(pieces, start=1):
            canvas, complete = glyph_canvas(piece["pixels"], piece["top"],
                                            slope * piece["cx"] + intercept, cap)
            height, width = piece["pixels"].shape
            glyphs.append({"char": piece["char"], "line": number, "position": position,
                           "canvas": canvas, "complete": complete, "penalty": piece["penalty"],
                           "cut": piece["cut"], "doubtful": piece["doubtful"],
                           "box": (piece["left"], piece["top"], piece["left"] + width, piece["top"] + height)})
    return writer, glyphs


def assign_splits(records):
    """Reserve the last occurrence of each repeated character per writer for testing."""
    last, count = {}, {}
    for index, record in enumerate(records):
        key = (record["writer"], record["char"])
        last[key] = index
        count[key] = count.get(key, 0) + 1
    for index, record in enumerate(records):
        key = (record["writer"], record["char"])
        record["split"] = "test" if last[key] == index and count[key] >= 2 else "train"
    return records

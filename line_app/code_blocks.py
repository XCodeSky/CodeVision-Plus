"""Extract notebook inputs while keeping indentation and interior blank lines."""

import numpy as np


def _separators(gray):
    # The divider between the line numbers and the input area is a thin,
    # low-contrast vertical rule, lighter than the text on either side.
    # Vertical smoothing keeps faint rules continuous after JPEG compression.
    rule = np.pad(gray, ((1, 1), (0, 0)), mode="edge").astype(np.uint16)
    average = (rule[:-2] + rule[1:-1] + rule[2:]) // 3
    mask = (average >= 200) & (average < 242)
    padded = np.pad(mask, ((1, 1), (0, 0)))
    columns, edges = np.nonzero((padded[1:] ^ padded[:-1]).T)
    starts, stops = edges[::2], edges[1::2]
    possible = np.flatnonzero(stops - starts >= 17)
    for index in possible:
        x = int(columns[2 * index])
        y, bottom = int(starts[index]), int(stops[index])
        if x < 5 or x + 6 >= gray.shape[1]:
            continue
        stroke = gray[y + 2:bottom - 2, x]
        if np.std(stroke) > 5 or np.median(stroke) < 210:
            continue
        # A divider has a light gray background to either side. Reject the
        # outer border and the anti-aliased edges of tall letters.
        sides = gray[y + 2:bottom - 2, [x - 5, x - 3, x + 3]]
        if np.min(np.mean((sides >= 241) & (sides <= 251), axis=0)) < 0.72:
            continue
        if np.mean(sides) < np.mean(stroke) + 8:
            continue
        if (gray[y + 2:bottom - 2, x - 2:x + 3] < 190).mean() > 0.05:
            continue
        yield x, y, bottom


def find_code_blocks(gray):
    """Return exclusive input rectangles in reading order, or the entire crop."""
    height, width = gray.shape
    if height < 17 or width < 24:
        return [(0, 0, width, height)]
    blocks = []
    for x, top, bottom in _separators(gray):
        if any(abs(left - x) < 9 and abs(top - old_top) < 8 for left, old_top, _, _ in blocks):
            continue
        left = x + 3
        top += 3
        bottom -= 3
        patch = gray[top:bottom, left:]
        outside = np.flatnonzero((patch >= 253).mean(axis=0) > 0.92)
        right = left + int(outside[0]) if len(outside) else width
        if right - left < 24 or np.count_nonzero(patch[:, :right - left] < 160) < 6:
            continue
        blocks.append((left, top, right, bottom))
    # A separate output image may include a clipped trace of another input
    # strip. Ignore fragment dividers fully contained in a larger cell.
    blocks = [
        box for box in blocks
        if not any(
            left < box[0] < right and top < box[1] and box[3] <= bottom + 4
            for left, top, right, bottom in blocks
        )
    ]
    if not blocks:
        return [(0, 0, width, height)]
    ordered = []
    while blocks:
        first = min(blocks, key=lambda b: b[1])
        row = [
            box for box in blocks
            if box[1] - first[1] < 0.4 * min(box[3] - box[1], first[3] - first[1])
        ]
        ordered.extend(sorted(row))
        blocks = [b for b in blocks if b not in row]
    return ordered


def code_block_pixels(gray, box):
    """Mask output panes that overlap part of the right edge of an input."""
    left, top, right, bottom = box
    block = gray[top:bottom, left:right]
    if block.shape == gray.shape or block.shape[1] < 2:
        return block
    # Clip at a sustained transition from light gray to page white. A median
    # over adjacent rows rejects single-pixel JPEG halos around punctuation.
    white = block >= 253
    through = white[:, :-1] & white[:, 1:]
    edges = np.where(through.any(axis=1), through.argmax(axis=1), block.shape[1])
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(edges, 3, mode="edge"), 7)
    ends = np.median(windows, axis=1).astype(int)
    # Some output panels include the bottom edge of a previous input.
    # Follow a full-width gray rule up to the first clean scan line, so
    # detached stroke fragments above the output do not enter the text.
    for y in np.flatnonzero(np.diff(ends) < -20) + 1:
        x = ends[y]
        above = block[:y, x:]
        rule = above[-6:]
        if not np.any(np.mean((rule >= 190) & (rule < 240), axis=1) > 0.90):
            continue
        blank = np.flatnonzero(np.all(above[:-4] >= 244, axis=1))
        if len(blank) and y - blank[-1] < 0.15 * above.shape[1]:
            ends[blank[-1] + 1:y] = x
    cleaned = block.copy()
    for y in np.flatnonzero(ends < block.shape[1]):
        cleaned[y, max(0, ends[y] - 1):] = 247
    return cleaned

"""Generate a visual strip of cleaned grid cells for review."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TILE = 96
LABEL_HEIGHT = 26


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def make_strip(cells, results=None):
    """Render cleaned bright-ink cells with optional prediction labels."""
    width = len(cells) * (TILE + 8) + 8
    height = TILE + LABEL_HEIGHT + 16
    sheet = Image.new("RGB", (width, height), (245, 245, 245))
    draw = ImageDraw.Draw(sheet)
    font = _font(18)
    for index, cell in enumerate(cells):
        peak = float(cell.max()) if cell.size else 0.0
        pixels = np.zeros((2, 2), dtype=np.uint8) if peak <= 0 else (cell / peak * 255).clip(0, 255).astype(np.uint8)
        tile = Image.fromarray(pixels).resize((TILE, TILE), Image.Resampling.BILINEAR).convert("RGB")
        x = 8 + index * (TILE + 8)
        sheet.paste(tile, (x, 8))
        label = f"{index + 1}"
        color = (60, 60, 60)
        if results is not None:
            result = results[index]
            label = f"{result['char']} {result['score']:.2f}"
            color = (200, 30, 30) if result["suspicious"] else (30, 120, 60)
        draw.text((x + TILE / 2, 8 + TILE + 4), label, fill=color, font=font, anchor="mt")
    return sheet

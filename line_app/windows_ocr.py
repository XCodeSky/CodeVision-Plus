"""Optional offline paragraph recognition with installed Windows OCR languages."""

from itertools import groupby
import json
import os
from pathlib import Path
import re
import struct
import subprocess

from PIL import Image, ImageOps


# The process runs a fixed command. Only dimensions and Gray8 pixels cross stdin.
# Windows PowerShell 5.1 exposes the Windows Runtime projection used below.
_OCR = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$stream = [IO.BinaryReader]::new([Console]::OpenStandardInput())
$width = $stream.ReadInt32()
$height = $stream.ReadInt32()
$bytes = $stream.ReadBytes($width * $height)
$buffer = [Runtime.InteropServices.WindowsRuntime.WindowsRuntimeBufferExtensions]::AsBuffer($bytes)
$format = [Windows.Graphics.Imaging.BitmapPixelFormat, Windows.Graphics.Imaging, ContentType=WindowsRuntime]::Gray8
$bitmap = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime]::CreateCopyFromBuffer($buffer, $format, $width, $height)
$engineType = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$resultType = [Windows.Media.Ocr.OcrResult, Windows.Foundation, ContentType=WindowsRuntime]
$task = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Length -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
}
$wait = $task.MakeGenericMethod($resultType)
$languages = $engineType::AvailableRecognizerLanguages
$results = foreach ($prefix in 'en-', 'zh-') {
    $language = $languages | Where-Object { $_.LanguageTag.StartsWith($prefix) } | Select-Object -First 1
    if ($null -eq $language) { continue }
    $engine = $engineType::TryCreateFromLanguage($language)
    if ($null -eq $engine) { continue }
    $ocr = $wait.Invoke($null, @($engine.RecognizeAsync($bitmap))).GetAwaiter().GetResult()
    $n = 0
    $words = foreach ($line in $ocr.Lines) {
        $n++
        foreach ($word in $line.Words) {
            $r = $word.BoundingRect
            @{text=$word.Text; line=$n; x=$r.X; y=$r.Y; width=$r.Width; height=$r.Height}
        }
    }
    @{language=$language.LanguageTag; words=@($words)}
}
[Console]::Write((ConvertTo-Json -InputObject @($results) -Compress -Depth 4))
"""

_HAN = re.compile(r"[\u3400-\u9fff]{2}")
_CJK = re.compile(r"[\u3000-\u303f\u3400-\u9fff\uff01-\uff65]")
_PAD = 8


def _read_languages(image):
    powershell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / (
        "System32/WindowsPowerShell/v1.0/powershell.exe"
    )
    data = struct.pack("<ii", *image.size) + image.tobytes()
    try:
        process = subprocess.run(
            [str(powershell), "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", _OCR],
            input=data, capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW,
            timeout=15, check=True,
        )
        results = json.loads(process.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise ValueError("Windows text recognition is unavailable.") from exc
    if not results:
        raise ValueError("No English or Chinese Windows OCR language is installed.")
    return {entry["language"]: entry["words"] for entry in results}


def _rows(words):
    return [list(group) for _, group in groupby(words, key=lambda w: w["line"])]


def _overlap(a, b):
    # Match the two engines' rows by position, not by row index. The English
    # engine may skip entire Chinese lines or return just their Latin words.
    def bounds(row):
        return min(w["y"] for w in row), max(w["y"] + w["height"] for w in row)
    top, bottom = bounds(a)
    other_top, other_bottom = bounds(b)
    return min(bottom, other_bottom) - max(top, other_top) > .5 * min(
        bottom - top, other_bottom - other_top
    )


def _select_rows(results):
    rows = [(tag, _rows(words)) for tag, words in results.items() if words]
    if not rows:
        raise ValueError("No text was detected in this image.")
    if len(rows) == 1:
        return rows[0]
    english, chinese = sorted(rows)
    han_rows = [
        row for row in chinese[1]
        if _HAN.search("".join(w["text"] for w in row))
        or not any(_overlap(row, en) for en in english[1])
    ]
    if not han_rows:
        return english
    latin_rows = [row for row in english[1] if not any(_overlap(row, zh) for zh in han_rows)]
    ordered = sorted(han_rows + latin_rows, key=lambda row: min(w["y"] for w in row))
    return (chinese[0] if not latin_rows else "mixed"), ordered


def _line_text(words):
    # Windows returns most Han characters as separate words.
    pieces = [words[0]["text"]]
    for prev, word in zip(words, words[1:]):
        left, right = prev["text"][-1], word["text"][0]
        gap = word["x"] - prev["x"] - prev["width"]
        left_cjk, right_cjk = bool(_CJK.match(left)), bool(_CJK.match(right))
        mixed_space = left_cjk != right_cjk and gap > .24 * max(prev["height"], word["height"])
        if mixed_space or not (left_cjk or right_cjk):
            pieces.append(" ")
        pieces.append(word["text"])
    return "".join(pieces)


def recognize_system(image):
    """Read English and Chinese paragraphs. Return word boxes in source pixels."""
    if os.name != "nt":
        raise ValueError("System text recognition requires Windows.")
    if not isinstance(image, Image.Image) or not all(image.size):
        raise ValueError("Use a nonempty screenshot.")
    gray = image.convert("L")
    low, high = gray.getextrema()
    if high - low < 12:
        raise ValueError("No visible text in this image.")
    # Enlarge small web text while limiting peak memory on high-DPI displays.
    factor = min(2, 4096 / max(gray.size), (9000000 / (gray.width * gray.height)) ** .5)
    target = tuple(max(1, round(side * factor)) for side in gray.size)
    scaled = gray.resize(target, Image.Resampling.BICUBIC)
    background = scaled.resize((1, 1), Image.Resampling.BOX).getpixel((0, 0))
    if background < 128:
        scaled = ImageOps.invert(scaled)
        background = 255 - background
    results = _read_languages(ImageOps.expand(scaled, border=_PAD, fill=background))
    language, rows = _select_rows(results)
    words, lines = [], []
    for n, row in enumerate(rows, start=1):
        lines.append(_line_text(row))
        for word in row:
            x = min(gray.width - 1, max(0, round((word["x"] - _PAD) / factor)))
            y = min(gray.height - 1, max(0, round((word["y"] - _PAD) / factor)))
            width = min(gray.width - x, max(1, round(word["width"] / factor)))
            height = min(gray.height - y, max(1, round(word["height"] / factor)))
            words.append(dict(text=word["text"], line=n, x=x, y=y, width=width, height=height))
    return {"mode": "text", "language": language, "text": "\n".join(lines), "words": words}

"""English and Chinese interface text for the desktop application."""

import re

from .config import HISTORY_PATH
from .splitting import BlankCellError, GridShapeError, ImageLoadError

LANGUAGES = {"en": "English", "zh": "简体中文"}
LANGUAGE_FILE = HISTORY_PATH.parent / "ui_language.txt"
MODE_IDS = ("grid", "handwritten", "printed", "code")

MESSAGES = {
    "title": ("CodeVision Plus · Text recognition", "CodeVision Plus · 文字识别"),
    "open": ("Open image…", "打开图片…"),
    "open_code": ("Open image or PDF…", "打开图片或 PDF…"),
    "capture": ("Capture", "截图"),
    "paste": ("Paste", "粘贴"),
    "language": ("Language", "语言"),
    "mode": ("Mode", "识别模式"),
    "grid": ("Grid handwriting", "分格手写"),
    "handwritten": ("Free handwriting", "无格手写"),
    "printed": ("Printed text", "电脑字体"),
    "code": ("Code screenshot", "代码截图"),
    "cells": ("Cells", "格数"),
    "recognize": ("Recognize and save", "识别并记录"),
    "result": ("Result", "识别结果"),
    "result_count": ("Result  ·  {n} characters", "识别结果  ·  {n} 个字符"),
    "result_one": ("Result  ·  1 character", "识别结果  ·  1 个字符"),
    "copy": ("Copy result   Ctrl+Shift+C", "复制结果   Ctrl+Shift+C"),
    "copied": ("Result copied to the clipboard.", "识别结果已复制到剪贴板。"),
    "copy_failed": ("Cannot access the clipboard. Try again.", "无法访问剪贴板，请重试。"),
    "history": ("Recent results  ·  Last 10", "最近 10 条记录（新 → 旧）"),
    "time": ("Time", "时间"),
    "image": ("File", "文件"),
    "count": ("Chars", "字符数"),
    "scores": ("Character scores", "逐字符得分"),
    "hint": ("Drop an image here, open a file, capture the screen or paste with Ctrl+V.",
             "将图片拖到这里，或打开文件、截图、按 Ctrl+V 粘贴。"),
    "capture_hint": ("Drag to capture. Include the outer border for grids. Esc to cancel.",
                     "拖动鼠标框出识别区域。分格图片应包含外框。按 Esc 取消。"),
    "loading": ("Loading handwriting model…", "正在加载手写模型……"),
    "ready": ("Handwriting model ready.", "手写模型已就绪。"),
    "model_failed": ("Handwriting unavailable. Printed text and code modes are still available.",
                     "手写模型加载失败。仍可使用电脑字体和代码截图模式。"),
    "model_error": ("Cannot load handwriting model", "无法加载手写模型"),
    "grid_hint": ("Check the number of cells before recognition.", "请确认分格行的格数。"),
    "handwritten_hint": ("Handwriting mode detects lines and individual characters automatically.",
                         "无格手写会自动定位文字行和字符。"),
    "printed_hint": ("Use a screenshot of a single line of printed text.", "请使用单行电脑字体截图。"),
    "code_hint": ("Choose a PDF page or capture monospaced code. Copy preserves indentation.",
                  "打开 PDF 并选择页码，或框选等宽字体的代码块。复制时会保留换行和缩进。"),
    "images": ("PNG / JPEG images", "PNG / JPEG 图片"),
    "images_pdf": ("Images or PDF", "图片或 PDF"),
    "choose_file": ("Choose a file", "选择识别文件"),
    "drop_image": ("Drop a PNG or JPEG image.", "请拖入 PNG 或 JPEG 图片。"),
    "drop_code": ("Drop a PNG, JPEG or PDF file.", "请拖入 PNG、JPEG 或 PDF 文件。"),
    "no_clipboard": ("No image on the clipboard. Try Win+Shift+S, then Ctrl+V.",
                     "剪贴板里没有图片。可以先按 Win+Shift+S 截图，再按 Ctrl+V。"),
    "capture_failed": ("Could not capture the screen. Check screen access and try again.",
                       "无法截取屏幕，请检查屏幕访问权限后重试。"),
    "save_failed": ("Could not save the screenshot. Check write access to the records folder.",
                    "无法保存截图，请检查 records 文件夹的写入权限。"),
    "page_title": ("Choose PDF page", "选择 PDF 页码"),
    "page_prompt": ("Enter a page number from 1 to {count}.", "请输入页码（1–{count}）。"),
    "page": ("{name} (page {number})", "{name}（第 {number} 页）"),
    "ok": ("OK", "确定"),
    "cancel": ("Cancel", "取消"),
    "use_code": ("Switch to Code screenshot mode to open PDFs.", "请切换到代码截图模式后打开 PDF。"),
    "open_failed": ("Cannot open file", "无法打开文件"),
    "loaded": ("Loaded {source}. Select Recognize and save.", "已载入 {source}。点击“识别并记录”。"),
    "loaded_grid": ("Loaded {source}. Check the cell count, then select Recognize and save.",
                    "已载入 {source}。确认格数后点击“识别并记录”。"),
    "no_image": ("No image loaded", "还没有图片"),
    "invalid_count": ("Invalid cell count", "格数不对"),
    "valid_count": ("Enter a whole number from {minimum} to {maximum}.", "格数应为 {minimum} 到 {maximum} 之间的整数。"),
    "recognition_error": ("Cannot recognize text", "无法识别"),
    "font": ("Matched font: {family}", "匹配字体：{family}"),
    "more": (" (+{n} more)", "（另有 {n} 处）"),
    "review": ("Check these characters: {details}", "请复核字符：{details}"),
    "review_grid": ("Check these cells: {details}", "请对照原图复核格子：{details}"),
    "cell": ("Cell {number}", "第 {number} 格"),
    "cropped": ("Removed margins outside the grid.", "已自动裁去图片外框以外的空白。"),
    "saved": ("Recognized {source}. Saved to {file}.", "{source} 识别完成，已记录到 {file}。"),
    "history_write_error": ("The result is ready, but the history file could not be written.",
                            "识别已完成，但无法写入历史记录。"),
    "history_read_error": ("Cannot read the history file.", "无法读取历史记录。"),
    "language_error": ("Language changed for this session. Could not save the preference.",
                       "已切换语言，但无法保存偏好。此次设置仅在当前会话生效。"),
}


def read_language():
    try:
        value = LANGUAGE_FILE.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return "en"
    return value if value in LANGUAGES else "en"


def save_language(language):
    if language not in LANGUAGES:
        raise ValueError("Unsupported language")
    LANGUAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
    LANGUAGE_FILE.write_text(language, encoding="utf-8")


def translate(language, key, **values):
    return MESSAGES[key][language == "zh"].format(**values)


def history_source(language, name):
    """Localize stored PDF page suffixes without modifying history or filenames."""
    match = re.fullmatch(r"(.+\.pdf)(?: \(page (\d+)\)|（第 (\d+) 页）)", name, re.I)
    if not match:
        return name
    return translate(language, "page", name=match[1], number=match[2] or match[3])


# Keep library and CLI exceptions unchanged. Only translate them at the GUI boundary.
ERRORS = {
    "未找到带行号": ("No numbered input cells found. Crop the code and open it as an image.",
                "未找到带行号的代码输入区。可截取代码正文，再用代码截图模式识别。"),
    "PDF 支持": ("Install pypdfium2 from requirements.txt to open PDF files.", "请按 requirements.txt 安装 pypdfium2。"),
    "PDF 没有": ("This PDF contains no pages.", "PDF 没有可读取的页面。"),
    "PDF 页面尺寸": ("Invalid PDF page size.", "PDF 页面尺寸无效。"),
    "无法读取 PDF": ("Cannot read this PDF. Check for damage or password protection.", "无法读取 PDF，请检查文件是否损坏或受密码保护。"),
    "Cannot load the code": ("Check models/code_character_classifier.keras.", "请检查 models/code_character_classifier.keras 文件。"),
    "The code is too small": ("Code is too small to read. Try a higher resolution.", "代码字号过小，请使用更高分辨率的截图。"),
    "No visible code": ("No visible code in this image.", "图片里没有可见代码。"),
    "No readable": ("No readable code. Try a clearer screenshot.", "未找到可识别代码，请使用更清晰的截图。"),
    "No visible handwrit": ("No handwriting found. Check the contrast and crop.", "未检测到手写字符，请检查对比度和裁剪区域。"),
    "No visible characters": ("No visible characters in this image.", "图片中没有可见字符。"),
    "Use an image cropped": ("Crop to a single horizontal line.", "请裁剪到单行水平文字。"),
    "找不到支持的电脑字体": ("No supported fonts are installed.", "找不到支持的电脑字体。"),
    "没有检测到可识别的字符": ("No readable characters found.", "没有检测到可识别的字符。"),
    "Could not load the punctuation": ("Check models/line_punctuation_prototypes.npz.", "请检查 models/line_punctuation_prototypes.npz 文件。"),
    "The punctuation": ("The punctuation model is incompatible.", "标点模型版本不匹配。"),
}


def error_text(language, error):
    """Return a message in the interface language for expected recognition errors."""
    zh = language == "zh"
    detail = str(error)
    if isinstance(error, BlankCellError):
        positions = (("、" if zh else ", ").join(map(str, error.positions)))
        return detail if zh else f"Fill in the blank cells and retry. Empty positions: {positions}."
    if isinstance(error, GridShapeError):
        if zh:
            return detail
        if "高度" in detail:
            return "The image must be at least 24 pixels high."
        return "Check the number of square cells or crop along the outer border of the grid."
    if isinstance(error, FileNotFoundError) or detail.startswith("找不到文件"):
        return "找不到文件，请重新打开。" if zh else "File not found. Reopen the file."
    if isinstance(error, ImageLoadError):
        return detail if zh else "Choose a valid PNG or JPEG image."
    if isinstance(error, PermissionError):
        return "无法访问文件，请检查权限。" if zh else "Access denied. Check file permissions."
    if isinstance(error, OSError):
        return "文件无法读取或已损坏。" if zh else "The file is unreadable or damaged."
    for prefix, texts in ERRORS.items():
        if detail.startswith(prefix):
            return texts[zh]
    return ("请检查输入文件、模型与依赖。" if zh else "Check the input file, model files and installed dependencies.")

"""The fixed 67-class order shared by training and inference."""

import json
import string
from pathlib import Path

from .config import INPUT_SIZE

DIGITS = string.digits
UPPERCASE = string.ascii_uppercase
LOWERCASE = string.ascii_lowercase
SYMBOLS = "+-/#%"
CHARACTERS = DIGITS + UPPERCASE + LOWERCASE + SYMBOLS

GROUPS = {
    "数字": range(0, 10),
    "大写": range(10, 36),
    "小写": range(36, 62),
    "符号": range(62, 67),
}

CONFUSABLE_SETS = ["0Oo", "1Il", "Cc", "Ss", "Vv", "Ww", "Xx", "Zz", "Uu", "Kk", "Pp", "Yy", "Mm", "2Zz", "5Ss", "9gq"]


class LabelFileError(Exception):
    """Raised when the label file cannot be read or does not match the model."""


def char_group(char):
    index = CHARACTERS.index(char)
    for name, numbers in GROUPS.items():
        if index in numbers:
            return name
    raise ValueError(f"不支持的字符：{char!r}")


def save_labels(path):
    contents = {
        "image_size": INPUT_SIZE,
        "characters": list(CHARACTERS),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(contents, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_labels(path, expected_classes=None):
    """Load and verify the exact class order used by the grid model."""
    path = Path(path)
    hint = "请从仓库重新下载 models 目录下的分格模型和标签文件。"
    if not path.is_file():
        raise LabelFileError(f"找不到标签表：{path}\n{hint}")
    try:
        contents = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LabelFileError(f"标签表无法读取：{path}（{exc}）\n{hint}") from exc

    characters = contents.get("characters") if isinstance(contents, dict) else None
    if characters != list(CHARACTERS):
        raise LabelFileError(f"标签表的字符顺序和程序不一致：{path}\n{hint}")
    if contents.get("image_size") != INPUT_SIZE:
        raise LabelFileError(f"标签表记录的输入尺寸不是 {INPUT_SIZE}：{path}\n{hint}")
    if expected_classes is not None and expected_classes != len(characters):
        raise LabelFileError(
            f"模型输出 {expected_classes} 类，标签表有 {len(characters)} 类，两者不是同一版。\n{hint}"
        )
    return characters

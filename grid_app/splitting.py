"""切格与单格预处理。
将单行分格手写图片（2~8 格）依次解码校验、等分切格、去阴影擦线、判空并整格缩放，
输出可供 CNN 直接预测的 (N, 32, 32, 1) 张量。

对外接口：
    prepare_grid_file(path, cells) -> dict
        返回字典包含：
            "inputs"       : 形状为 (N, 32, 32, 1) 的 float32 数组，范围 [0, 1]，黑底亮笔画
            "cells"        : 每格清理后的大图列表（用于预览）
            "auto_cropped" : 布尔值，表示是否触发了自动找外框裁剪
            "image"        : 实际用于切格的整行灰度图数组

自定义异常（供主程序分类提示，防止程序崩溃）：
    ImageLoadError : 图片不存在、格式不支持或文件损坏
    GridShapeError : 格数不在 2~8 之间，或宽高比与格数不符
    BlankCellError : 检测到空白格，.positions 属性记录空白格编号（从 1 开始）
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import (
    ASPECT_TOLERANCE,
    EDGE_BAND_RATIO,
    FAINT_RATIO,
    INPUT_SIZE,
    INSET_RATIO,
    MAX_CELLS,
    MIN_CELLS,
    MIN_CONTRAST,
    MIN_INK_RATIO,
    RELATIVE_BLANK,
)

# 允许的文件后缀与 Pillow 校验出的真实格式（防止把其他文件改名冒充图片）
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
ALLOWED_FORMATS = {"PNG", "JPEG"}


# ===========================================================================
# 1. 自定义异常
# ===========================================================================
class ImageLoadError(Exception):
    """图片文件缺失、格式不支持或文件损坏时抛出。"""


class GridShapeError(Exception):
    """格数不在 2~8 范围内，或图片宽高比与格数不匹配时抛出。"""


class BlankCellError(Exception):
    """检测到有格子未写字时抛出，携带具体空白格编号与格图供提示和调试。"""

    def __init__(self, positions, cells=None):
        self.positions = positions  # 空白格编号列表（从 1 开始，如 [2, 4]）
        self.cells = cells          # 每格清理后的数组列表，供调试工具画图
        pos_txt = "、".join(str(p) for p in positions)
        super().__init__(f"第 {pos_txt} 格为空，请补写后重试。")


# ===========================================================================
# 2. 输入校验与图片解码
# ===========================================================================
def check_cell_count(cells):
    """检查用户输入的格数是否为 2~8 之间的整数，非法时抛出 GridShapeError。"""
    try:
        cells = int(cells)
    except (TypeError, ValueError):
        raise GridShapeError(f"格数必须是 {MIN_CELLS} 到 {MAX_CELLS} 之间的整数")
    if not (MIN_CELLS <= cells <= MAX_CELLS):
        raise GridShapeError(f"格数必须是 {MIN_CELLS} 到 {MAX_CELLS} 之间的整数")
    return cells


def check_shape(width, height, cells):
    """检查图片清晰度与宽高比：N 个正方形格连成一行，宽 ÷ 高应约等于 N（允许 ±10% 误差）。"""
    if height < 24:
        raise GridShapeError("图片高度太小了")
    rate = width / height
    if abs(rate / cells - 1) > ASPECT_TOLERANCE:
        raise GridShapeError(f"实际宽高比 {rate:.2f} 和 {cells} 格不符，请检查格数或重新沿外框裁剪")


def load_image(path):
    """安全读取 PNG/JPEG 图片：核验真实格式、强制解码、按 EXIF 转正、透明铺白底并转灰度图。"""
    path = Path(path)
    if not path.is_file():
        raise ImageLoadError(f"找不到文件：{path}")
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ImageLoadError(f"不支持的文件后缀 {path.suffix}，请使用 PNG 或 JPG 图片。")
    try:
        with Image.open(path) as img:
            # 核对文件真实格式，防止仅靠改后缀绕过检查
            if img.format not in ALLOWED_FORMATS:
                raise ImageLoadError(f"文件实际格式为 {img.format}，请确认它是有效的 PNG 或 JPEG 图片。")
            img.load()                           # 强制完整解码像素，损坏文件会在此报错
            img = ImageOps.exif_transpose(img)   # 根据手机拍摄方向标签自动转正
            # 若图片带透明通道，先铺纯白底再合成，避免透明区转灰度后变黑
            if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
                rgba = img.convert("RGBA")
                white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                img = Image.alpha_composite(white_bg, rgba)
            return img.convert("L")
    except ImageLoadError:
        raise
    except (OSError, UnidentifiedImageError, ValueError, Image.DecompressionBombError) as exc:
        raise ImageLoadError(f"图片无法读取或已损坏：{path.name}") from exc


# ===========================================================================
# 3. 几何等分切格（天然保证从左到右顺序）
# ===========================================================================
def cut_cells(arr, cells):
    """将整行灰度图从左到右等分成 cells 格，每格四边各裁掉 6%（INSET_RATIO）以去除黑框格线。"""
    height, width = arr.shape
    inset_y = round(height * INSET_RATIO)
    result = []
    for i in range(cells):
        left = width * i / cells
        right = width * (i + 1) / cells
        inset_x = round((right - left) * INSET_RATIO)
        x1 = round(left) + inset_x
        x2 = round(right) - inset_x
        cell = arr[inset_y: height - inset_y, x1: x2]
        result.append(cell)
    return result


# ===========================================================================
# 4. 底层图像处理辅助函数
# ===========================================================================
def longest_runs(mask):
    """计算二维布尔数组每一行中最长连续 True 的长度，返回一维 int32 数组。
    用于识别横穿格子的直线；将数组转置（mask.T）后可直接复用检测竖直线。
    """
    result = []
    for row in mask:
        best = 0
        current = 0
        for pixel in row:
            if pixel:
                current += 1
                if current > best:
                    best = current
            else:
                current = 0
        result.append(best)
    return np.array(result, dtype=np.int32)


def to_bright_strokes(gray):
    """将白纸黑字统一转为“黑底、亮笔画”的 float32 数组（0~255）。
    取图片四条边的中位数估计底色（中位数不易受边上少量笔画干扰）；若底色 > 127 则反相并减去底色。
    """
    arr = np.asarray(gray, dtype=np.float32)
    border_pixels = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    mid = float(np.median(border_pixels))
    if mid > 127:
        arr = 255.0 - arr
        mid = 255.0 - mid
    return np.clip(arr - mid, 0, 255)


def _robust_peak(arr):
    """取全格第 k 亮的像素值作为笔画亮度基准（前 0.1%，最少取第 6 亮）。
    不直接取全局最大值，防止 1~2 个极端亮噪点把归一化基准拉偏。
    """
    flat = arr.ravel()
    if flat.size == 0:
        return 0.0
    k = min(flat.size, max(6, round(flat.size * 0.001)))
    return float(np.partition(flat, -k)[-k])


def _shift_sum(arr):
    """计算每个像素 3×3 邻域（含自身与周围 8 个邻居）之和，用于后续识别孤立单点噪点。"""
    padded = np.pad(arr, 1)
    height, width = arr.shape
    total = np.zeros_like(arr)
    for i in range(3):
        for j in range(3):
            total = total + padded[i: i + height, j: j + width]
    return total


def _sliding_min(arr, size):
    """快速可分离二维滑动最小值（先竖直方向扫描，再水平方向扫描）。
    在黑底亮笔画图上，大窗口（格宽 1/4）内的最小值可代表局部背景阴影亮度，减掉后即可去除光照不均。
    """
    half = max(1, size // 2)
    v = arr.copy()
    for s in range(1, half + 1):
        np.minimum(v[s:], arr[:-s], out=v[s:])
        np.minimum(v[:-s], arr[s:], out=v[:-s])
    res = v.copy()
    for s in range(1, half + 1):
        np.minimum(res[:, s:], v[:, :-s], out=res[:, s:])
        np.minimum(res[:, :-s], v[:, s:], out=res[:, :-s])
    return res


# ===========================================================================
# 5. 精准擦线与单格精洗（保护减号、竖笔画与 i/j 的点）
# ===========================================================================
def remove_long_lines(strokes):
    """擦除残留的粗格线，同时保护中间的减号 '-' 和竖笔画 '1/I/l'。
    规则：
      - 上下边缘 15% 区域内：连续长度 ≥ 70% 格宽的横线直接擦除
      - 格子中间区域：仅当连续长度 ≥ 95% 格宽（几乎贯通整格）才擦除，避免误伤减号 '-'
      - 竖线：只在左右边缘 15% 区域内擦除 ≥ 70% 格高的线，绝不触碰中间的 1/I/l
    """
    strokes = strokes.copy()
    peak = _robust_peak(strokes)
    if peak < MIN_CONTRAST:
        return strokes
    ink = strokes > 0.35 * peak
    height, width = ink.shape
    band_rows = max(1, round(height * EDGE_BAND_RATIO))
    band_cols = max(1, round(width * EDGE_BAND_RATIO))

    row_runs = longest_runs(ink)
    near_edge = np.zeros(height, dtype=bool)
    near_edge[:band_rows] = True
    near_edge[height - band_rows:] = True
    long_rows = np.where(near_edge, row_runs >= 0.7 * width, row_runs >= 0.95 * width)
    strokes[long_rows, :] = 0

    col_runs = longest_runs(ink.T)
    long_cols = col_runs >= 0.7 * height
    long_cols[band_cols: width - band_cols] = False  # 保护中间区域的竖笔画
    strokes[:, long_cols] = 0
    return strokes


def remove_guide_lines(strokes):
    """擦除印得偏深的虚线四线三格引导线，且不切断穿过引导线的竖笔画。
    关键保护：只清零“正上方和正下方 ±5% 高度处都没有笔画”的像素（ink[row] & ~above & ~below），
    字的竖笔画穿过引导线的位置上下有墨水，会被完整保留下来。
    """
    strokes = strokes.copy()
    peak = _robust_peak(strokes)
    if peak < MIN_CONTRAST:
        return strokes
    ink = strokes > FAINT_RATIO * peak
    height, width = ink.shape
    reach = max(3, round(height * 0.05))
    coverage = ink.mean(axis=1)
    for row in np.flatnonzero(coverage >= 0.35):
        cols = np.flatnonzero(ink[row])
        # 只有几乎从最左（≤10%）横跨到最右（≥90%）的行才视为引导线，避免误伤字的横画
        if cols[0] > 0.1 * width or cols[-1] < 0.9 * width:
            continue
        above = ink[max(0, row - reach)]
        below = ink[min(height - 1, row + reach)]
        thin = ink[row] & ~above & ~below
        strokes[row, thin] = 0
    return strokes


def clean_cell(crop):
    """单格 5 步精洗流水线：反相 -> 去局部阴影 -> 擦残留格线 -> 擦深引导线 -> 去淡色与孤立噪点。"""
    strokes = to_bright_strokes(crop)                                      # 1. 白纸黑字反相为黑底亮字
    window = max(3, round(min(strokes.shape) * 0.25))
    strokes = np.clip(strokes - _sliding_min(strokes, window), 0, None)    # 2. 减去局部背景消除阴影
    strokes = remove_long_lines(strokes)                                   # 3. 擦除残留黑格线
    strokes = remove_guide_lines(strokes)                                  # 4. 擦除偏深的虚线引导线
    peak = _robust_peak(strokes)
    if peak > 0:
        strokes[strokes < FAINT_RATIO * peak] = 0                          # 5a. 滤除淡灰引导线与纸纹
        ink = (strokes > 0).astype(np.float32)
        # 5b. 仅删 8 邻域不足 2 个笔画像素的孤立噪点；i/j 的点由多个像素连成团块，会完好保留
        lonely = (ink > 0) & (_shift_sum(ink) - ink < 2)
        strokes[lonely] = 0
    return strokes.astype(np.float32)


# ===========================================================================
# 6. 空格检测、整格缩放与整行拼装
# ===========================================================================
def cell_is_blank(clean):
    """单格绝对判空：最亮像素对比度不足（<40）或有效墨水占比过低（<0.15%）即判为空格。"""
    peak = float(clean.max()) if clean.size else 0.0
    if peak < MIN_CONTRAST:
        return True
    ink_ratio = np.count_nonzero(clean > 0.5 * peak) / clean.size
    return ink_ratio < MIN_INK_RATIO


def to_model_input(clean):
    """将整格图像（不裁字放大）缩放到 32×32 并归一化到 [0, 1]。
    v2 核心设计：整格缩放保留字符在四线三格中的相对大小和上下位置，用来区分 C/c、O/o、S/s。
    """
    peak = float(clean.max()) if clean.size else 0.0
    if peak <= 0:
        return np.zeros((INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
    scaled = clean / peak * 255.0
    clamped = np.clip(scaled, 0, 255)
    pixels = clamped.astype(np.uint8)
    # 使用 BOX 区域平均缩小，避免产生锯齿和细笔画断层
    small = Image.fromarray(pixels).resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BOX)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    top = float(arr.max())
    if top > 0:
        arr = arr / top  # 细笔画缩小后会变暗，重新把最亮处拉伸回 1.0
    return arr


def prepare_cells(arr, cells):
    """对裁好的整行图执行切格、清理、判空和缩放，返回 (inputs (N, 32, 32, 1), cleaned)。
    除单格绝对判空外，还与同一行最浓的格子比较（低于 30% 判空），防止深色引导线被误认成字符。
    """
    crops = cut_cells(arr, cells)
    cleaned = [clean_cell(c) for c in crops]
    strongest = max(float(c.max()) for c in cleaned)
    inputs = []
    blank = []
    for pos, clean in enumerate(cleaned, start=1):
        if cell_is_blank(clean) or clean.max() < RELATIVE_BLANK * strongest:
            blank.append(pos)
        inputs.append(to_model_input(clean))
    if blank:
        raise BlankCellError(blank, cleaned)
    batch = np.stack(inputs)[..., np.newaxis]
    return batch, cleaned


# ===========================================================================
# 7. 自动找外框补救与对外总入口
# ===========================================================================
def find_frame(arr):
    """在未沿黑框裁好的照片中自动定位模板外框，返回 (left, top, right, bottom)，找不到返回 None。
    思路：寻找较长的上下外框横线和左右外框竖线，同时通过滑动最大值屏蔽照片边上的深色桌面干扰。
    """
    gray = np.asarray(arr, dtype=np.float32)
    raw = 255.0 - gray  # 模板必为白纸黑框，直接反相让黑框变亮
    window = max(9, round(min(raw.shape) * 0.04))
    background = _sliding_min(raw, window)
    strokes = np.clip(raw - background, 0, None)
    peak = _robust_peak(strokes)
    if peak < MIN_CONTRAST:
        return None
    ink = strokes > 0.35 * peak

    # 排除照片边缘露出的深色桌面（反相后形成大片亮区，容易在纸边产生伪长线）
    desk = (background > 0.5 * _robust_peak(raw)).astype(np.float32)
    if desk.any():
        near_desk = -_sliding_min(-desk, window + 2) > 0  # 两次取负实现滑动最大值，向外扩张盖住交界
        ink &= ~near_desk

    height, width = ink.shape
    # 上下各扩张 2 行以容忍轻微拍摄倾斜，查找连续长度 ≥ 图宽 25% 的外框上下边
    tall = ink.copy()
    for shift in (1, 2):
        tall[shift:] |= ink[:-shift]
        tall[:-shift] |= ink[shift:]
    rows = np.flatnonzero(longest_runs(tall) >= 0.25 * width)
    if len(rows) < 2:
        return None
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    if bottom - top < 0.05 * height:
        return None

    # 在上下边之间左右各扩张 2 列，查找连续长度 ≥ 框高 70% 的外框左右边
    band = ink[top:bottom]
    wide = band.copy()
    for shift in (1, 2):
        wide[:, shift:] |= band[:, :-shift]
        wide[:, :-shift] |= band[:, shift:]
    cols = np.flatnonzero(longest_runs(wide.T) >= 0.7 * (bottom - top))
    if len(cols) < 2:
        return None
    left, right = int(cols[0]), int(cols[-1]) + 1
    if right - left < 1.5 * (bottom - top):  # 至少应有两格左右的宽度
        return None
    return left, top, right, bottom


def prepare_grid_file(path, cells):
    """【对外总入口】读图校验 -> 必要时自动找框裁剪 -> 切格清理 -> 整格缩放到 (N, 32, 32, 1)。"""
    cells = check_cell_count(cells)
    gray = load_image(path)
    arr = np.asarray(gray, dtype=np.float32)
    auto_cropped = False
    try:
        check_shape(arr.shape[1], arr.shape[0], cells)  # 注意 NumPy 数组形状为 (高, 宽)
    except GridShapeError as first_error:
        # 比例不符时先尝试自动定位外框裁剪，救不回来再抛出最初的比例错误
        box = find_frame(arr)
        if box is None:
            raise
        left, top, right, bottom = box
        candidate = arr[top:bottom, left:right]
        try:
            check_shape(candidate.shape[1], candidate.shape[0], cells)
        except GridShapeError:
            raise first_error from None
        arr, auto_cropped = candidate, True
    inputs, cleaned = prepare_cells(arr, cells)
    return {"inputs": inputs, "cells": cleaned, "auto_cropped": auto_cropped, "image": arr}

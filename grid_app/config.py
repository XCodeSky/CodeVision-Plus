"""Paths and parameters for fixed-grid recognition."""

from digit_app.config import PROJECT_ROOT, quiet_tensorflow  # noqa: F401

EMNIST_DIR = PROJECT_ROOT / "data" / "emnist_byclass"
GRID_DATA_DIR = PROJECT_ROOT / "data" / "grid_v2"
HASY_FILE = GRID_DATA_DIR / "hasy_symbols_fold1.npz"
UJI_FILE = GRID_DATA_DIR / "uji_pen_grid_32.npz"

MODEL_PATH = PROJECT_ROOT / "models" / "grid_v2_character_classifier.keras"
LABELS_PATH = PROJECT_ROOT / "models" / "grid_v2_character_labels.json"
HISTORY_PATH = PROJECT_ROOT / "records" / "grid_history.csv"
REPORT_DIR = PROJECT_ROOT / "reports" / "grid_v2"

# ---------------------------------------------------------------------------
# 1. 输入硬规格
# ---------------------------------------------------------------------------
INPUT_SIZE = 32   # 每一格最终缩放到 32×32 送入卷积网络
MIN_CELLS = 2     # 单行模板最少格数
MAX_CELLS = 8     # 单行模板最多格数

# ---------------------------------------------------------------------------
# 2. 切格与单格预处理核心参数
# ---------------------------------------------------------------------------
ASPECT_TOLERANCE = 0.10  # 整行图片宽高比（宽 ÷ 高）相对格数 N 允许的最大误差（10%）
INSET_RATIO = 0.06       # 每格四边各向内裁掉 6% 的窄边，去掉黑色外框与格线
EDGE_BAND_RATIO = 0.15   # 仅在格子边缘 15% 范围内寻找残留格线（保护中间笔画）
FAINT_RATIO = 0.30       # 低于最亮笔画 30% 的暗像素视为纸张纹理或淡引导线，清零
MIN_CONTRAST = 40        # 最亮笔画与背景的亮度差小于 40（满 255）则判定为空格
MIN_INK_RATIO = 0.0015   # 有效笔画像素占整格面积不到 0.15% 则判定为空格
RELATIVE_BLANK = 0.30    # 本格最浓笔迹不到同一行最浓那格的 30% 时也判定为空格

# ---------------------------------------------------------------------------
# 3. 四线三格引导线位置（占格高的比例，0 表示顶边，1 表示底边）
#    通过把大小写写在不同高度，帮助模型区分 C/c、O/o、S/s 等同形字符
# ---------------------------------------------------------------------------
#   第 1 线 0.20：大写字母、数字以及 b/d/f/h/k/l 的顶部
#   第 2 线 0.42：a/c/e/m/n/o/r/s/u/v/w/x/z 等小写的顶部
#   第 3 线 0.64：基线（实线），绝大多数字符都落在这条线上
#   第 4 线 0.86：g/j/p/q/y 尾巴向下延伸到的底线
GUIDE_LINES = (0.20, 0.42, 0.64, 0.86)
BASELINE = GUIDE_LINES[2]

LOW_SCORE = 0.60
SMALL_MARGIN = 0.20

SEED = 42

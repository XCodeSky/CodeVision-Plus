"""Load a grid model and classify its cells in a single batch."""

from pathlib import Path

import numpy as np

from .config import INPUT_SIZE, LABELS_PATH, LOW_SCORE, MODEL_PATH, SMALL_MARGIN, quiet_tensorflow
from .labels import LabelFileError, load_labels

quiet_tensorflow()


class ModelFileError(Exception):
    """Raised when the model and label files are missing, invalid, or incompatible."""


def load_grid_model(model_path=MODEL_PATH, labels_path=LABELS_PATH):
    """Return a compatible Keras model and its ordered character labels."""
    model_path = Path(model_path)
    hint = "请从仓库重新下载 models 目录下的分格模型和标签文件。"
    if not model_path.is_file():
        raise ModelFileError(f"找不到分格模型：{model_path}\n{hint}")

    import keras

    try:
        model = keras.models.load_model(model_path, compile=False)
    except Exception as exc:
        raise ModelFileError(f"分格模型无法读取：{model_path}\n原因：{exc}\n{hint}") from exc

    if tuple(model.input_shape[1:]) != (INPUT_SIZE, INPUT_SIZE, 1):
        raise ModelFileError(f"模型输入形状是 {model.input_shape}，不是约定的 (None, 32, 32, 1)。\n{hint}")
    try:
        characters = load_labels(labels_path, expected_classes=model.output_shape[-1])
    except LabelFileError as exc:
        raise ModelFileError(str(exc)) from exc
    return model, characters


def predict_cells(model, characters, inputs):
    """Return each cell's position, prediction, score, top three candidates, and review flag."""
    inputs = np.asarray(inputs, dtype=np.float32)
    if inputs.ndim != 4 or inputs.shape[1:] != (INPUT_SIZE, INPUT_SIZE, 1):
        raise ValueError(f"输入形状应为 (N, 32, 32, 1)，实际为 {inputs.shape}")
    scores = np.asarray(model(inputs, training=False))

    results = []
    for position, row in enumerate(scores, start=1):
        best = np.argsort(row)[::-1][:3]
        candidates = [(characters[k], float(row[k])) for k in best]
        top_score = candidates[0][1]
        second_score = candidates[1][1]
        results.append({
            "position": position,
            "char": candidates[0][0],
            "score": top_score,
            "candidates": candidates,
            # Flag weak predictions and closely scored alternatives for review.
            "suspicious": top_score < LOW_SCORE or top_score - second_score < SMALL_MARGIN,
        })
    return results


def join_text(results):
    return "".join(result["char"] for result in results)

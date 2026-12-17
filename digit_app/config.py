"""Paths and settings for the single-digit application."""

import logging
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "mnist.npz"
MODEL_PATH = PROJECT_ROOT / "models" / "digit_classifier.keras"
CNN_MODEL_PATH = PROJECT_ROOT / "models" / "digit_classifier_cnn.keras"
HISTORY_PATH = PROJECT_ROOT / "records" / "history.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"

IMAGE_SIZE = 28
DIGIT_BOX = 20


def quiet_tensorflow():
    """Set TensorFlow logging defaults before loading the runtime."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")  # Disable oneDNN by default for more consistent CPU results.
    logging.getLogger("tensorflow").setLevel(logging.ERROR)

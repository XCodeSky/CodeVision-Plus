"""CSV storage for grid recognition history."""

import csv
import json
from datetime import datetime
from pathlib import Path

from .config import HISTORY_PATH

FIELDNAMES = ["timestamp", "image_name", "cell_count", "predicted_text", "cell_scores"]
ENCODING = "utf-8-sig"  # Use a UTF-8 BOM so Excel recognizes Unicode filenames.


def make_record(image_path, results, now=None):
    if now is None:
        now = datetime.now().astimezone()
    scores = [round(r["score"], 4) for r in results]
    return {
        "timestamp": now.isoformat(timespec="seconds"),
        "image_name": Path(image_path).name,
        "cell_count": len(results),
        "predicted_text": "".join(r["char"] for r in results),
        "cell_scores": json.dumps(scores),
    }


def append_record(record, path=HISTORY_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    need_header = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding=ENCODING) as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if need_header:
            writer.writeheader()
        row = {}
        for key in FIELDNAMES:
            row[key] = record[key]
        writer.writerow(row)


def read_history(limit=10, path=HISTORY_PATH):
    """Read recent records newest first, skipping malformed rows."""
    path = Path(path)
    if not path.exists():
        return []
    records = []
    with open(path, newline="", encoding=ENCODING) as f:
        for row in csv.DictReader(f):
            try:
                scores = json.loads(row["cell_scores"])
                records.append({
                    "timestamp": row["timestamp"],
                    "image_name": row["image_name"],
                    "cell_count": int(row["cell_count"]),
                    "predicted_text": row["predicted_text"],
                    "cell_scores": [float(s) for s in scores],
                })
            except (KeyError, TypeError, ValueError):
                continue
    records.reverse()
    return records[:limit]

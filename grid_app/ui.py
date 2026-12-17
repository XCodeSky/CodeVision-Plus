"""Input parsing and display formatting for the grid CLI."""

from .config import MAX_CELLS, MIN_CELLS


def clean_path(text):
    text = text.strip()
    if text.startswith("& "):  # PowerShell may prefix a dragged, quoted path with an invocation operator.
        text = text[2:].strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1]
    return text.strip()


def parse_cell_count(text):
    text = text.strip()
    if not text.isdigit():
        return None
    number = int(text)
    if MIN_CELLS <= number <= MAX_CELLS:
        return number
    return None


def format_result_line(result):
    others = " / ".join(f"{char} {score:.2f}" for char, score in result["candidates"][1:])
    line = f"  {result['position']:>2}    {result['char']}    {result['score']:.2f}   {others}"
    if result["suspicious"]:
        line += "    <- 请对照原图复核"
    return line


def suspicious_positions(results):
    return [r["position"] for r in results if r["suspicious"]]


def format_grid_history_line(record):
    scores = " ".join(f"{s:.2f}" for s in record["cell_scores"])
    return f"  {record['timestamp']:<25}  {record['cell_count']:^4}  {record['predicted_text']:<9}  {scores}"

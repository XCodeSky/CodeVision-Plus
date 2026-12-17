"""Recognize handwritten rows, printed text or a code screenshot."""

import argparse
import json
from pathlib import Path

from grid_app.predictor import ModelFileError
from grid_app.splitting import ImageLoadError, load_image

from . import recognize_line


def main():
    parser = argparse.ArgumentParser(prog="python -m line_app", description=__doc__)
    parser.add_argument("image", type=Path, help="PNG, JPEG or a PDF with code blocks")
    parser.add_argument("--mode", choices=("handwritten", "printed", "code"), required=True)
    parser.add_argument("--page", type=int, help="One-based page number for PDF input in code mode")
    parser.add_argument("--font", help="Windows font family for printed mode")
    parser.add_argument("--json", action="store_true", help="Include boxes and alternatives")
    args = parser.parse_args()
    if args.font and args.mode != "printed":
        parser.error("--font requires --mode printed")
    is_pdf = args.image.suffix.lower() == ".pdf"
    if is_pdf and (args.mode != "code" or args.page is None):
        parser.error("PDF input requires --mode code --page N")
    if not is_pdf and args.page is not None:
        parser.error("--page requires a PDF input")
    try:
        if is_pdf:
            from .code import recognize_code
            from .code_pdf import render_code_page

            page, gray = render_code_page(args.image, args.page)
            result = recognize_code(gray, require_blocks=True)
            result["page"] = page
        else:
            result = recognize_line(load_image(args.image), args.mode, font=args.font)
    except (ImageLoadError, ModelFileError, OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else result["text"])


if __name__ == "__main__":
    main()


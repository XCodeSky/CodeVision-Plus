# CodeVision-Plus

CodeVision-Plus reads handwriting, printed text and monospaced code on Windows. The desktop app and command-line tools run locally using the included models.

## Run on Windows

Use Python 3.12 with Tk and the standard Windows fonts. In PowerShell, open the repository directory and run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe grid_gui.py
```

Choose a mode, open an image and select **识别并记录** (Recognize and save). History is local to `records/grid_history.csv`.

| Mode | Example | Expected output |
|---|---|---|
| 分格手写 (grid, enter 5 cells) | `samples/grid.png` | `A-7#9` |
| 无格手写 (handwriting without boxes) | `reports/punctuation/mixed_line_example.png` | `AB.05,AB:97;6Q` |
| 电脑字体 (printed text) | `samples/unboxed/printed_consolas.png` | `Ab07+Q-#/%` |
| 代码截图 (code screenshot) | `samples/unboxed/code.png` | [Multiline Python example](tests/test_code.py) |

## Code screenshots and PDFs

Select **代码截图** (Code screenshot), then **打开图片或 PDF…**. Open a screenshot, paste an image with Ctrl+V or choose a PDF and enter a page number, starting at 1. Select **识别并记录**, then **复制代码** to copy the result.

For PDF pages, the app looks for Jupyter input cells with light gray backgrounds and a divider beside the line numbers. It reads multiple cells in page order, separating them with blank lines and skipping the line numbers and output. For other layouts, crop to the code text and use a PNG or JPEG. Cropped screenshots can use either a light or a dark background.

The code model was trained on rendered monospaced glyphs. It supports printable ASCII and estimates indentation from visible columns. Tabs and spaces look alike in an image, so the result uses spaces. Tight crops, low contrast and small fonts may obscure punctuation. Check the text and whitespace before using it. The app never executes recognized code.

## Command line

```powershell
.\.venv\Scripts\python.exe -m line_app reports/punctuation/mixed_line_example.png --mode handwritten
.\.venv\Scripts\python.exe -m line_app samples/unboxed/printed_consolas.png --mode printed
.\.venv\Scripts\python.exe -m line_app samples/unboxed/code.png --mode code
.\.venv\Scripts\python.exe -m line_app "your-file.pdf" --mode code --page 1
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Add `--json` for character bounds and alternate readings. Grid and printed modes support digits, uppercase and lowercase English letters, and `+ - / # %`. The handwriting mode also accepts periods, commas, colons and semicolons in text. Use approximately horizontal rows. Touching strokes and visually similar characters can still cause errors. Printed mode expects one line and uses installed fonts.

## Code reference

- [Desktop application](grid_gui.py)
- [Handwriting entry point](line_app/handwritten.py) and [page layout](line_app/layout.py)
- [Touching characters](line_app/touching.py) and [punctuation](line_app/punctuation.py)
- [Printed text](line_app/printed.py)
- [Code recognition](line_app/code.py), [notebook layout](line_app/code_blocks.py) and [PDF input](line_app/code_pdf.py)

## Data credits

The project draws on [EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset) (Cohen, Afshar, Tapson and van Schaik, 2017), [HASYv2](https://doi.org/10.5281/zenodo.259444) (Thoma, 2017), UJI pen data and additional handwriting samples.

Prat, F., Castro, M., Llorens, D., Marzal, A. and Vilar, J. (2008). [UJI Pen Characters (Version 2)](https://doi.org/10.24432/C5FG8S). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We rendered pen coordinates into glyphs, built punctuation prototypes and composed the mixed handwriting example.

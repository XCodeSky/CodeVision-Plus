# CodeVision-Plus

Read handwriting, printed labels and code screenshots on Windows. The desktop app also reads notebook cells from PDF pages. The Edge and Chrome extension adds automatic mode selection and English or Chinese paragraph recognition. Both use the same local installation.

[Install](#install-on-windows) · [Desktop](#desktop-app) · [Browser](#browser-extension) · [Command line](#command-line) · [中文说明](#中文说明)

## Install on Windows

Use **64-bit Python 3.12** with Tk on Windows 10 or 11. The trained models are included. Install the Python dependencies once, even if you only want the extension.

1. [Download the full project](https://github.com/XCodeSky/CodeVision-Plus/archive/refs/heads/main.zip) and extract it to a folder you plan to keep. You can also clone the repository with Git.
2. Open PowerShell in the folder containing `grid_gui.py`, `models` and `requirements.txt`.
3. Run these commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If you already use the desktop app, update the files in the same folder and rerun the second command. Keep the environment named `.venv` so both launchers can find it.

## Desktop app

Double-click [Start Plus.cmd](Start%20Plus.cmd) in the extracted folder or run `.\.venv\Scripts\python.exe grid_gui.py`. The interface starts in English. Choose **简体中文** from **Language** to switch. The app remembers your choice.

1. Choose a mode. Open a PNG or JPEG, drag it into the window, press **Ctrl+V** to paste an image, or use **Capture**.
2. Select **Recognize and save**. For **Grid handwriting**, first set **Cells** to the number of boxes in the row.
3. Use **Copy result** or **Ctrl+Shift+C** to copy the full text with indentation and blank lines. **Ctrl+C** copies a selection if there is one, otherwise it copies the full result.

| Mode | Try it with | Expected result |
| --- | --- | --- |
| Grid handwriting | [Grid sample](samples/grid.png) with **Cells** set to **5** | `A-7#9` |
| Free handwriting | [Handwriting sample](reports/punctuation/mixed_line_example.png) | `AB.05,AB:97;6Q` |
| Printed text | [Printed label](samples/unboxed/printed_consolas.png) | `Ab07+Q-#/%` |
| Code screenshot | [Python screenshot](samples/unboxed/code.png) | [Multiline code with indentation](tests/test_code.py) |

Grid mode accepts a row of 2–8 square cells. Printed mode expects one line in a supported Windows font. Both read English letters, digits and `+ - / # %`. Free handwriting also reads periods, commas, colons and semicolons across multiple horizontal lines.

### Code and PDF pages

Choose **Code screenshot → Open image or PDF…** and enter a page number starting at 1 for PDFs. The app reads light-gray Jupyter input cells with a divider beside the line numbers. It skips the numbers and output panes, then separates cells with a blank line.

For other layouts, capture just the monospaced code on a light or dark background. The model reads printable ASCII. It represents visible indentation with spaces. Check punctuation and whitespace before using the result. The app never executes recognized code.

## Browser extension

Complete the [Windows installation](#install-on-windows) first. The desktop window can stay closed. The extension uses the Python environment and models in the project folder.

1. Double-click [`browser/Install.cmd`](browser/Install.cmd) once. This registers the local reader for your Windows account and opens the extension folder.
2. Open `edge://extensions` in Edge or `chrome://extensions` in Chrome. Enable **Developer mode** and choose **Load unpacked**.
3. Select [`browser/extension`](browser/extension), the folder containing `manifest.json`. On a regular web page, use a shortcut below.

| Shortcut | What happens |
| --- | --- |
| **Ctrl+Shift+7** or the toolbar icon | Capture the visible part of the active tab and read it automatically. |
| **Ctrl+Shift+8** | Capture the tab and wait for you to drag over a region in the preview. |
| **Esc** | Cancel the current drag. |
| **Ctrl+Enter** or **Copy text** | Copy the result, including any edits. |

A new tab shows the image and editable text. **Auto-detect** chooses one mode per region. For a page with both code and prose, drag over each part separately. You can choose a mode to retry the same region. **Text** uses the English and Chinese OCR language features available in Windows. The extension starts in English and remembers its own language setting.

If a shortcut is already in use, reassign it at `edge://extensions/shortcuts` or `chrome://extensions/shortcuts`. If you move the project, rerun `browser\Install.cmd` and load the extension from its new folder. Run `browser\Uninstall.cmd` before deleting the project or its environment, then remove the extension in the browser. See the [browser guide](browser/README.md) for troubleshooting and permissions.

## Local data

The desktop app stores recognition history in `records/grid_history.csv` and pasted or captured images in `records/screenshots/`. The extension keeps the capture in the open result tab and saves only its language preference. Browser captures and recognized text are processed locally and stay out of desktop history.

## Command line

Run these examples from the project folder. Replace `your-file.pdf` with your PDF path.

```powershell
.\.venv\Scripts\python.exe -m line_app reports/punctuation/mixed_line_example.png --mode handwritten
.\.venv\Scripts\python.exe -m line_app samples/unboxed/printed_consolas.png --mode printed
.\.venv\Scripts\python.exe -m line_app samples/unboxed/code.png --mode code
.\.venv\Scripts\python.exe -m line_app "your-file.pdf" --mode code --page 1
```

Add `--json` for character positions and alternatives. To run the tests, use `.\.venv\Scripts\python.exe -m unittest discover -s tests`.

## 中文说明

**首次安装**　请在 Windows 10 或 11 上安装带 Tk 的 64 位 Python 3.12。[下载完整项目](https://github.com/XCodeSky/CodeVision-Plus/archive/refs/heads/main.zip)并解压，在包含 `grid_gui.py` 的目录打开 PowerShell，运行[安装步骤](#install-on-windows)中的两条命令。只使用浏览器扩展也需要本地模型和 Python 环境。

**桌面版**　双击 `Start Plus.cmd`，在 **Language** 中选择“简体中文”。选择识别模式，打开、截图或粘贴图片，点击“识别并记录”。按 **Ctrl+Shift+C** 复制完整结果，**Ctrl+C** 优先复制选中文字。识别 PDF 中的代码时，选择“代码截图”，打开文件并输入从 1 开始的页码。

**浏览器扩展**　双击 `browser\Install.cmd`。在 `edge://extensions` 或 `chrome://extensions` 打开开发人员模式，点击“加载解压缩的扩展”，选择包含 `manifest.json` 的 `browser\extension` 文件夹。无需启动桌面窗口。

- **Ctrl+Shift+7** 自动识别当前标签页的可见内容。
- **Ctrl+Shift+8** 先截图再框选，适合代码和正文混排的网页。
- **Ctrl+Enter** 复制编辑后的识别结果。自动匹配有误时，可手动切换模式重试。

两个界面均默认英文，分别记住语言设置。扩展的中英文段落识别依赖 Windows 已安装的 OCR 语言组件。桌面版会在本地保存历史记录和截取、粘贴的图片，扩展不会把结果写入桌面历史记录。[查看扩展安装与排错说明](browser/README.md#中文使用说明)。

## Code reference

- [Desktop app](grid_gui.py) and [interface languages](grid_app/gui_text.py)
- [Browser extension](browser/extension) and [local reader](browser/host.py)
- [Automatic mode selection](line_app/auto.py) and [Windows text recognition](line_app/windows_ocr.py)
- [Handwriting](line_app/handwritten.py), [page layout](line_app/layout.py), [touching strokes](line_app/touching.py) and [punctuation](line_app/punctuation.py)
- [Printed text](line_app/printed.py), [code recognition](line_app/code.py), [notebook layout](line_app/code_blocks.py) and [PDF input](line_app/code_pdf.py)

## Data credits

The project draws on [EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset) (Cohen, Afshar, Tapson and van Schaik, 2017), [HASYv2](https://doi.org/10.5281/zenodo.259444) (Thoma, 2017), UJI pen data and additional handwriting samples.

Prat, F., Castro, M., Llorens, D., Marzal, A. and Vilar, J. (2008). [UJI Pen Characters (Version 2)](https://doi.org/10.24432/C5FG8S). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We rendered pen coordinates into glyphs, built punctuation prototypes and composed the mixed handwriting example.

# CodeVision Plus for Windows

[中文使用说明](#中文使用说明) · [Desktop setup](../README.md#desktop-app)

## Quick start

The desktop app and browser extension share the models in this project. Use Windows 10/11, Python 3.12 and a current version of Microsoft Edge or Google Chrome. The desktop app does not need to be open.

1. On a fresh installation, extract the [full project](https://github.com/XCodeSky/CodeVision-Plus/archive/refs/heads/main.zip) into a folder you plan to keep. Open PowerShell in the directory containing `grid_gui.py`. Skip the following commands if the project's Python environment is already set up.

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. Run `browser\Install.cmd` once. It registers the local reader for the current Windows user and opens the extension folder. If you move the project later, run it again from the new location and load the extension from its new folder.
3. In Edge, visit `edge://extensions`. In Chrome, visit `chrome://extensions`. Enable Developer mode, select **Load unpacked** and choose **browser\extension** (the folder containing `manifest.json`). Keep this folder in place.
4. On a normal web page press **Ctrl+Shift+7** or click the extension icon. A new tab shows the screenshot and editable result. **Ctrl+Shift+8** waits for a selection first. Drag on the preview to read just that region. **Esc** cancels the current drag. Press **Ctrl+Enter** or select **Copy text** to copy the result, including edits and indentation.

Use **中文** or **English** in the header to switch the extension language. English is the default. The extension and desktop app remember their own settings separately. In the desktop app, **Ctrl+Shift+C** or **Copy result** copies the entire recognized text. **Ctrl+C** respects a text selection.

## Recognition

Auto-detect chooses a reader for one image or region. If the result is wrong, select a mode to read the same region again. You can also open, drop or paste a PNG or JPEG into the result tab.

| Mode | Suitable input |
| --- | --- |
| Code | Monospaced ASCII code and light-gray Jupyter cells with a line-number separator. Visible indentation becomes spaces. |
| Text | Printed paragraphs in English or Chinese, depending on the OCR language features installed in Windows. |
| Printed label | One short line of digits, English letters and the supported symbols. |
| Handwriting | Unboxed handwritten letters, numbers and supported punctuation. |
| Grid | One row of 2–8 square boxes, including the border. The count is inferred and can be overridden. |

The shortcut captures the visible tab, excluding the address bar and other windows. It does not stitch scrolling pages. On a mixed page, select one text area at a time. For small print, zoom in on the original page before capturing. Video protection or browser restrictions may block capture. Local file URLs may require the extension's **Allow access to file URLs** setting. The desktop app also opens PDF pages directly.

## Troubleshooting and removal

- If a shortcut is already in use, change the bindings at `edge://extensions/shortcuts` or `chrome://extensions/shortcuts`. The action command reads the visible tab. The second command waits for a region.
- If the engine is missing, check `.venv`, run `Install.cmd` and retry. Keep the manifest key unchanged. Only the matching extension ID is allowed to use this host.
- Before deleting the project or its Python environment, run `browser\Uninstall.cmd`. Remove the unpacked extension from the browser separately. Neither step removes the desktop app or its records.

## Local processing

The extension requests active-tab access, local settings storage and native messaging. It opens a private pipe to the on-demand Python process. It does not run an HTTP server, upload captures, execute recognized text or save images and recognition history to disk. Only the language setting is persisted by the extension. The open result tab holds the screenshot in memory. In selection mode only the chosen region goes to the reader. The connection closes on exit or after one idle minute. Close the result tab to discard the capture.

Installation writes the host manifest in `%LOCALAPPDATA%\CodeVisionPlus` and user-level native messaging registrations for Edge and Chrome. The desktop app saves results to `records/grid_history.csv` and captured or pasted images to `records/screenshots/`.

### Technical references

[Chrome commands](https://developer.chrome.com/docs/extensions/reference/api/commands), [visible tab capture](https://developer.chrome.com/docs/extensions/reference/api/tabs#method-captureVisibleTab), [Chrome native messaging](https://developer.chrome.com/docs/extensions/develop/concepts/native-messaging), [Microsoft Edge native messaging](https://learn.microsoft.com/en-us/microsoft-edge/extensions/developer-guide/native-messaging).

---

## 中文使用说明

首次使用时请解压完整项目，按[文首命令](#quick-start)创建 Python 3.12 环境并安装依赖。已有运行环境可直接双击 `browser\Install.cmd`，无需启动桌面程序。移动项目后，请在新位置重新运行安装脚本并加载新目录中的扩展。

1. 在 Edge 地址栏打开 `edge://extensions`，或在 Chrome 打开 `chrome://extensions`。打开“开发人员模式”，点击“加载解压缩的扩展”，选择包含 `manifest.json` 的 `browser\extension` 文件夹。
2. 按 **Ctrl+Shift+7** 或点击扩展图标，识别当前标签页可见内容。按 **Ctrl+Shift+8** 可以先截图，再拖动鼠标框选要识别的区域。按 Esc 取消正在进行的框选。
3. 在结果页右上角点击 **中文**。识别结果可以直接编辑。按 **Ctrl+Enter** 或点击“复制结果”复制全文。还可以选择其他模式重试，或在左侧截图上重新框选。
4. 如果快捷键冲突，请在 `edge://extensions/shortcuts` 或 `chrome://extensions/shortcuts` 重新绑定。受限制的页面可改用系统截图再粘贴。阅读本地 PDF 时，也可以直接使用桌面版的“代码截图”模式。

自动匹配每次为一个区域选择一种模式。页面同时包含多种内容时建议分别框选。系统中英文识别依赖 Windows 已安装的语言组件，细小汉字或低对比度图像可能出现错字。代码模式适合等宽字体，识别后请检查标点和缩进。

桌面版的 **Ctrl+Shift+C** 会复制完整结果，**Ctrl+C** 优先复制选中文字。桌面版与扩展均默认英文，各自记住语言设置。

扩展只在本机处理图片，不上传截图，也不将浏览器识别结果写入桌面版历史记录。关掉结果标签页即可丢弃当前截图。卸载时，请先运行 `browser\Uninstall.cmd`，再从浏览器中移除扩展，最后按需删除项目目录。

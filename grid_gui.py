"""Desktop window for handwriting, printed text and code screenshots.

Load a grid image by opening it, dragging it onto the window, pasting a
screenshot (Ctrl+V) or capturing part of the screen; confirm the cell count;
then recognize it. Every result is appended to records/grid_history.csv.

Run:  .\\.venv\\Scripts\\python.exe grid_gui.py
Drag and drop uses the Windows file-drop message, so it only works on Windows.

"""

import ctypes
import sys
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk
from tkinter.scrolledtext import ScrolledText

from PIL import Image, ImageDraw, ImageGrab, ImageOps, ImageTk

from grid_app.config import HISTORY_PATH, MAX_CELLS, MIN_CELLS
from grid_app.history import append_record, make_record, read_history
from grid_app.predictor import join_text, load_grid_model, predict_cells
from grid_app.preview import make_strip
from grid_app.splitting import BlankCellError, GridShapeError, ImageLoadError, prepare_grid_file
from grid_app.ui import parse_cell_count, suspicious_positions

IMAGE_TYPES = (".png", ".jpg", ".jpeg")  # The formats prepare_grid_file accepts.
CAPTURE_DIR = HISTORY_PATH.parent / "screenshots"
PREVIEW_SIZE = (860, 150)
HINT = "把图片拖到这里，或用“打开图片”“截图”或 Ctrl+V 粘贴"
MODES = {"分格手写": "grid", "无格手写": "handwritten", "电脑字体": "printed", "代码截图": "code"}


def guess_cell_count(width, height):
    """Estimate the cell count of a tightly cropped row of square cells."""
    return min(MAX_CELLS, max(MIN_CELLS, round(width / max(height, 1))))


def first_image(paths, *, allow_pdf=False):
    """Return the first supported path, accepting PDF files only in code mode."""
    extensions = IMAGE_TYPES + (".pdf",) if allow_pdf else IMAGE_TYPES
    for path in paths:
        if Path(path).suffix.lower() in extensions:
            return Path(path)
    return None


def capture_box(start, end, scale):
    """Convert a dragged rectangle from Tk screen coordinates to screenshot pixels."""
    left, right = sorted((start[0], end[0]))
    top, bottom = sorted((start[1], end[1]))
    return round(left * scale[0]), round(top * scale[1]), round(right * scale[0]), round(bottom * scale[1])


def save_capture(image, folder=CAPTURE_DIR, now=None):
    """Save a pasted or captured image so that its history row names a real file."""
    now = now or datetime.now()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"screenshot_{now:%Y%m%d_%H%M%S}_{now.microsecond // 1000:03d}.png"
    image.convert("RGB").save(path)
    return path


def enable_file_drop(widget):
    """Accept files dropped onto widget and return the list that each drop's paths are appended to.

    Returns None outside Windows. The Windows callback runs inside Tk's event loop, where calling
    any Tk function would crash Python, so the window polls the list instead (see check_drops).
    """
    if sys.platform != "win32":
        return None
    from ctypes import wintypes

    user32, shell32 = ctypes.windll.user32, ctypes.windll.shell32
    prototype = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
    set_proc = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)  # 32-bit Windows lacks the Ptr version.
    set_proc.restype = ctypes.c_void_p
    set_proc.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
    user32.CallWindowProcW.restype = ctypes.c_ssize_t
    user32.CallWindowProcW.argtypes = [ctypes.c_void_p, wintypes.HWND, wintypes.UINT, wintypes.WPARAM,
                                       wintypes.LPARAM]
    shell32.DragQueryFileW.restype = wintypes.UINT
    shell32.DragQueryFileW.argtypes = [ctypes.c_void_p, wintypes.UINT, wintypes.LPWSTR, wintypes.UINT]
    shell32.DragFinish.argtypes = [ctypes.c_void_p]
    shell32.DragAcceptFiles.argtypes = [wintypes.HWND, wintypes.BOOL]

    drops = []

    def window_proc(hwnd, message, wparam, lparam):
        if message != 0x0233:  # Anything other than WM_DROPFILES goes to Tk's own handler.
            return user32.CallWindowProcW(old_proc, hwnd, message, wparam, lparam)
        paths = []
        for index in range(shell32.DragQueryFileW(wparam, 0xFFFFFFFF, None, 0)):
            buffer = ctypes.create_unicode_buffer(shell32.DragQueryFileW(wparam, index, None, 0) + 1)
            shell32.DragQueryFileW(wparam, index, buffer, len(buffer))
            paths.append(buffer.value)
        shell32.DragFinish(wparam)
        drops.append(paths)
        return 0

    hwnd = widget.winfo_id()
    widget.drop_proc = prototype(window_proc)  # Keep the callback alive as long as the window.
    old_proc = set_proc(hwnd, -4, ctypes.cast(widget.drop_proc, ctypes.c_void_p))  # -4 = GWLP_WNDPROC
    shell32.DragAcceptFiles(hwnd, True)
    return drops


class ScreenCapture(tk.Toplevel):
    """Full-screen still of the screen: drag a box around the grid row, or press Esc to cancel."""

    def __init__(self, master, callback):
        super().__init__(master)
        self.callback = callback
        self.shot = ImageGrab.grab()
        width, height = self.winfo_screenwidth(), self.winfo_screenheight()
        # On scaled displays the screenshot has more pixels than Tk's screen coordinates.
        self.scale = (self.shot.width / width, self.shot.height / height)
        self.photo = ImageTk.PhotoImage(self.shot.resize((width, height)))
        self.attributes("-fullscreen", True)
        self.attributes("-topmost", True)
        self.canvas = tk.Canvas(self, cursor="crosshair", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self.canvas.create_text(width // 2, 40, text="拖动鼠标框出识别区域。分格图片应包含外框。按 Esc 取消",
                                fill="red", font=("Microsoft YaHei", 16, "bold"))
        self.box = self.canvas.create_rectangle(0, 0, 0, 0, outline="red", width=2)
        self.start = (0, 0)
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.bind("<Escape>", lambda event: self.finish(None))
        self.focus_force()

    def on_press(self, event):
        self.start = (event.x, event.y)
        self.canvas.coords(self.box, event.x, event.y, event.x, event.y)

    def on_drag(self, event):
        self.canvas.coords(self.box, *self.start, event.x, event.y)

    def on_release(self, event):
        left, top, right, bottom = capture_box(self.start, (event.x, event.y), self.scale)
        if right - left < 10 or bottom - top < 10:
            return  # A click rather than a box: keep waiting.
        self.finish(self.shot.crop((left, top, right, bottom)))

    def finish(self, image):
        self.destroy()
        self.callback(image)


class GridApp(tk.Tk):
    """Main window: image input, cell count, recognition result and recent history."""

    def __init__(self):
        super().__init__()
        self.title("手写与印刷字符识别")
        self.geometry("900x700")
        self.minsize(760, 560)
        self.image_path = None
        self.pdf_page = None
        self.model = None
        self.model_error = None
        self.cell_text = tk.StringVar(value=str(MIN_CELLS))
        self.mode_text = tk.StringVar(value="分格手写")
        self.result_text = tk.StringVar()
        self.note_text = tk.StringVar()
        self.status = tk.StringVar(value="正在加载模型（第一次启动可能需要几十秒）……")
        self.build_widgets()
        self.bind("<Control-v>", self.paste)
        self.bind("<Control-V>", self.paste)  # Same shortcut with Caps Lock on.
        self.update_idletasks()
        self.drops = enable_file_drop(self)
        if self.drops is not None:
            self.check_drops()
        self.refresh_history()
        threading.Thread(target=self.load_model, daemon=True).start()
        self.after(200, self.wait_for_model)

    def build_widgets(self):
        ttk.Label(self, textvariable=self.status, relief="sunken", padding=(6, 2)).pack(side="bottom", fill="x")
        bar = ttk.Frame(self, padding=8)
        bar.pack(fill="x")
        self.open_button = ttk.Button(bar, text="打开图片…", command=self.open_file)
        self.open_button.pack(side="left")
        ttk.Button(bar, text="截图", command=self.capture).pack(side="left", padx=6)
        ttk.Button(bar, text="粘贴", command=self.paste).pack(side="left")
        self.recognize_button = ttk.Button(bar, text="识别并记录", command=self.recognize, state="disabled")
        self.recognize_button.pack(side="right")
        self.cell_count = ttk.Spinbox(bar, from_=MIN_CELLS, to=MAX_CELLS, width=4, textvariable=self.cell_text)
        self.cell_count.pack(side="right", padx=6)
        ttk.Label(bar, text="格数").pack(side="right")
        mode = ttk.Combobox(bar, textvariable=self.mode_text, values=tuple(MODES), state="readonly", width=9)
        mode.pack(side="left", padx=(12, 0))
        mode.bind("<<ComboboxSelected>>", self.mode_changed)
        self.copy_button = ttk.Button(bar, text="复制代码", command=self.copy_code, state="disabled")

        area = tk.Frame(self, height=PREVIEW_SIZE[1] + 20, bg="white", relief="groove", bd=2)
        area.pack(fill="x", padx=8)
        area.pack_propagate(False)  # Keep the drop area the same size with or without an image.
        self.input_label = tk.Label(area, text=HINT, bg="white", fg="gray40")
        self.input_label.pack(expand=True)

        result_area = ttk.Frame(self)
        result_area.pack(fill="x", padx=8, pady=(8, 0))
        self.result_view = ScrolledText(result_area, height=3, wrap="word", state="disabled",
                                        font=("Microsoft YaHei", 14))
        self.result_view.pack(fill="x")
        self.xscroll = ttk.Scrollbar(result_area, orient="horizontal", command=self.result_view.xview)
        self.result_view.configure(xscrollcommand=self.xscroll.set)
        self.result_text.trace_add("write", self.update_result_view)
        self.strip_label = ttk.Label(self)
        self.strip_label.pack(anchor="w", padx=8)
        tk.Label(self, textvariable=self.note_text, fg="#c81e1e", justify="left", wraplength=860).pack(
            anchor="w", padx=8)

        ttk.Label(self, text="最近 10 条记录（新 → 旧）").pack(anchor="w", padx=8, pady=(8, 2))
        columns = {"time": ("时间", 150), "image": ("图片", 260), "cells": ("字符数", 58),
                   "text": ("识别结果", 110), "scores": ("逐字符得分", 242)}
        self.history = ttk.Treeview(self, columns=list(columns), show="headings", height=8)
        for key, (title, width) in columns.items():
            self.history.heading(key, text=title, anchor="w")
            self.history.column(key, width=width, anchor="w")
        self.history.pack(fill="both", expand=True, padx=8, pady=(0, 8))

    def update_result_view(self, *args):
        text = self.result_text.get()
        self.result_view.configure(state="normal")
        self.result_view.delete("1.0", "end")
        self.result_view.insert("1.0", text)
        self.result_view.configure(state="disabled")
        self.result_view.xview_moveto(0)
        self.result_view.yview_moveto(0)
        can_copy = text and MODES[self.mode_text.get()] == "code"
        self.copy_button.configure(state="normal" if can_copy else "disabled")

    def copy_code(self):
        text = self.result_text.get()
        if not text or MODES[self.mode_text.get()] != "code":
            return
        try:
            self.clipboard_clear()
            self.clipboard_append(text)
        except tk.TclError as exc:
            self.status.set(f"无法复制代码：{exc}")
            return
        self.status.set("代码已复制。")

    def load_model(self):
        try:
            self.model = load_grid_model()
        except Exception as exc:  # Show any loading failure in the window instead of losing it in the thread.
            self.model_error = str(exc)

    def mode_changed(self, event=None):
        mode = MODES[self.mode_text.get()]
        self.cell_count.configure(state="normal" if mode == "grid" else "disabled")
        self.clear_result()
        if mode == "code":
            self.open_button.configure(text="打开图片或 PDF…")
            self.result_view.configure(height=7, wrap="none", font=("Consolas", 13))
            self.xscroll.pack(fill="x")
            self.copy_button.pack(side="left", padx=6)
        else:
            if self.pdf_page is not None:
                self.image_path = self.pdf_page = None
                self.input_label.configure(image="", text=HINT)
            self.open_button.configure(text="打开图片…")
            self.result_view.configure(height=3, wrap="word", font=("Microsoft YaHei", 14))
            self.xscroll.pack_forget()
            self.copy_button.pack_forget()
        ready = mode in ("printed", "code") or self.model is not None
        self.recognize_button.configure(state="normal" if ready else "disabled")
        if ready:
            hints = {
                "grid": "请确认分格行的格数。",
                "handwritten": "无格手写会自动定位文字行和字符。",
                "printed": "电脑字体支持单行截图。",
                "code": "打开 PDF 并选择页码，或框选等宽字体的代码块。识别后可复制多行代码和缩进。",
            }
            self.status.set(hints[mode])
        elif self.model_error:
            self.status.set(f"手写模型加载失败：{self.model_error}")
        else:
            self.status.set("正在加载手写模型……")

    def wait_for_model(self):
        if self.model is None and self.model_error is None:
            self.after(200, self.wait_for_model)
        elif MODES[self.mode_text.get()] in ("printed", "code"):
            return
        elif self.model is not None:
            self.recognize_button.state(["!disabled"])
            loaded = f"已载入 {self.image_path.name}" if self.image_path else HINT
            self.status.set(f"模型已就绪。{loaded}")
        else:
            self.status.set("手写模型加载失败。可切换到电脑字体或代码截图。")
            messagebox.showerror("手写模型加载失败", self.model_error)

    def open_file(self):
        filetypes = [("PNG / JPEG 图片", "*.png *.jpg *.jpeg")]
        if MODES[self.mode_text.get()] == "code":
            filetypes.insert(0, ("图片或 PDF", "*.png *.jpg *.jpeg *.pdf"))
        path = filedialog.askopenfilename(title="选择识别文件", filetypes=filetypes)
        if path:
            self.load_image(path)

    def check_drops(self):
        while self.drops:
            self.on_drop(self.drops.pop(0))
        self.after(100, self.check_drops)

    def on_drop(self, paths):
        code_mode = MODES[self.mode_text.get()] == "code"
        path = first_image(paths, allow_pdf=code_mode)
        if path is None:
            self.status.set("请拖入 PNG、JPEG 或 PDF 文件" if code_mode else "只能拖入 PNG 或 JPEG 图片")
        else:
            self.load_image(path)

    def paste(self, event=None):
        data = ImageGrab.grabclipboard()
        if isinstance(data, Image.Image):
            self.load_image(save_capture(data))
        elif isinstance(data, list):
            self.on_drop(data)
        else:
            self.status.set("剪贴板里没有图片：可以先按 Win+Shift+S 截图，再按 Ctrl+V")

    def capture(self):
        self.withdraw()
        self.after(300, lambda: ScreenCapture(self, self.capture_done))  # Let the window disappear first.

    def capture_done(self, image):
        self.deiconify()
        if image is not None:
            self.load_image(save_capture(image))

    def ask_pdf_page(self, count):
        return simpledialog.askinteger("选择 PDF 页码", f"请输入页码（1–{count}）",
                                       parent=self, minvalue=1, maxvalue=count, initialvalue=1)

    @property
    def source_name(self):
        if self.pdf_page is not None:
            return f"{self.image_path.name}（第 {self.pdf_page[0]} 页）"
        return self.image_path.name

    def load_image(self, path):
        path = Path(path)
        pdf_page = None
        try:
            if path.suffix.lower() == ".pdf":
                if MODES[self.mode_text.get()] != "code":
                    self.status.set("请切换到代码截图模式后打开 PDF。")
                    return
                from line_app.code_pdf import render_code_page

                pdf_page = render_code_page(path, choose_page=self.ask_pdf_page)
                if pdf_page is None:
                    return
                preview = pdf_page[1].copy()
            else:
                with Image.open(path) as image:
                    preview = ImageOps.exif_transpose(image).convert("RGB")
        except (OSError, ValueError) as exc:
            messagebox.showwarning("无法打开文件", str(exc))
            return
        self.image_path = path
        self.pdf_page = pdf_page
        self.cell_text.set(str(guess_cell_count(*preview.size)))
        preview.thumbnail(PREVIEW_SIZE)
        self.input_photo = ImageTk.PhotoImage(preview)
        self.input_label.configure(image=self.input_photo, text="")
        self.clear_result()
        action = "确认格数后点“识别并记录”" if MODES[self.mode_text.get()] == "grid" else "点“识别并记录”"
        self.status.set(f"已载入 {self.source_name}。{action}")

    def clear_result(self):
        self.result_text.set("")
        self.note_text.set("")
        self.strip_label.configure(image="")

    def recognize(self):
        if self.image_path is None:
            messagebox.showinfo("还没有图片", HINT)
            return
        mode = MODES[self.mode_text.get()]
        if mode != "grid":
            self.recognize_unboxed(mode)
            return
        cells = parse_cell_count(self.cell_text.get())
        if cells is None:
            messagebox.showwarning("格数不对", f"格数应为 {MIN_CELLS} 到 {MAX_CELLS} 之间的整数。")
            return
        try:
            prepared = prepare_grid_file(self.image_path, cells)
        except (ImageLoadError, GridShapeError, BlankCellError) as exc:
            messagebox.showwarning("无法识别", str(exc))
            return
        model, characters = self.model
        results = predict_cells(model, characters, prepared["inputs"])
        self.show_results(results, prepared)
        self.record_results(results)

    def recognize_unboxed(self, mode):
        from grid_app.splitting import load_image
        from line_app import recognize_line

        if mode == "handwritten" and self.model is None:
            return
        try:
            if self.pdf_page is not None:
                from line_app.code import recognize_code

                gray = self.pdf_page[1]
                result = recognize_code(gray, require_blocks=True)
            else:
                gray = load_image(self.image_path)
                model, characters = self.model if mode == "handwritten" else (None, None)
                result = recognize_line(gray, mode, model=model, characters=characters)
        except (ImageLoadError, ValueError, OSError) as exc:
            messagebox.showwarning("无法识别", str(exc))
            return
        glyphs = result["glyphs"]
        text = result["text"]
        self.result_text.set(text if mode == "code" else f"识别结果（{len(glyphs)} 个字符）\n{text}")
        preview = gray.convert("RGB")
        draw = ImageDraw.Draw(preview)
        for (left, top, right, bottom), glyph in zip(result["boxes"], glyphs):
            color = "#bf2525" if glyph["suspicious"] else "#198f68"
            draw.rectangle((left, top, right - 1, bottom - 1), outline=color, width=2)
        preview.thumbnail(PREVIEW_SIZE)
        self.strip_photo = ImageTk.PhotoImage(preview)
        self.strip_label.configure(image=self.strip_photo)
        notes = [f"匹配字体：{result['font']}"] if result.get("font") else []
        uncertain = [f"{g['position']} ({'/'.join(c for c, _ in g['candidates'])})"
                     for g in glyphs if g["suspicious"]]
        if uncertain:
            extra = f"（另有 {len(uncertain) - 12} 处）" if len(uncertain) > 12 else ""
            notes.append("请复核字符 " + "、".join(uncertain[:12]) + extra)
        self.note_text.set("\n".join(notes))
        self.record_results(glyphs, text=result["text"])

    def record_results(self, results, text=None):
        record = make_record(self.source_name, results)
        if text is not None:
            record["predicted_text"] = text
        try:
            append_record(record)
        except OSError as exc:
            self.status.set(f"识别完成，但结果没能写入历史记录：{exc}")
            return
        self.status.set(f"{self.source_name} 识别完成，已记录到 {HISTORY_PATH.name}")
        self.refresh_history()

    def show_results(self, results, prepared):
        self.result_text.set(f"识别结果：{join_text(results)}    （共 {len(results)} 格）")
        self.strip_photo = ImageTk.PhotoImage(make_strip(prepared["cells"], results))
        self.strip_label.configure(image=self.strip_photo)
        notes = []
        if prepared["auto_cropped"]:
            notes.append("图片外框以外有空白，已自动裁到外框。")
        positions = suspicious_positions(results)
        if positions:
            details = "；".join(f"第 {r['position']} 格 " + " / ".join(f"{c} {s:.2f}" for c, s in r["candidates"])
                               for r in results if r["position"] in positions)
            notes.append(f"请对照原图复核（得分低或候选接近）：{details}")
        self.note_text.set("\n".join(notes))

    def refresh_history(self):
        self.history.delete(*self.history.get_children())
        try:
            records = read_history(10)
        except (OSError, UnicodeDecodeError) as exc:
            self.status.set(f"无法读取历史记录：{exc}")
            return
        for record in records:
            scores = " ".join(f"{s:.2f}" for s in record["cell_scores"])
            self.history.insert("", "end", values=(record["timestamp"][:19].replace("T", " "), record["image_name"],
                                                   record["cell_count"],
                                                   record["predicted_text"].replace("\n", " ↵ "), scores))


def main():
    GridApp().mainloop()


if __name__ == "__main__":
    main()

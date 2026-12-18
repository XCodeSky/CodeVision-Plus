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
from grid_app.gui_text import (
    LANGUAGES, MODE_IDS, error_text, history_source, read_language, save_language, translate,
)
from grid_app.history import append_record, make_record, read_history
from grid_app.predictor import join_text, load_grid_model, predict_cells
from grid_app.preview import make_strip
from grid_app.splitting import BlankCellError, GridShapeError, ImageLoadError, prepare_grid_file
from grid_app.ui import parse_cell_count

IMAGE_TYPES = (".png", ".jpg", ".jpeg")  # The formats prepare_grid_file accepts.
CAPTURE_DIR = HISTORY_PATH.parent / "screenshots"
PREVIEW_SIZE = (860, 150)
MODES = {translate(language, mode): mode for mode in MODE_IDS for language in LANGUAGES}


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

    def __init__(self, master, shot, callback):
        super().__init__(master)
        self.callback = callback
        self.shot = shot
        width, height = self.winfo_screenwidth(), self.winfo_screenheight()
        # On scaled displays the screenshot has more pixels than Tk's screen coordinates.
        self.scale = (self.shot.width / width, self.shot.height / height)
        self.photo = ImageTk.PhotoImage(self.shot.resize((width, height)))
        self.attributes("-fullscreen", True)
        self.attributes("-topmost", True)
        self.canvas = tk.Canvas(self, cursor="crosshair", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self.canvas.create_text(width // 2, 40, text=master.tr("capture_hint"), width=width - 40,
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


class PageDialog(simpledialog.Dialog):
    """A page selector with localized controls and input validation."""

    def __init__(self, app, count):
        self.count = count
        self.tr = app.tr
        super().__init__(app, self.tr("page_title"))

    def body(self, master):
        ttk.Label(master, text=self.tr("page_prompt", count=self.count)).pack(padx=8, pady=6)
        self.page = ttk.Entry(master)
        self.page.insert(0, "1")
        self.page.selection_range(0, "end")
        self.page.pack(fill="x", padx=8, pady=4)
        return self.page

    def buttonbox(self):
        bar = ttk.Frame(self)
        bar.pack(pady=8)
        ttk.Button(bar, text=self.tr("ok"), command=self.ok).pack(side="left", padx=4)
        ttk.Button(bar, text=self.tr("cancel"), command=self.cancel).pack(side="left", padx=4)
        self.bind("<Return>", self.ok)
        self.bind("<Escape>", self.cancel)

    def validate(self):
        try:
            page = int(self.page.get())
        except ValueError:
            page = 0
        if 1 <= page <= self.count:
            self.result = page
            return True
        messagebox.showwarning(self.tr("page_title"), self.tr("page_prompt", count=self.count), parent=self)
        self.page.selection_range(0, "end")
        return False


class GridApp(tk.Tk):
    """Main window: image input, cell count, recognition result and recent history."""

    def __init__(self):
        super().__init__()
        self.geometry("900x700")
        self.minsize(760, 560)
        self.image_path = None
        self.pdf_page = None
        self.model = None
        self.model_error = None
        self.language = read_language()
        self.cell_text = tk.StringVar(value=str(MIN_CELLS))
        self.mode_text = tk.StringVar(value=self.tr("grid"))
        self.result_text = tk.StringVar()  # Always the raw OCR text, never a localized label.
        self.result_glyphs = []
        self.result_font = None
        self.auto_cropped = False
        self.note_text = tk.StringVar()
        self.status = tk.StringVar()
        self.status_message = ("loading", {})
        self.build_widgets()
        self.apply_language()
        for key in ("<Control-v>", "<Control-V>"):
            self.bind(key, self.paste)
        for key in ("<Control-Shift-C>", "<Control-Shift-c>"):
            self.bind(key, self.copy_result)
        for key in ("<Control-c>", "<Control-C>"):
            self.bind(key, self.copy_when_unselected)
        self.update_idletasks()
        self.drops = enable_file_drop(self)
        if self.drops is not None:
            self.check_drops()
        threading.Thread(target=self.load_model, daemon=True).start()
        self.after(200, self.wait_for_model)

    def tr(self, key, **values):
        return translate(self.language, key, **values)

    @property
    def mode(self):
        return MODES[self.mode_text.get()]

    def set_status(self, key, **values):
        self.status_message = key, values
        self.status.set(self.tr(key, source=self.source_name, **values))

    def build_widgets(self):
        ttk.Label(self, textvariable=self.status, relief="sunken", padding=(6, 2)).pack(side="bottom", fill="x")
        bar = ttk.Frame(self, padding=(8, 8, 8, 4))
        bar.pack(fill="x")
        self.open_button = ttk.Button(bar, command=self.open_file)
        self.open_button.pack(side="left")
        self.capture_button = ttk.Button(bar, command=self.capture)
        self.capture_button.pack(side="left", padx=6)
        self.paste_button = ttk.Button(bar, command=self.paste)
        self.paste_button.pack(side="left")
        self.language_box = ttk.Combobox(bar, values=tuple(LANGUAGES.values()), state="readonly", width=11)
        self.language_box.pack(side="right")
        self.language_box.bind("<<ComboboxSelected>>", self.language_changed)
        self.language_label = ttk.Label(bar)
        self.language_label.pack(side="right", padx=6)

        toolbar = ttk.Frame(self, padding=(8, 4, 8, 8))
        toolbar.pack(fill="x")
        self.mode_label = ttk.Label(toolbar)
        self.mode_label.pack(side="left")
        self.mode_box = ttk.Combobox(toolbar, textvariable=self.mode_text, state="readonly", width=20)
        self.mode_box.pack(side="left", padx=(6, 12))
        self.mode_box.bind("<<ComboboxSelected>>", self.mode_changed)
        self.cell_label = ttk.Label(toolbar)
        self.cell_label.pack(side="left")
        self.cell_count = ttk.Spinbox(toolbar, from_=MIN_CELLS, to=MAX_CELLS, width=4, textvariable=self.cell_text)
        self.cell_count.pack(side="left", padx=6)
        self.recognize_button = ttk.Button(toolbar, command=self.recognize, state="disabled")
        self.recognize_button.pack(side="right")

        self.input_area = tk.Frame(self, height=PREVIEW_SIZE[1] + 8, bg="white", relief="groove", bd=2)
        self.input_area.pack(fill="x", padx=8)
        self.input_area.pack_propagate(False)
        self.input_label = tk.Label(self.input_area, bg="white", fg="gray40")
        self.input_label.pack(expand=True)

        header = ttk.Frame(self)
        header.pack(fill="x", padx=8, pady=(8, 4))
        self.result_label = ttk.Label(header)
        self.result_label.pack(side="left")
        self.copy_button = ttk.Button(header, command=self.copy_result, state="disabled")
        self.copy_button.pack(side="right")
        result_area = ttk.Frame(self)
        result_area.pack(fill="x", padx=8)
        self.result_view = ScrolledText(result_area, height=2, wrap="word", state="disabled",
                                        font=("Microsoft YaHei", 14))
        self.result_view.pack(fill="x")
        self.xscroll = ttk.Scrollbar(result_area, orient="horizontal", command=self.result_view.xview)
        self.result_view.configure(xscrollcommand=self.xscroll.set)
        self.result_text.trace_add("write", self.update_result_view)
        self.strip_label = ttk.Label(self)
        self.strip_label.pack(anchor="w", padx=8)
        self.note_label = tk.Label(self, textvariable=self.note_text, fg="#b21d1d", justify="left", wraplength=860)
        self.note_label.pack(anchor="w", padx=8)
        self.history_label = ttk.Label(self)
        self.history_label.pack(anchor="w", padx=8, pady=(8, 2))
        columns = {"time": 155, "image": 220, "count": 64, "result": 140, "scores": 200}
        self.history = ttk.Treeview(self, columns=list(columns), show="headings", height=8)
        for key, width in columns.items():
            self.history.column(key, width=width, anchor="w")
        self.history.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.bind("<Configure>", self.resize)

    def resize(self, event):
        if event.widget is not self:
            return
        size = event.width, event.height
        if getattr(self, "_last_size", None) == size:
            return
        self._last_size = size
        self.note_label.configure(wraplength=max(200, event.width - 32))
        self.input_area.configure(height=self.preview_size[1] + 8)
        self.resize_result()
        self.show_previews()

    @property
    def preview_size(self):
        width, height = getattr(self, "_last_size", (900, 700))
        return max(1, min(width - 32, PREVIEW_SIZE[0])), max(68, min(PREVIEW_SIZE[1], height - 550))

    def resize_result(self):
        compact = self.preview_size[1] < 110
        height = (3 if compact else 5) if self.mode == "code" else (2 if compact else 3)
        self.result_view.configure(height=height)

    def show_previews(self):
        width, height = self.preview_size
        for label, name, max_height in ((self.input_label, "input_preview", height),
                                        (self.strip_label, "strip_preview", min(90, height))):
            image = getattr(self, name, None)
            if image is not None:
                preview = image.copy()
                preview.thumbnail((width, max_height))
                label.photo = ImageTk.PhotoImage(preview)
                label.configure(image=label.photo, text="")

    def language_changed(self, event=None):
        requested = tuple(LANGUAGES)[self.language_box.current()]
        if requested == self.language:
            return
        self.language = requested
        self.apply_language()
        try:
            save_language(requested)
        except OSError:
            self.set_status("language_error")

    def apply_language(self):
        mode = self.mode
        self.title(self.tr("title"))
        self.language_box.set(LANGUAGES[self.language])
        self.mode_box.configure(values=tuple(self.tr(name) for name in MODE_IDS))
        self.mode_box.set(self.tr(mode))
        self.open_button.configure(text=self.tr("open_code" if mode == "code" else "open"))
        for widget, key in (
            (self.capture_button, "capture"), (self.paste_button, "paste"),
            (self.language_label, "language"), (self.mode_label, "mode"),
            (self.cell_label, "cells"), (self.recognize_button, "recognize"),
            (self.copy_button, "copy"), (self.history_label, "history"),
        ):
            widget.configure(text=self.tr(key))
        if not self.image_path:
            self.input_label.configure(text=self.tr("hint"))
        for key in self.history["columns"]:
            self.history.heading(key, text=self.tr(key), anchor="w")
        self.update_result_labels()
        key, values = self.status_message
        self.set_status(key, **values)
        self.refresh_history()

    def update_result_view(self, *args):
        text = self.result_text.get()
        self.result_view.configure(state="normal")
        self.result_view.delete("1.0", "end")
        self.result_view.insert("1.0", text)
        self.result_view.configure(state="disabled")
        self.result_view.xview_moveto(0)
        self.result_view.yview_moveto(0)
        self.copy_button.configure(state="normal" if text else "disabled")
        self.update_result_labels()

    def copy_when_unselected(self, event):
        widget = event.widget
        if isinstance(widget, tk.Text) and widget.tag_ranges("sel"):
            return  # Let Tk keep the selected text.
        if isinstance(widget, (tk.Entry, ttk.Entry)) and widget.selection_present():
            return
        return self.copy_result()

    def copy_result(self, event=None):
        text = self.result_text.get()
        if not text:
            return
        try:
            self.clipboard_clear()
            self.clipboard_append(text)
        except tk.TclError:
            self.set_status("copy_failed")
        else:
            self.set_status("copied")
        return "break"

    def load_model(self):
        try:
            self.model = load_grid_model()
        except Exception as exc:  # Report on Tk's main thread.
            self.model_error = exc

    def mode_changed(self, event=None):
        mode = self.mode
        self.cell_count.configure(state="normal" if mode == "grid" else "disabled")
        self.clear_result()
        self.resize_result()
        if mode == "code":
            self.open_button.configure(text=self.tr("open_code"))
            self.result_view.configure(wrap="none", font=("Consolas", 13))
            self.xscroll.pack(fill="x")
        else:
            if self.pdf_page is not None:
                self.image_path = self.pdf_page = self.input_preview = None
                self.input_label.configure(image="", text=self.tr("hint"))
            self.open_button.configure(text=self.tr("open"))
            self.result_view.configure(wrap="word", font=("Microsoft YaHei", 14))
            self.xscroll.pack_forget()
        ready = mode in ("printed", "code") or self.model is not None
        self.recognize_button.configure(state="normal" if ready else "disabled")
        if ready:
            self.set_status(mode + "_hint")
        else:
            self.set_status("model_failed" if self.model_error else "loading")

    def wait_for_model(self):
        if self.model is None and self.model_error is None:
            self.after(200, self.wait_for_model)
        elif self.mode in ("printed", "code"):
            return
        elif self.model is not None:
            self.recognize_button.state(["!disabled"])
            if self.status_message[0] == "loading":
                self.set_status("ready")
        else:
            self.set_status("model_failed")
            messagebox.showerror(self.tr("model_error"), error_text(self.language, self.model_error), parent=self)

    def open_file(self):
        filetypes = [(self.tr("images"), "*.png *.jpg *.jpeg")]
        if self.mode == "code":
            filetypes.insert(0, (self.tr("images_pdf"), "*.png *.jpg *.jpeg *.pdf"))
        path = filedialog.askopenfilename(title=self.tr("choose_file"), filetypes=filetypes, parent=self)
        if path:
            self.load_image(path)

    def check_drops(self):
        while self.drops:
            self.on_drop(self.drops.pop(0))
        self.after(100, self.check_drops)

    def on_drop(self, paths):
        code_mode = self.mode == "code"
        path = first_image(paths, allow_pdf=code_mode)
        if path is None:
            self.set_status("drop_code" if code_mode else "drop_image")
        else:
            self.load_image(path)

    def paste(self, event=None):
        try:
            data = ImageGrab.grabclipboard()
        except (OSError, ValueError, NotImplementedError):
            self.set_status("copy_failed")
            return
        if isinstance(data, Image.Image):
            self.load_capture(data)
        elif isinstance(data, list):
            self.on_drop(data)
        else:
            self.set_status("no_clipboard")

    def load_capture(self, image):
        try:
            self.load_image(save_capture(image))
        except OSError:
            self.set_status("save_failed")

    def capture(self):
        self.withdraw()
        self.after(300, self.start_capture)  # Let the window disappear first.

    def start_capture(self):
        try:
            ScreenCapture(self, ImageGrab.grab(), self.capture_done)
        except (OSError, tk.TclError, NotImplementedError):
            self.deiconify()
            self.set_status("capture_failed")

    def capture_done(self, image):
        self.deiconify()
        if image is not None:
            self.load_capture(image)

    def ask_pdf_page(self, count):
        return PageDialog(self, count).result

    @property
    def source_name(self):
        if self.image_path is None:
            return ""
        if self.pdf_page is not None:
            return self.tr("page", name=self.image_path.name, number=self.pdf_page[0])
        return self.image_path.name

    def load_image(self, path):
        path = Path(path)
        pdf_page = None
        try:
            if path.suffix.lower() == ".pdf":
                if self.mode != "code":
                    self.set_status("use_code")
                    return
                from line_app.code_pdf import render_code_page

                pdf_page = render_code_page(path, choose_page=self.ask_pdf_page)
                if pdf_page is None:
                    return
                preview = pdf_page[1].copy()
            else:
                with Image.open(path) as image:
                    preview = ImageOps.exif_transpose(image).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            messagebox.showwarning(self.tr("open_failed"), error_text(self.language, exc), parent=self)
            return
        self.image_path = path
        self.pdf_page = pdf_page
        self.cell_text.set(str(guess_cell_count(*preview.size)))
        preview.thumbnail(PREVIEW_SIZE)
        self.input_preview = preview
        self.clear_result()
        self.show_previews()
        self.set_status("loaded_grid" if self.mode == "grid" else "loaded")

    def clear_result(self):
        self.strip_preview = self.result_font = None
        self.auto_cropped = False
        self.result_glyphs = []
        self.result_text.set("")
        self.strip_label.configure(image="")

    def recognize(self):
        if self.image_path is None:
            messagebox.showinfo(self.tr("no_image"), self.tr("hint"), parent=self)
            return
        if self.mode != "grid":
            self.recognize_unboxed(self.mode)
            return
        cells = parse_cell_count(self.cell_text.get())
        if cells is None:
            messagebox.showwarning(self.tr("invalid_count"),
                                   self.tr("valid_count", minimum=MIN_CELLS, maximum=MAX_CELLS), parent=self)
            return
        try:
            prepared = prepare_grid_file(self.image_path, cells)
        except (ImageLoadError, GridShapeError, BlankCellError) as exc:
            messagebox.showwarning(self.tr("recognition_error"), error_text(self.language, exc), parent=self)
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
            messagebox.showwarning(self.tr("recognition_error"), error_text(self.language, exc), parent=self)
            return
        glyphs = result["glyphs"]
        self.result_glyphs = glyphs
        self.result_font = result.get("font")
        self.result_text.set(result["text"])
        preview = gray.convert("RGB")
        draw = ImageDraw.Draw(preview)
        for (left, top, right, bottom), glyph in zip(result["boxes"], glyphs):
            color = "#bf2525" if glyph["suspicious"] else "#198f68"
            draw.rectangle((left, top, right - 1, bottom - 1), outline=color, width=2)
        preview.thumbnail(PREVIEW_SIZE)
        self.strip_preview = preview
        self.show_previews()
        self.record_results(glyphs, text=result["text"])

    def record_results(self, results, text=None):
        record = make_record(self.source_name, results)
        if text is not None:
            record["predicted_text"] = text
        try:
            append_record(record)
        except OSError:
            self.set_status("history_write_error")
            return
        self.set_status("saved", file=HISTORY_PATH.name)
        self.refresh_history()

    def show_results(self, results, prepared):
        self.result_glyphs = results
        self.auto_cropped = prepared["auto_cropped"]
        self.result_text.set(join_text(results))
        self.strip_preview = make_strip(prepared["cells"])
        self.show_previews()

    def update_result_labels(self):
        glyphs = self.result_glyphs
        count = len(glyphs)
        key = "result" if not count else ("result_one" if count == 1 else "result_count")
        self.result_label.configure(text=self.tr(key, n=count))
        notes = []
        if self.result_font:
            notes.append(self.tr("font", family=self.result_font))
        if self.auto_cropped:
            notes.append(self.tr("cropped"))
        uncertain = [g for g in glyphs if g["suspicious"]]
        if uncertain and self.mode == "grid":
            cells = [self.tr("cell", number=g["position"]) + " " + " / ".join(
                f"{c} {s:.2f}" for c, s in g["candidates"]) for g in uncertain]
            notes.append(self.tr("review_grid", details=" · ".join(cells)))
        elif uncertain:
            chars = [f"{g['position']} ({'/'.join(c for c, _ in g['candidates'])})" for g in uncertain[:12]]
            more = self.tr("more", n=len(uncertain)-12) if len(uncertain) > 12 else ""
            notes.append(self.tr("review", details=", ".join(chars) + more))
        self.note_text.set("\n".join(notes))

    def refresh_history(self):
        self.history.delete(*self.history.get_children())
        try:
            records = read_history(10)
        except (OSError, UnicodeError):
            self.set_status("history_read_error")
            return
        for record in records:
            scores = " ".join(f"{s:.2f}" for s in record["cell_scores"])
            self.history.insert("", "end", values=(record["timestamp"][:19].replace("T", " "),
                                                   history_source(self.language, record["image_name"]),
                                                   record["cell_count"],
                                                   record["predicted_text"].replace("\n", " ↵ "), scores))


def main():
    GridApp().mainloop()


if __name__ == "__main__":
    main()

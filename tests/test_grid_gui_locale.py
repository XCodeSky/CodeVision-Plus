"""Desktop localization and copy behavior without altering the system clipboard."""

import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import grid_gui
from grid_app import gui_text
from grid_app.splitting import BlankCellError


class LanguageTests(unittest.TestCase):
    def test_preferences(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "records" / "ui_language.txt"
            with patch.object(gui_text, "LANGUAGE_FILE", path):
                self.assertEqual(gui_text.read_language(), "en")
                gui_text.save_language("zh")
                self.assertEqual(gui_text.read_language(), "zh")
                gui_text.save_language("en")
                self.assertEqual(gui_text.read_language(), "en")
                path.write_bytes(b"\xff")
                self.assertEqual(gui_text.read_language(), "en")

    def test_page_suffix_and_errors(self):
        self.assertEqual(gui_text.history_source("en", "text.pdf（第 2 页）"), "text.pdf (page 2)")
        self.assertEqual(gui_text.history_source("zh", "text.pdf (page 3)"), "text.pdf（第 3 页）")
        self.assertEqual(gui_text.history_source("zh", "page (page 3).jpg"), "page (page 3).jpg")
        self.assertIn("2, 4", gui_text.error_text("en", BlankCellError([2, 4])))
        self.assertIn("2、4", gui_text.error_text("zh", BlankCellError([2, 4])))
        self.assertIn("代码", gui_text.error_text("zh", ValueError("No readable code in the image.")))


class HiddenApp(grid_gui.GridApp):
    def build_widgets(self):
        self.withdraw()
        super().build_widgets()


class DesktopTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("grid_gui.read_history", return_value=[]))
        self.enterContext(patch("grid_gui.read_language", return_value="en"))
        self.save = self.enterContext(patch("grid_gui.save_language"))
        self.enterContext(patch("grid_gui.enable_file_drop", return_value=None))
        self.enterContext(patch("grid_gui.threading.Thread"))
        try:
            self.app = HiddenApp()
        except tk.TclError as exc:
            if "display" in str(exc):
                self.skipTest(str(exc))
            raise
        self.addCleanup(self.app.destroy)
        self.enterContext(patch.object(self.app, "clipboard_clear"))
        self.append = self.enterContext(patch.object(self.app, "clipboard_append"))

    def test_copy_and_translate_in_every_mode(self):
        app = self.app
        self.assertEqual(app.language_box.get(), "English")
        self.assertTrue(app.bind("<Control-Shift-C>"))
        self.assertTrue(app.bind("<Control-c>"))
        for index, text in enumerate(["A-7#9", "AB.05\nAB:97", "Ab07+Q-#/%", "if x:\n    y = 1\n\nprint(y)"]):
            app.mode_box.current(index)
            app.mode_changed()
            self.assertTrue(app.copy_button.instate(["disabled"]))
            app.result_text.set(text)
            for lang in (1, 0):
                app.language_box.current(lang)
                app.language_changed()
                self.save.assert_called_with(app.language)
                self.assertEqual(app.mode_box.current(), index)
                self.assertEqual(app.result_view.get("1.0", "end-1c"), text)
                self.assertEqual(app.history.heading("time", "text"), "时间" if lang else "Time")
                app.copy_button.invoke()
                self.append.assert_called_once_with(text)
                self.append.reset_mock()

    def test_selection_and_full_result_shortcut(self):
        app = self.app
        app.result_text.set("abc\ndef")
        event = SimpleNamespace(widget=app.result_view)
        app.result_view.tag_add("sel", "1.0", "1.2")
        self.assertIsNone(app.copy_when_unselected(event))
        self.append.assert_not_called()
        app.copy_result(event)
        self.append.assert_called_once_with("abc\ndef")
        self.append.reset_mock()
        app.result_view.tag_remove("sel", "1.0", "end")
        app.copy_when_unselected(event)
        self.append.assert_called_once_with("abc\ndef")

    def test_changed_language_keeps_pdf_page_and_notes(self):
        app = self.app
        app.mode_box.current(3)
        app.mode_changed()
        app.image_path = Path("test.pdf")
        app.pdf_page = (4, None)
        app.result_glyphs = [{"position": 1, "suspicious": True, "candidates": [("a", 0.4), ("A", 0.3)]}]
        app.result_text.set("a")
        app.set_status("loaded")
        app.language_box.current(1)
        app.language_changed()
        self.assertIn("第 4 页", app.status.get())
        self.assertIn("复核", app.note_text.get())
        self.assertEqual(app.result_text.get(), "a")
        app.mode_box.current(0)
        app.mode_changed()
        self.assertIsNone(app.pdf_page)
        self.assertFalse(app.result_text.get())

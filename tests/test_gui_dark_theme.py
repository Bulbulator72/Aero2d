import json
import tkinter as tk
from tkinter import ttk

import numpy as np
import pytest
from matplotlib.colors import to_rgba

from aero2d.gui import App
from aero2d.gui_theme import DARK


def test_saving_interface_settings_preserves_existing_choices(tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text('{"font_step": 2, "extra": true}', encoding="utf-8")
    app = App.__new__(App)
    app.SETTINGS = str(settings)
    app._save_ui_settings(theme="dark")
    app._save_ui_settings(font_step=1)
    assert app._read_ui_settings() == {"font_step": 1, "theme": "dark", "extra": True}


def test_theme_switch_and_restart_keep_plot_and_font_settings(tmp_path, monkeypatch):
    settings = tmp_path / "settings.json"
    settings.write_text('{"font_step": 2}', encoding="utf-8")
    monkeypatch.setattr(App, "SETTINGS", str(settings))
    monkeypatch.setattr(App, "AUTOSAVE", str(tmp_path / "autosave.a2d"))
    try:
        app = App()
    except tk.TclError as error:
        if "display" in str(error).lower():
            pytest.skip("Tk requires a display")
        raise

    try:
        app.update_idletasks()
        light = ttk.Style(app).theme_use()
        ax = app.t_geo.ax
        xlim = (0.25, 0.70)
        ax.set_xlim(xlim)
        coordinates = ax.lines[0].get_xydata().copy()
        light_face = ax.get_facecolor()
        original_fill = app.notes.cget("background")
        app.dark_theme.set(True)
        app._apply_theme()
        app.update_idletasks()
        assert ttk.Style(app).theme_use() != light
        assert app.notes.cget("background") == DARK["field"]
        assert all(canvas.figure.get_facecolor() != to_rgba("white") for canvas in app._plot_canvases())
        assert ax.get_facecolor() != light_face
        assert ax.get_xlim() == xlim
        np.testing.assert_array_equal(ax.lines[0].get_xydata(), coordinates)

        app.dark_theme.set(False)
        app._apply_theme()
        app.update_idletasks()
        assert ttk.Style(app).theme_use() == light
        assert app.notes.cget("background") == original_fill
        assert ax.get_facecolor() == light_face
        assert ax.get_xlim() == xlim

        app.dark_theme.set(True)
        app._apply_theme()
        app.set_font_scale(1)
        assert json.loads(settings.read_text(encoding="utf-8")) == {"font_step": 3, "theme": "dark"}
    finally:
        app.destroy()

    app = App()
    try:
        app.update_idletasks()
        assert app.dark_theme.get()
        assert app._font_step == 3
        assert app.notes.cget("background") == DARK["field"]
    finally:
        app.destroy()

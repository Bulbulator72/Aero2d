"""Non-destructive painting on the mesh preview. No flow fields are used."""
from __future__ import annotations

import threading
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.lines import Line2D

from .local_refine import is_hybrid_cblock
from .mesh_brush import Stroke, paint_mesh


class MeshBrush:
    def __init__(self, app, parent, quality_panel):
        self.app = app
        self.canvas = app.mesh_canvas
        self.active = tk.BooleanVar(app)
        self.radius = tk.StringVar(app, "0.04")
        self.factor = tk.StringVar(app, "2")
        panel = self.panel = ttk.Frame(parent)
        panel.pack(side="top", fill="x", before=quality_panel, padx=4, pady=2)
        self.toggle = ttk.Checkbutton(panel, text="Кисть сгущения", variable=self.active,
                                      command=self._toggle, state="disabled")
        size = ttk.Frame(panel)
        ttk.Label(size, text="Радиус, c").pack(side="left")
        ttk.Entry(size, textvariable=self.radius, width=6).pack(side="left", padx=(4, 6))
        factor = ttk.Frame(panel)
        ttk.Label(factor, text="Сгущение, ×").pack(side="left")
        ttk.Combobox(factor, textvariable=self.factor, width=3, state="readonly",
                     values=("2", "4")).pack(side="left", padx=4)
        self.undo_button = ttk.Button(panel, text="Отменить мазок", command=self.undo)
        self.reset_button = ttk.Button(panel, text="Сбросить", command=self.reset)
        self.apply_button = ttk.Button(panel, text="Применить", command=self.apply)
        self.restore_button = ttk.Button(panel, text="Вернуть сетку", command=self.restore)
        self._tools = (self.toggle, size, factor, self.undo_button, self.reset_button,
                       self.apply_button, self.restore_button)
        self._rows = [ttk.Frame(panel) for _ in self._tools]
        self._layout = None
        panel.bind("<Configure>", self._arrange)
        self._arrange()
        self.strokes = []
        self.original = self._pending = self._drag = self._cursor = self._background = None
        self.chord = self.re = None
        self._buttons()
        for event, handler in (("draw_event", self._draw), ("button_press_event", self._press),
                               ("motion_notify_event", self._move), ("button_release_event", self._release),
                               ("figure_leave_event", self._leave)):
            self.canvas.mpl_connect(event, handler)

    def _arrange(self, event=None):
        """Wrap at control boundaries when a narrow preview or large font needs it."""
        available = self.panel.winfo_width()
        groups = [[]]
        used = 0
        for widget in self._tools if self.active.get() else (self.toggle,):
            width = widget.winfo_reqwidth() + 4
            if used and used + width > available:
                groups.append([])
                used = 0
            groups[-1].append(widget)
            used += width
        if self._layout == groups:
            return
        self._layout = groups
        for widget in self._tools:
            widget.pack_forget()
        for row in self._rows:
            row.pack_forget()
        for row, widgets in zip(self._rows, groups):
            row.pack(side="top", fill="x")
            for widget in widgets:
                widget.pack(in_=row, side="left", padx=2)
                widget.lift()

    @property
    def busy(self):
        return self._pending is not None

    def _buttons(self):
        for b in (self.undo_button, self.reset_button, self.apply_button):
            b.state(["!disabled" if self.strokes and not self.busy else "disabled"])
        self.restore_button.state(["!disabled" if self.original is not None and not self.busy else "disabled"])

    def bind_grid(self, mesh=None, re=None, chord=None):
        """Called whenever the app replaces or invalidates its preview."""
        self.original = self._pending = self._drag = self._cursor = self._background = None
        self.strokes.clear()
        self.re, self.chord = re, chord
        ok = is_hybrid_cblock(mesh) and getattr(mesh, "local_refinement", None) is None
        self.toggle.state(["!disabled" if ok else "disabled"])
        if not ok:
            self.active.set(False)
            self._arrange()
        self._buttons()

    def _toggle(self):
        self._drag = self._cursor = self._background = None
        self._arrange()
        if self.active.get():
            if editor := self.app.__dict__.get("profile_points"):
                editor.exit()
            self.app.status.set("Проведите левой кнопкой мыши по сетке. Кисть делит только внешние "
                                "треугольники. Для крупного плана выберите «След закрылка».")
        elif self.strokes:
            self.app.status.set("Мазки скрыты. Чтобы применить или сбросить их, снова включите кисть.")
        self.canvas.draw_idle()

    def _ready(self):
        app = self.app
        return (self.active.get() and not self.busy and app._mesh is not None
                and app._mesh_preview_request is None and not app.__dict__.get("_rans_job_active")
                and not (app.worker and app.worker.is_alive()) and not app.__dict__.get("_closing"))

    def _settings(self):
        try:
            radius = float(self.radius.get().strip().replace(",", "."))
            factor = int(self.factor.get())
        except ValueError:
            raise ValueError("Введите радиус в долях хорды и выберите коэффициент сгущения.") from None
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("Задайте положительный радиус кисти в долях хорды.")
        if factor not in (2, 4):
            raise ValueError("Выберите сгущение в 2 или 4 раза.")
        return radius, factor

    def _point(self, event):
        axes = self.canvas.figure.axes
        if (not self._ready() or not axes or event.inaxes is not axes[0]
                or event.xdata is None or event.ydata is None
                or getattr(self.canvas.toolbar, "mode", None)):
            return None
        return float(event.xdata), float(event.ydata)

    def _press(self, event):
        if event.button != 1:
            return
        pt = self._point(event)
        if pt is None:
            return
        try:
            radius, factor = self._settings()
        except ValueError as exc:
            messagebox.showerror("Кисть сгущения", str(exc), parent=self.app)
            return
        self._cursor = None
        self._drag = ([pt], radius, factor)
        self._blit()

    def _move(self, event):
        pt = self._point(event)
        if pt is None and not self._cursor and not self._drag:
            return
        self._cursor = None
        if pt is not None:
            if self._drag:
                path, radius, _ = self._drag
                if pt != path[-1]:
                    path.append(pt)
            else:
                try:
                    radius, _ = self._settings()
                except ValueError:
                    return
            self._cursor = pt, radius
        elif self._drag:
            self._release(event)
        self._blit()

    def _release(self, event):
        if not self._drag:
            return
        path, radius, factor = self._drag
        self._drag = self._cursor = None
        if self._ready():
            pt = self._point(event)
            if pt and pt != path[-1]:
                path.append(pt)
            self.strokes.append(Stroke(tuple(path), radius, factor))
            self._selection_changed()

    def _leave(self, event):
        self._release(event)
        self._cursor = None
        self._blit()

    def _selection_changed(self):
        self._buttons()
        self._blit()
        self.app.status.set(f"Мазков — {len(self.strokes)}. " +
                            ("Для изменения сетки нажмите «Применить»." if self.strokes else "Выделение сброшено."))

    def undo(self):
        if self.strokes and self._ready():
            self.strokes.pop()
            self._selection_changed()

    def reset(self):
        if self._ready():
            self.strokes.clear()
            self._selection_changed()

    def _draw(self, event):
        # Cache the mesh once per redraw. Dragging only repaints the overlay.
        self._background = None
        if self.active.get() and self.canvas.figure.axes:
            self._background = self.canvas.copy_from_bbox(self.canvas.figure.bbox)
            self._overlay()

    def _blit(self):
        if not self.active.get() or self._background is None:
            return
        self.canvas.restore_region(self._background)
        self._overlay()
        self.canvas.blit()

    def _overlay(self):
        fig = self.canvas.figure
        if not fig.axes or not self.chord:
            return
        ax = fig.axes[0]
        scale = abs(ax.transData.get_matrix()[0, 0]) * self.chord * 72. / fig.dpi

        # A radius larger than the axes diagonal already covers the full view.
        max_size = 2 * np.hypot(ax.bbox.width, ax.bbox.height) * 72. / fig.dpi
        center = "#91dcff" if self.app.dark_theme.get() else "#0054b5"

        def line(points, **kwargs):
            artist = Line2D(*np.asarray(points).T, transform=ax.transData, **kwargs)
            artist.set_figure(fig)
            artist.set_clip_box(ax.bbox)
            ax.draw_artist(artist)

        def paint(path, radius):
            for size, alpha in ((2., .20), (1., .30)):
                width = min(max_size, max(1., size * radius * scale))
                line(path, color="#008ef5", lw=width, alpha=alpha, solid_capstyle="round",
                     solid_joinstyle="round", marker="o" if len(path) == 1 else None, ms=width, mew=0)
            line(path, color=center, lw=1.3, marker="o" if len(path) == 1 else None, ms=3)

        for s in self.strokes:
            paint(s.points, s.radius)
        if self._drag:
            paint(*self._drag[:2])
        if self._cursor:
            pt, radius = self._cursor
            if 2 * scale * radius <= max_size:
                line([pt], marker="o", ms=max(2., 2 * scale * radius), mfc="none", mec=center, mew=1.5)

    def apply(self):
        app = self.app
        if not self.strokes or not self._ready() or app._invalidate_stale_mesh() is None or not app._mesh:
            return
        current = app._mesh
        selection = tuple(self.strokes)
        chord = self.chord
        token = self._pending = object()
        self.toggle.state(["disabled"])
        self._buttons()
        app.status.set("Сгущаю внешние треугольники и проверяю качество…")

        def job():
            try:
                mesh = paint_mesh(current[1], selection, chord=chord)
            except Exception as exc:  # noqa: BLE001 — no partial preview on failure
                app.q.put(("mesh_brush", token, current, None, str(exc)))
            else:
                app.q.put(("mesh_brush", token, current, mesh, None))

        threading.Thread(target=job, daemon=True).start()

    def finish(self, token, current, mesh, reason):
        app = self.app
        if self._pending is not token:
            return
        self._pending = None
        self.toggle.state(["!disabled"])
        self._buttons()
        if (app._mesh is not current or app._mesh_preview_request is not None
                or current[0] != app._invalidate_stale_mesh() or app.__dict__.get("_closing")):
            return
        if mesh is None:
            reason = reason or "Не удалось построить сетку."
            app.status.set("Кисть не применена. Исходная сетка сохранена.")
            messagebox.showerror("Кисть сгущения", reason + "\nИсходная сетка сохранена.", parent=app)
            return
        if not self._ready():
            app.status.set("Предпросмотр не изменён. Примените мазки после завершения расчёта.")
            return
        self._replace(mesh, self.original if self.original is not None else current[1])
        report = mesh.brush_refinement
        app.status.set(f"Кисть применена. Ячеек {report['old_cells']:,} → {mesh.n_cells:,}. "
                       "Пристеночные ряды сохранены.".replace(",", " "))

    def restore(self):
        if not self._ready() or self.app._invalidate_stale_mesh() is None:
            return
        if self.original is not None:
            self._replace(self.original, None)

    def _replace(self, mesh, original):
        app = self.app
        ax = self.canvas.figure.axes[0]
        bounds = ax.get_xlim(), ax.get_ylim()
        app._set_mesh(app._mesh[0], mesh, self.re, self.chord)
        self.original = original
        self._buttons()
        ax = self.canvas.figure.axes[0]
        ax.set_xlim(bounds[0])
        ax.set_ylim(bounds[1])
        self.canvas.draw_idle()

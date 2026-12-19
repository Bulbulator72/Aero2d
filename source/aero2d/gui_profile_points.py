"""Stage refinements on the current RANS contour without editing source files."""
from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

from .profile_points import closest_segment, profile_key, subdivided


class ProfilePoints:
    def __init__(self, app, parent, *, grid_row=5):
        self.app = app
        self.active = tk.BooleanVar(app, False)
        self.parts = tk.StringVar(app, "2")
        self.selected = {}
        self.base = None
        self.overrides = None   # (fingerprint of effective source geometry, refined geometry)
        self.history = []
        self.artists = []
        self.hover = None
        self.hover_line = None
        self.hover_background = None
        self.marks = []
        self.toolbar = row = ttk.Frame(parent)
        row.grid(row=grid_row, column=0, columnspan=2, sticky="w", pady=(3, 1))
        ttk.Checkbutton(row, text="Точки контура", variable=self.active, command=self.toggle).pack(side="left")
        ttk.Label(row, text="Частей:").pack(side="left", padx=(7, 1))
        ttk.Combobox(row, textvariable=self.parts, values=("2", "3", "4"), width=3, state="readonly").pack(side="left")
        self.apply_button = ttk.Button(row, text="Применить точки", command=self.apply)
        self.apply_button.pack(side="left", padx=4)
        self.undo_button = ttk.Button(row, text="Отменить точки", command=self.undo)
        self.undo_button.pack(side="left")
        self.refresh()
        app.mesh_canvas.mpl_connect("button_press_event", self.click)
        app.mesh_canvas.mpl_connect("motion_notify_event", self.motion)
        app.mesh_canvas.mpl_connect("axes_leave_event", self.leave)
        app.mesh_canvas.mpl_connect("figure_leave_event", self.leave)
        app.mesh_canvas.mpl_connect("draw_event", self.cache_hover_background)

    def refresh(self):
        self.apply_button.state(["!disabled" if self.selected else "disabled"])
        self.undo_button.state(["!disabled" if self.history else "disabled"])

    def current(self, af):
        if self.overrides and self.overrides[0] == profile_key(af):
            return self.overrides[1]
        return af

    def busy(self):
        a = self.app
        return bool(a.__dict__.get("_closing") or a.__dict__.get("_rans_job_active")
                    or a._mesh_preview_request is not None or (a.worker and a.worker.is_alive())
                    or a.mesh_brush.busy)

    def exit(self):
        self.active.set(False)
        self.base = None
        self.hover = None
        self.selected.clear()
        self.refresh()
        self.repaint()

    def invalidate(self):
        self.exit()
        self.artists.clear()

    def toggle(self):
        a = self.app
        if not self.active.get():
            self.exit()
            return
        if self.busy() or a._mesh is None or a.method.get() != "rans":
            self.exit()
            a.status.set("Для правки контура сначала постройте сетку RANS и дождитесь её окончания.")
            return
        try:
            els, _, _, opts, _, sig = a._mesh_inputs()
            if opts.n_surface != 0:
                raise ValueError("Установите «точек на сторону (осн. эл.)» = 0 и постройте сетку заново: "
                                 "иначе равномерное перераспределение удалит ручные точки.")
            if getattr(opts, "transition_refine", False):
                raise ValueError("Сначала выключите сгущение сетки у точки перехода: оно заново распределяет точки.")
            if a._mesh[0] != sig:
                raise ValueError("Постройте предпросмотр для текущих параметров сетки.")
            self.base = a.get_config()
        except (ValueError, OSError) as exc:
            self.exit()
            messagebox.showinfo("Точки контура", str(exc), parent=a)
            return
        if a.mesh_brush.active.get():
            a.mesh_brush.active.set(False)
            a.mesh_brush._toggle()
        a.status.set("Наведите на голубой контур: выбранный отрезок подсветится белым. "
                     "Щелчок добавляет метку, повторный щелчок снимает её. Лупа должна быть выключена.")
        self.repaint()

    def can_pick(self, event):
        a = self.app
        axes = a.mesh_fig.axes
        return (self.active.get() and self.base is not None and not self.busy()
                and bool(axes) and event.inaxes is axes[0]
                and not getattr(a.mesh_canvas.toolbar, "mode", None))

    def pick_at(self, event):
        return closest_segment(self.base, (event.x, event.y), event.inaxes.transData.transform)

    def segment(self, pick):
        b, i = pick
        bodies = self.base if isinstance(self.base, list) else [self.base]
        p = bodies[b].coords()
        return p[[i, (i+1) % len(p)]]

    def set_hover(self, pick):
        if pick == self.hover:
            return
        self.hover = pick
        self.draw_hover()
        canvas = self.app.mesh_canvas
        line = self.hover_line
        if line is not None and self.hover_background is not None:
            ax = line.axes
            rendered_ax, extent, background = self.hover_background
            if ax is rendered_ax and extent == self.view(ax) and ax in self.app.mesh_fig.axes:
                canvas.restore_region(background)
                self.paint_hover(ax)
                canvas.blit(ax.bbox)
                return
        canvas.draw_idle()

    @staticmethod
    def view(ax):
        return ax.get_xlim(), ax.get_ylim(), tuple(ax.bbox.bounds)

    def paint_hover(self, ax):
        if self.hover is not None:
            ax.draw_artist(self.hover_line)
            for mark in self.marks:
                ax.draw_artist(mark)

    def cache_hover_background(self, event):
        line = self.hover_line
        canvas = event.canvas
        self.hover_background = None
        if line is not None and line.get_animated() and line.axes in self.app.mesh_fig.axes:
            ax = line.axes
            self.hover_background = (ax, self.view(ax), canvas.copy_from_bbox(ax.bbox))
            self.paint_hover(ax)

    def draw_hover(self):
        if self.hover_line is None:
            return
        if self.hover is None:
            self.hover_line.set_data([], [])
        else:
            self.hover_line.set_data(*self.segment(self.hover).T)

    def motion(self, event):
        self.set_hover(self.pick_at(event) if self.can_pick(event) else None)

    def leave(self, event):
        self.set_hover(None)

    def click(self, event):
        if event.button != 1 or not self.can_pick(event):
            return
        a = self.app
        pick = self.pick_at(event)
        self.set_hover(pick)
        if pick is None:
            a.status.set("Подведите курсор к голубой линии. Если её не видно, немного отдалите сетку.")
            return
        if pick in self.selected:
            self.selected.pop(pick)
        elif len(self.selected) < 100:
            self.selected[pick] = int(self.parts.get())
        else:
            a.status.set("Выбрано 100 отрезков. Примените точки, прежде чем выбирать следующие.")
            return
        self.refresh()
        self.repaint()
        a.status.set(f"Выбрано отрезков: {len(self.selected)}. Нажмите «Применить точки», чтобы перестроить сетку.")

    def overlay(self, ax):
        from matplotlib.patheffects import Stroke, Normal

        self.artists.clear()
        self.hover_line = None
        self.hover_background = None
        self.marks.clear()
        if not self.active.get() or self.base is None:
            return
        outline = [Stroke(linewidth=3.4, foreground="#203645"), Normal()]
        bodies = self.base if isinstance(self.base, list) else [self.base]
        for body in bodies:
            p = body.coords()
            closed = np.vstack((p, p[0]))
            self.artists.extend(ax.plot(*closed.T, color="#43deff", lw=1.3, marker=".", ms=3,
                                       path_effects=outline, zorder=7, scalex=False, scaley=False))
        self.hover_line, = ax.plot([], [], color="white", lw=3, zorder=8, scalex=False, scaley=False,
                                   animated=bool(self.app.mesh_canvas.supports_blit),
                                   path_effects=[Stroke(linewidth=5, foreground="#17405d"), Normal()])
        self.artists.append(self.hover_line)
        self.draw_hover()
        for pick, n in self.selected.items():
            p, q = self.segment(pick)
            t = np.arange(1, n, dtype=float)[:, None] / n
            marks = p + t * (q-p)
            mark, = ax.plot(*marks.T, linestyle="none", marker="o", ms=7, mfc="#ffd400",
                            mec="#242424", zorder=9, scalex=False, scaley=False)
            self.marks.append(mark)
            self.artists.append(mark)

    def repaint(self):
        for artist in self.artists:
            if artist.axes is not None and artist in artist.axes.lines:
                artist.remove()
        self.artists.clear()
        axes = self.app.mesh_fig.axes
        if axes:
            self.overlay(axes[0])
            self.app.mesh_canvas.draw_idle()

    def apply(self):
        a = self.app
        if self.busy() or not self.selected or self.base is None:
            return
        try:
            current = a.get_config()
            opts = a._mesh_inputs()[3]
            if (profile_key(current) != profile_key(self.base) or opts.n_surface != 0
                    or getattr(opts, "transition_refine", False)):
                raise ValueError("Профиль или настройки изменились. Перестройте сетку перед правкой.")
            selected = {}
            for (body, segment), n in self.selected.items():
                selected.setdefault(body, {})[segment] = tuple(i / n for i in range(1, n))
            refined = subdivided(current, selected)
            orig = a._get_config_original()
            if isinstance(refined, list):
                from .contour_checks import check_contours
                check_contours(refined)
        except (ValueError, OSError) as exc:
            messagebox.showinfo("Точки контура", str(exc), parent=a)
            return
        key = profile_key(orig)
        if self.overrides and self.overrides[0] != key:
            self.history.clear()
        self.history.append((key, self.overrides if self.overrides and self.overrides[0] == key else None))
        self.overrides = key, refined
        self.rebuild()

    def undo(self):
        if self.busy() or not self.history:
            return
        key, previous = self.history[-1]
        try:
            if key != profile_key(self.app._get_config_original()):
                raise ValueError("Отмена относится к другому профилю. Сначала вернитесь к нему.")
        except (ValueError, OSError) as exc:
            messagebox.showinfo("Точки контура", str(exc), parent=self.app)
            return
        self.history.pop()
        self.overrides = previous
        self.rebuild()

    def rebuild(self):
        a = self.app
        self.exit()
        a.preview_airfoil()
        a.build_mesh_preview()

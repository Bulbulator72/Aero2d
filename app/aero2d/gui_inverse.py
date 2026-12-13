"""Редактор целевого распределения скорости на одном контуре."""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk
from matplotlib.figure import Figure
from scipy.interpolate import PchipInterpolator

from . import inverse_design
from .geometry import contour_turn_angles, normalize, read_airfoil_coordinates
from .plot_theme import ThemedCanvas


_PANEL_POINTS = 80
_COMPARISON_POINTS = 120
_BASE_COLOR = "#1f77b4"
_RESULT_COLOR = "#d9480f"
_TARGET_COLOR = "#2ca02c"


class _Cancelled(Exception):
    pass


class InverseDesignWindow(tk.Toplevel):
    def __init__(self, parent, foil, alpha, mach):
        super().__init__(parent)
        self.title(f"Обратное проектирование · {foil.name}")
        self.geometry("1060x740")
        self.minsize(790, 620)

        self.foil = foil
        self.analysis = None
        self.comparison = None
        self.result = None
        self._target_key = None
        self._dragged_knot = None
        self._job = None
        self._cancel = None
        self._poll_id = None

        self.alpha = tk.StringVar(self, value=alpha)
        self.mach = tk.StringVar(self, value=mach)
        self.side = tk.StringVar(self, value="upper")
        self.x0 = tk.StringVar(self, value="0,35")
        self.x1 = tk.StringVar(self, value="0,65")
        self.max_displacement = tk.StringVar(self, value="0,2")
        self.max_delta_cl = tk.StringVar(self, value="0,03")
        self.max_delta_cm = tk.StringVar(self, value="0,01")
        self.status = tk.StringVar(self)
        self.comparison_text = tk.StringVar(self)
        self.turn_text = tk.StringVar(self)
        self.result_text = tk.StringVar(self)
        self._build()
        self._draw()
        self._sync_controls()
        self.make_target()

    def _build(self):
        main = ttk.Frame(self, padding=8)
        main.pack(fill="both", expand=True)
        controls = ttk.Frame(main)
        controls.pack(side="left", fill="y", padx=(0, 8))

        conditions = ttk.LabelFrame(controls, text="Расчётная точка", padding=7)
        conditions.pack(fill="x", pady=(0, 8))
        self._entry(conditions, 0, "Угол атаки, °", self.alpha)
        self._entry(conditions, 1, "Число Маха", self.mach)

        target = ttk.LabelFrame(controls, text="Целевая скорость", padding=7)
        target.pack(fill="x", pady=(0, 8))
        ttk.Radiobutton(target, text="Верх", variable=self.side, value="upper").grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(target, text="Низ", variable=self.side, value="lower").grid(row=0, column=1, sticky="w")
        self._entry(target, 1, "Начало участка, x/c", self.x0)
        self._entry(target, 2, "Конец участка, x/c", self.x1)
        self.make_button = ttk.Button(target, text="Сгладить целевую кривую", command=self.make_target)
        self.make_button.grid(row=3, columnspan=2, sticky="ew", pady=(5, 0))
        self.reference_button = ttk.Button(target, text="Цель из профиля…", command=self.load_target)
        self.reference_button.grid(row=4, columnspan=2, sticky="ew", pady=(2, 0))
        ttk.Label(target, text="Перетаскивайте точки на графике скорости.", wraplength=230).grid(
            row=5, columnspan=2, sticky="w", pady=(5, 0))

        limits = ttk.LabelFrame(controls, text="Допустимые изменения", padding=7)
        limits.pack(fill="x", pady=(0, 8))
        self._entry(limits, 0, "Смещение, % хорды", self.max_displacement)
        self._entry(limits, 1, "|ΔCl|", self.max_delta_cl)
        self._entry(limits, 2, "|ΔCm|", self.max_delta_cm)

        self.solve_button = ttk.Button(controls, text="Подобрать контур", command=self.run)
        self.solve_button.pack(fill="x", pady=2)
        self.stop_button = ttk.Button(controls, text="Остановить", command=self.stop)
        self.stop_button.pack(fill="x", pady=2)
        self.save_button = ttk.Button(controls, text="Сохранить новый профиль (.dat)…", command=self.save)
        self.save_button.pack(fill="x", pady=2)
        ttk.Label(controls, textvariable=self.status, wraplength=244).pack(fill="x", pady=(8, 0))
        ttk.Label(controls, textvariable=self.comparison_text, wraplength=244).pack(fill="x", pady=(8, 0))
        ttk.Label(controls, textvariable=self.turn_text, wraplength=244).pack(fill="x", pady=(8, 0))
        ttk.Label(controls, textvariable=self.result_text, wraplength=244).pack(fill="x", pady=(8, 0))

        plots = ttk.Frame(main)
        plots.pack(side="left", fill="both", expand=True)
        figure = Figure(figsize=(7, 6), dpi=100, layout="constrained")
        grid = figure.add_gridspec(3, 1, height_ratios=(0.8, 1.5, 1.1))
        self.geometry_axis = figure.add_subplot(grid[0])
        self.speed_axis = figure.add_subplot(grid[1])
        self.pressure_axis = figure.add_subplot(grid[2], sharex=self.speed_axis)
        self.canvas = ThemedCanvas(figure, master=plots)
        self.toolbar = NavigationToolbar2Tk(self.canvas, plots)
        self.toolbar.update()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.set_dark(self.master.dark_theme.get())
        self.canvas.mpl_connect("button_press_event", self._press_knot)
        self.canvas.mpl_connect("motion_notify_event", self._move_knot)
        self.canvas.mpl_connect("button_release_event", self._release_knot)
        for field in (self.alpha, self.mach, self.side, self.x0, self.x1):
            field.trace_add("write", self._conditions_changed)

    @staticmethod
    def _entry(parent, row, label, variable):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=2)
        ttk.Entry(parent, width=8, textvariable=variable).grid(row=row, column=1, sticky="e", padx=(6, 0))

    @staticmethod
    def _number(variable, label):
        try:
            value = float(variable.get().strip().replace(",", "."))
        except ValueError:
            value = np.nan
        if not np.isfinite(value):
            raise ValueError(f"Введите число в поле «{label}».")
        return value

    def _conditions(self):
        alpha = self._number(self.alpha, "Угол атаки")
        mach = self._number(self.mach, "Число Маха")
        x0 = self._number(self.x0, "Начало участка")
        x1 = self._number(self.x1, "Конец участка")
        if not 0 <= x0 < x1 <= 1:
            raise ValueError("Границы участка должны идти по возрастанию от 0 до 1.")
        return alpha, mach, self.side.get(), x0, x1

    def _conditions_changed(self, *_):
        if self._target_key is not None and self._job is None:
            self.status.set("Цель готова." if self._target_matches()
                            else "Параметры изменились. Перестройте целевую кривую.")
        self._sync_controls()

    def _target_matches(self):
        if self._target_key is None:
            return False
        try:
            return self._conditions() == self._target_key
        except ValueError:
            return False

    def _sync_controls(self):
        busy = self._job is not None
        target_ready = not busy and self._target_matches()
        self.make_button.configure(state="disabled" if busy else "normal")
        self.reference_button.configure(state="disabled" if busy else "normal")
        self.solve_button.configure(state="normal" if target_ready else "disabled")
        self.stop_button.configure(state="normal" if busy and not self._cancel.is_set() else "disabled")
        self.save_button.configure(state="normal" if target_ready and self._improved() else "disabled")

    def _improved(self):
        result = self.result
        return result is not None and result.rms_after < result.rms_before and result.max_displacement > 0

    def load_target(self):
        path = filedialog.askopenfilename(
            parent=self, title="Профиль для расчёта целевой скорости",
            filetypes=(("Координаты профиля", "*.dat *.txt *.csv"), ("Все файлы", "*.*")),
        )
        if path:
            self.make_target(path)

    def make_target(self, reference_path=None):
        if self._job is not None:
            return
        try:
            key = self._conditions()
        except ValueError as exc:
            self.status.set(str(exc))
            return
        alpha, mach, side, x0, x1 = key
        foil = self.foil
        # Участок можно менять без повторного решения при тех же α и M.
        saved = self._target_key is not None and key[:2] == self._target_key[:2]
        previous = (self.analysis, self.comparison) if saved else None

        def work(cancel, post):
            if previous is None:
                analysis = inverse_design.analyze(foil, alpha, mach, _PANEL_POINTS)
                if cancel.is_set():
                    raise _Cancelled
                comparison = inverse_design.analyze(foil, alpha, mach, _COMPARISON_POINTS)
            else:
                analysis, comparison = previous
            if reference_path:
                reference = normalize(read_airfoil_coordinates(reference_path))
                reference_analysis = inverse_design.analyze(reference, alpha, mach, _PANEL_POINTS)
                surface = getattr(reference_analysis, side)
                x = np.linspace(x0, x1, 41)
                speed = np.interp(x, surface.x, surface.speed)
                return key, analysis, comparison, x, speed, reference.name
            x, speed = inverse_design.make_target(analysis, side, x0, x1)
            return key, analysis, comparison, x, speed, None

        self._start(work, self._apply_target, "Строится целевая кривая скорости…")

    def _apply_target(self, value):
        key, self.analysis, self.comparison, self._target_x, self._base_speed, reference_name = value
        self._target_key = key
        count = min(len(self._target_x), 13)
        self._knots = np.linspace(0, len(self._target_x) - 1, count).round().astype(int)
        self._offsets = np.zeros(count)
        self._target_speed = self._base_speed.copy()
        self.result = None
        self.result_text.set("")

        _, _, side, _, _ = self._target_key
        first = getattr(self.analysis, side)
        second = getattr(self.comparison, side)
        difference = (np.interp(self._target_x, first.x, first.speed)
                      - np.interp(self._target_x, second.x, second.speed))
        self.comparison_text.set(
            f"Разбиения {_PANEL_POINTS}/{_COMPARISON_POINTS} точек на сторону\n"
            f"Макс. разница |Ue|/U∞ на участке {np.max(np.abs(difference)):.4g}"
        )
        self._show_turn()
        if not self._target_matches():
            self.status.set("Параметры изменились. Перестройте целевую кривую.")
        elif reference_name:
            self.status.set(f"Цель рассчитана на профиле «{reference_name}».")
        else:
            self.status.set("Цель готова.")
        self._draw()

    def run(self):
        if self._job is not None or not self._target_matches():
            return
        try:
            movement = self._number(self.max_displacement, "Смещение") / 100
            delta_cl = self._number(self.max_delta_cl, "|ΔCl|")
            delta_cm = self._number(self.max_delta_cm, "|ΔCm|")
            if movement <= 0 or delta_cl < 0 or delta_cm < 0:
                raise ValueError("Смещение должно быть положительным, а пределы |ΔCl| и |ΔCm| — неотрицательными.")
        except ValueError as exc:
            self.status.set(str(exc))
            return
        alpha, mach, side, _, _ = self._target_key
        foil, x, speed = self.foil, self._target_x.copy(), self._target_speed.copy()

        def work(cancel, post):
            def progress(evaluations, rms):
                if cancel.is_set():
                    raise _Cancelled
                post(f"Подбирается контур · проб {evaluations}, RMS {rms:.4g}")

            return inverse_design.optimize(
                foil, alpha, side, x, speed, mach=mach, n_side=_PANEL_POINTS,
                max_displacement=movement, max_delta_cl=delta_cl, max_delta_cm=delta_cm, progress=progress,
            )

        self._start(work, self._apply_result, "Подбирается контур…")

    def _apply_result(self, result):
        self.result = result
        self.result_text.set(
            f"RMS скорости {result.rms_before:.4g} → {result.rms_after:.4g}\n"
            f"Макс. смещение {100 * result.max_displacement:.4g} % c\n"
            f"Cl {result.before.cl:.5g} → {result.after.cl:.5g} "
            f"(Δ {result.after.cl - result.before.cl:+.4g})\n"
            f"Cm {result.before.cm:.5g} → {result.after.cm:.5g} "
            f"(Δ {result.after.cm - result.before.cm:+.4g})"
        )
        if not self._target_matches():
            self.status.set("Параметры изменились. Перестройте целевую кривую.")
        elif not self._improved():
            self.status.set("Улучшение в заданных пределах не найдено.")
        elif result.converged:
            self.status.set(f"Подбор завершён · расчётов {result.evaluations}")
        else:
            self.status.set(f"Лучший найденный контур · расчётов {result.evaluations}")
        self._show_turn()
        self._draw()

    def _show_turn(self):
        _, _, side, x0, x1 = self._target_key

        def maximum(foil):
            nose = int(np.argmin(foil.x))
            surface = slice(0, nose + 1) if side == "upper" else slice(nose, None)
            x, y = foil.x[surface], foil.y[surface]
            angle = contour_turn_angles(x, y)
            inside = (x0 <= x[1:-1]) & (x[1:-1] <= x1) & np.isfinite(angle)
            return f"{np.max(np.abs(angle[inside])):.3g}°" if inside.any() else "—"

        text = f"Макс. поворот контура на участке {maximum(self.foil)}"
        if self.result is not None:
            text += f" → {maximum(self.result.foil)}"
        self.turn_text.set(text)

    def _start(self, work, done, status):
        messages = queue.Queue()
        cancel = threading.Event()
        self._dragged_knot = None
        self._job = messages
        self._cancel = cancel
        self.status.set(status)
        self._sync_controls()

        def worker():
            try:
                result = work(cancel, lambda status: messages.put(("progress", status)))
                messages.put(("result", result))
            except _Cancelled:
                messages.put(("cancelled", None))
            except Exception as exc:
                messages.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()
        self._poll_id = self.after(80, self._poll, done)

    def _poll(self, done):
        self._poll_id = None
        while True:
            try:
                kind, value = self._job.get_nowait()
            except queue.Empty:
                self._poll_id = self.after(80, self._poll, done)
                return
            if kind == "progress":
                if not self._cancel.is_set():
                    self.status.set(value)
                continue
            cancelled = self._cancel.is_set() or kind == "cancelled"
            self._job = None
            self._cancel = None
            if cancelled:
                self.status.set("Остановлено.")
            elif kind == "error":
                self.status.set(value)
            else:
                done(value)
            self._sync_controls()
            return

    def stop(self):
        if self._cancel is not None:
            self._cancel.set()
            self.status.set("Остановка…")
            self._sync_controls()

    def destroy(self):
        if self._cancel is not None:
            self._cancel.set()
        if self._poll_id is not None:
            self.after_cancel(self._poll_id)
            self._poll_id = None
        super().destroy()

    def _draw(self):
        geometry, speed, pressure = self.geometry_axis, self.speed_axis, self.pressure_axis
        for axis in (geometry, speed, pressure):
            axis.clear()
            axis.grid(alpha=0.25)
        geometry.set_ylabel("y/c")
        geometry.set_aspect("equal", adjustable="box")
        geometry.plot(self.foil.x, self.foil.y, color=_BASE_COLOR, label="Исходный контур")
        speed.set_ylabel("|Ue|/U∞")
        pressure.set_ylabel("Cp")
        pressure.set_xlabel("x/c")
        pressure.invert_yaxis()
        speed.tick_params(labelbottom=False)
        if self._improved():
            foil = self.result.foil
            geometry.plot(foil.x, foil.y, color=_RESULT_COLOR, label="Подобранный контур")
        geometry.legend(loc="upper right", fontsize="small", ncols=2)

        if self.analysis is not None:
            self._draw_analysis(self.analysis, _BASE_COLOR, "Исходный")
            if self._improved():
                self._draw_analysis(self.result.after, _RESULT_COLOR, "Подобранный")
            _, _, side, x0, x1 = self._target_key
            geometry.axvspan(x0, x1, color=_TARGET_COLOR, alpha=0.1)
            speed.axvspan(x0, x1, color=_TARGET_COLOR, alpha=0.1)
            comparison = getattr(self.comparison, side)
            comparison_x = np.r_[x0, comparison.x[(x0 < comparison.x) & (comparison.x < x1)], x1]
            comparison_speed = np.interp(comparison_x, comparison.x, comparison.speed)
            speed.plot(comparison_x, comparison_speed, color=_BASE_COLOR, linestyle=":", linewidth=1.5,
                       label=f"{_COMPARISON_POINTS} точек на сторону")
            self._target_line, = speed.plot(self._target_x, self._target_speed, color=_TARGET_COLOR,
                                            linewidth=2, label="Цель")
            interior = self._knots[1:-1]
            self._target_markers, = speed.plot(self._target_x[interior], self._target_speed[interior],
                                               linestyle="none", marker="o", markersize=4, color=_TARGET_COLOR)
            speed.legend(loc="best", fontsize="small", ncols=2)
        self.canvas.draw_idle()

    def _draw_analysis(self, analysis, color, label):
        for side, side_label, style in (("upper", "верх", "-"), ("lower", "низ", "--")):
            surface = getattr(analysis, side)
            self.speed_axis.plot(surface.x, surface.speed, color=color, linestyle=style,
                                 label=f"{label}, {side_label}")
            self.pressure_axis.plot(surface.x, surface.cp, color=color, linestyle=style)

    def _press_knot(self, event):
        if (event.inaxes is not self.speed_axis or event.button != 1 or self.toolbar.mode
                or self._job is not None or not self._target_matches()):
            return
        points = self._knots[1:-1]
        if len(points) == 0:
            return
        positions = self.speed_axis.transData.transform(np.column_stack((self._target_x[points],
                                                                       self._target_speed[points])))
        distances = np.hypot(positions[:, 0] - event.x, positions[:, 1] - event.y)
        nearest = int(np.argmin(distances))
        if distances[nearest] <= 12:
            self._dragged_knot = nearest + 1

    def _move_knot(self, event):
        knot = self._dragged_knot
        if (knot is None or event.inaxes is not self.speed_axis
                or event.ydata is None or not np.isfinite(event.ydata)):
            return
        index = self._knots[knot]
        self._offsets[knot] = max(event.ydata, 0.0) - self._base_speed[index]
        offsets = PchipInterpolator(self._target_x[self._knots], self._offsets)(self._target_x)
        self._target_speed = np.maximum(0.0, self._base_speed + offsets)
        if self.result is not None:
            self.result = None
            self.result_text.set("")
            self._show_turn()
            self._draw()
            self._sync_controls()
        else:
            self._target_line.set_ydata(self._target_speed)
            self._target_markers.set_ydata(self._target_speed[self._knots[1:-1]])
            self.canvas.draw_idle()
        self.status.set("Целевая кривая изменена.")

    def _release_knot(self, event):
        self._dragged_knot = None

    def save(self):
        if not self._improved() or not self._target_matches() or self._job is not None:
            return
        path = filedialog.asksaveasfilename(
            parent=self, title="Сохранить новый профиль", defaultextension=".dat",
            filetypes=(("Координаты профиля", "*.dat"), ("Все файлы", "*.*")), initialfile="profile_inverse.dat",
        )
        if not path:
            return
        foil = self.result.foil
        name = " ".join(foil.name.split())
        try:
            np.savetxt(path, foil.coords(), fmt="%.17g", header=name, comments="", encoding="utf-8")
        except OSError as exc:
            messagebox.showerror("Сохранение профиля", str(exc), parent=self)
        else:
            self.status.set(f"Профиль сохранён в {path}")

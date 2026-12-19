"""Окно программы aero2d: профиль → поляра, графики, таблица, экспорт.

Запуск:  python -m aero2d.gui
"""
from __future__ import annotations

import os
import copy
import json
import queue
import tempfile
import threading
import time
import traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure  # noqa: E402
from matplotlib import colors as mpl_colors  # noqa: E402
from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk  # noqa: E402

from . import core  # noqa: E402
from .gui_theme import GuiTheme  # noqa: E402
from .plot_theme import ThemedCanvas  # noqa: E402

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]


class PlotTab:
    def __init__(self, nb, title):
        self.frame = ttk.Frame(nb)
        nb.add(self.frame, text=title)
        self.fig = Figure(figsize=(7, 5), dpi=100, layout="constrained")
        self.ax = self.fig.add_subplot(111)
        self.canvas = ThemedCanvas(self.fig, master=self.frame)
        NavigationToolbar2Tk(self.canvas, self.frame).update()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def draw(self):
        self.canvas.draw_idle()


class Tooltip:
    """Подсказка при наведении (через 0,5 с)."""

    def __init__(self, widget, text):
        self.w, self.text, self.tip, self.job = widget, text, None, None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _=None):
        self._hide()
        self.job = self.w.after(500, self._show)

    def _show(self):
        if self.tip or not self.text:
            return
        x = self.w.winfo_rootx() + 12
        y = self.w.winfo_rooty() + self.w.winfo_height() + 4
        self.tip = tk.Toplevel(self.w)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        tk.Label(self.tip, text=self.text, justify="left", wraplength=360, background="#fffbe6",
                 relief="solid", borderwidth=1, padx=6, pady=4).pack()

    def _hide(self, _=None):
        if self.job:
            self.w.after_cancel(self.job)
            self.job = None
        if self.tip:
            self.tip.destroy()
            self.tip = None


class App(tk.Tk):
    # методы в списке «Метод»: подпись → значение self.method
    METHODS_UI = [("Вязкий — панели + пограничный слой (как XFOIL)", "viscous"),
                  ("Невязкий — панели (мгновенно, без Cd)", "panel"),
                  ("Эйлер — сжимаемый, скачки (M ≥ 0,2)", "euler"),
                  ("RANS — Aero2D", "rans"),
                  ("RANS — OpenFOAM (один угол)", "openfoam")]

    def __init__(self):
        super().__init__()
        from . import __version__
        self.title(f"aero2d — аэродинамика профилей · версия {__version__}")
        self.geometry("1280x880")
        self.minsize(1000, 650)
        settings = self._read_ui_settings()
        self.dark_theme = tk.BooleanVar(self, value=settings.get("theme") == "dark")
        self._gui_theme = GuiTheme(self)
        self._init_fonts(settings)
        self.polars: list[core.Polar] = []
        self.airfoil = None
        self.q: queue.Queue = queue.Queue()
        self.worker = None
        self.stop_flag = threading.Event()
        self._build()
        self.protocol("WM_DELETE_WINDOW", self._request_close)
        self._apply_theme(save=False)
        self.preview_airfoil()
        self.after(100, self._poll)

    # ------------------------------------------------------------------ UI
    def _build(self):
        ttk.Style(self).configure("Bad.TEntry", fieldbackground="#fde2df")
        # строка состояния внизу окна (всегда видна)
        sb = ttk.Frame(self, padding=(8, 3))
        sb.pack(side="bottom", fill="x")
        self.progress = ttk.Progressbar(sb, mode="determinate", maximum=1.0, length=260)
        self.progress.pack(side="left")
        self.status = tk.StringVar(value="Готово. Выберите профиль и нажмите «Рассчитать».")
        ttk.Label(sb, textvariable=self.status, anchor="w").pack(side="left", fill="x", expand=True, padx=8)
        ttk.Separator(self, orient="horizontal").pack(side="bottom", fill="x")
        left = self._left = ttk.Frame(self, padding=8, width=470)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)                     # ширина панели не «прыгает» при смене метода
        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True)

        # --- профиль: источник в левом столбце, его поле или кнопка — в правом
        f = ttk.LabelFrame(left, text="Профиль", padding=6)
        f.pack(fill="x", pady=4)
        f.columnconfigure(1, weight=1)
        self.src = tk.StringVar(value="naca")
        self.naca = tk.StringVar(value="2412")
        self.file = tk.StringVar(value="")
        self.mfile = tk.StringVar(value="")
        self.smooth = tk.BooleanVar(value=False)
        lib = core.library()
        self._lib = dict(lib)
        self.lib_name = tk.StringVar(value=lib[0][0] if lib else "")
        rb = lambda text, val, r: ttk.Radiobutton(f, text=text, variable=self.src, value=val,
                                                 command=self.preview_airfoil).grid(row=r, column=0, sticky="w",
                                                                                    pady=1)
        rb("NACA", "naca", 0)
        e = ttk.Entry(f, textvariable=self.naca, width=12)
        e.grid(row=0, column=1, sticky="w")
        e.bind("<Return>", lambda _: (self.src.set("naca"), self.preview_airfoil()))
        e.bind("<FocusOut>", lambda _: self.preview_airfoil())
        Tooltip(e, "4 цифры (2412), модифицированный 4-значный (0012-64) или серия 16 (16-012); Enter — показать")
        rb("Из набора", "lib", 1)
        cl_ = ttk.Combobox(f, textvariable=self.lib_name, values=[n for n, _ in lib], state="readonly", width=20)
        cl_.grid(row=1, column=1, sticky="w")
        cl_.bind("<<ComboboxSelected>>", lambda _: (self.src.set("lib"), self.preview_airfoil()))
        rb("Файл координат", "file", 2)
        b_ = ttk.Button(f, text="Открыть…", command=self.open_file)
        b_.grid(row=2, column=1, sticky="w")
        Tooltip(b_, "Формат Selig или Lednicer (как на сайте UIUC, airfoiltools)")
        rb("Многоэлементный файл", "mfile", 3)
        multi_buttons = ttk.Frame(f)
        multi_buttons.grid(row=3, column=1, sticky="w")
        b_ = ttk.Button(multi_buttons, text="Открыть…", command=self.open_mfile)
        b_.pack(side="left")
        Tooltip(b_, "Элементы механизации в одном файле, блоки разделены пустой строкой или «999 999» (как в MSES)")
        self.btn_file_hinges = ttk.Button(multi_buttons, text="Оси шарниров…", command=self.open_file_hinges)
        self.btn_file_hinges.pack(side="left", padx=(4, 0))
        self.file_disp = tk.StringVar(value="")
        ttk.Label(f, textvariable=self.file_disp, foreground="#555", wraplength=300).grid(
            row=4, column=0, columnspan=2, sticky="w")
        c_ = ttk.Checkbutton(f, text="сгладить контур (измеренные координаты)", variable=self.smooth,
                             command=self.preview_airfoil)
        c_.grid(row=5, column=0, columnspan=2, sticky="w", pady=(2, 0))
        Tooltip(c_, "Шум координат у передней кромки (даже 0,1 мм) мешает расчёту пограничного слоя")
        self._control = None
        self._hinges = ()
        self._file_hinges = {}
        # --- механизация из одного профиля
        self.hl_cfg = {"flap": None, "slat": None}
        ttk.Separator(f).grid(row=6, column=0, columnspan=2, sticky="we", pady=4)
        ttk.Label(f, text="Механизация, рули").grid(row=7, column=0, sticky="w")
        ttk.Button(f, text="Настроить…", command=self.open_highlift).grid(row=7, column=1, sticky="w")
        self.hl_desc = tk.StringVar(value="нет")
        ttk.Label(f, textvariable=self.hl_desc, foreground="#555", wraplength=300).grid(
            row=8, column=0, columnspan=2, sticky="w")

        # --- метод: выбор списком; параметры — только выбранного метода
        f = ttk.LabelFrame(left, text="Метод", padding=6)
        f.pack(fill="x", pady=4)
        self.method = tk.StringVar(value="viscous")
        self.method_name = tk.StringVar(value=self.METHODS_UI[0][0])
        cm_ = ttk.Combobox(f, textvariable=self.method_name, values=[n for n, _ in self.METHODS_UI],
                           state="readonly", width=44)
        cm_.pack(fill="x")
        cm_.bind("<<ComboboxSelected>>", lambda _: self._on_method())
        Tooltip(cm_, "Вязкий — основной метод: панели + интегральный пограничный слой, переход eᴺ, Cd (как "
                     "XFOIL/XFLR5). Невязкий — мгновенно, без сопротивления. Эйлер — сжимаемый, скачки. "
                     "RANS — встроенный Aero2D или внешний OpenFOAM (один угол).")

        # --- условия расчёта: подписи слева, поля в одном столбце
        f = ttk.LabelFrame(left, text="Условия расчёта", padding=6)
        f.pack(fill="x", pady=4)
        f.columnconfigure(1, weight=1)
        self.mach = tk.StringVar(value="0")
        self.re = tk.StringVar(value="1e6")
        self.ncrit = tk.StringVar(value="9")
        self.tu = tk.StringVar(value="")
        self.xtru = tk.StringVar(value="1")
        self.xtrl = tk.StringVar(value="1")
        self.a0, self.a1, self.da = tk.StringVar(value="-4"), tk.StringVar(value="14"), tk.StringVar(value="1")
        self.cref = tk.StringVar(value="авто")
        self._cond_rows = {}

        def row(r, key, label, widgets, tip):
            lb = ttk.Label(f, text=label)
            lb.grid(row=r, column=0, sticky="w", pady=2, padx=(0, 6))
            fr_ = ttk.Frame(f)
            fr_.grid(row=r, column=1, sticky="w", pady=2)
            for w_ in widgets(fr_):
                w_.pack(side="left", padx=(0, 3))
            Tooltip(lb, tip)
            for ch_ in fr_.winfo_children():
                Tooltip(ch_, tip)
            self._cond_rows[key] = (lb, fr_)
        ent = lambda var, w=8: (lambda fr_: [ttk.Entry(fr_, textvariable=var, width=w)])
        row(0, "re", "Число Рейнольдса Re", ent(self.re, 14),
            "По опорной хорде. Можно несколько через «;» или пробел: 1e5; 3e5; 1e6 — все поляры за один запуск.")
        row(1, "mach", "Число Маха M", ent(self.mach),
            "Сжимаемость — поправкой Кармана–Цяня (вязкий и невязкий метод до M ≈ 0,6).")
        row(2, "ncrit", "Ñкрит (переход eᴺ)",
            lambda fr_: [ttk.Entry(fr_, textvariable=self.ncrit, width=6), ttk.Label(fr_, text="или Tu, %"),
                         ttk.Entry(fr_, textvariable=self.tu, width=6)],
            "Возмущённость потока: 9 — обычная аэродинамическая труба; 10–11 — малотурбулентная труба "
            "или спокойная атмосфера; 4–7 — турбулентный поток. Если задана степень турбулентности Tu, % — "
            "Ñкрит по формуле Мэка −8,43 − 2,4·ln(Tu/100): 0,07 % → 9,0; 0,1 % → 8,1; 0,3 % → 5,5; 1 % → 2,6 "
            "(пусто — Ñкрит как задан). Это Tu для модели перехода; входная турбулентность SST "
            "задаётся отдельной кнопкой в параметрах RANS.")
        row(3, "xtr", "Переход не дальше x/c",
            lambda fr_: [ttk.Label(fr_, text="верх"), ttk.Entry(fr_, textvariable=self.xtru, width=5),
                         ttk.Label(fr_, text="низ"), ttk.Entry(fr_, textvariable=self.xtrl, width=5)],
            "Принудительный переход (турбулизатор): 1 — свободный переход; 0,05 — у передней кромки. "
            "В RANS — только с моделью перехода SA-AFT (доли хорды каждого элемента от носка).")
        row(4, "alpha", "Угол атаки α, °",
            lambda fr_: [ttk.Label(fr_, text="от"), ttk.Entry(fr_, textvariable=self.a0, width=5),
                         ttk.Label(fr_, text="до"), ttk.Entry(fr_, textvariable=self.a1, width=5),
                         ttk.Label(fr_, text="шаг"), ttk.Entry(fr_, textvariable=self.da, width=4)],
            "Диапазон углов атаки поляры. Для одной точки: «от» = «до».")
        row(5, "cref", "Опорная хорда c", ent(self.cref),
            "По ней считаются Re и коэффициенты Cl = L′/(q∞·c). «авто»: 1 у профиля и у механизации, "
            "построенной из профиля; габарит по x — у многоэлементного файла.")
        from .parallel import cpu_count, auto_workers
        self.cores = tk.StringVar(value="авто")
        row(6, "cores", f"Ядер ЦП (здесь {cpu_count()})",
            lambda fr_: [ttk.Combobox(fr_, textvariable=self.cores, width=6,
                                      values=["авто"] + [str(n) for n in (1, 2, 4, 8, 12, 16, 24, 32)
                                                         if n <= cpu_count()])],
            f"Поляра делится на куски по α, куски считаются одновременно. «авто» = {auto_workers()} "
            "(все, кроме одного).")

        # --- параметры Эйлера и RANS (показываются только для этих методов)
        self.grid_name = tk.StringVar(value=list(core.GRIDS)[0])
        self.niter = tk.StringVar(value="100")
        fe = ttk.LabelFrame(left, text="Параметры метода Эйлера", padding=6)
        ttk.Label(fe, text="сетка").grid(row=0, column=0, sticky="w")
        ttk.Combobox(fe, textvariable=self.grid_name, values=list(core.GRIDS), state="readonly",
                     width=15).grid(row=0, column=1, sticky="w")
        ttk.Label(fe, text="итераций").grid(row=1, column=0, sticky="w")
        ttk.Entry(fe, textvariable=self.niter, width=6).grid(row=1, column=1, sticky="w")
        fr = ttk.LabelFrame(left, text="Параметры RANS (экспериментально)", padding=6)
        ttk.Label(fr, text="итераций на угол, не более").grid(row=0, column=0, sticky="w")
        self.rans_iter = tk.StringVar(value="400")
        ttk.Entry(fr, textvariable=self.rans_iter, width=7).grid(row=0, column=1, sticky="w")
        ttk.Label(fr, text="модель турбулентности").grid(row=1, column=0, sticky="w")
        self.turb_model = tk.StringVar(value=list(self.TURB_MODELS)[0])
        tmc = ttk.Combobox(fr, textvariable=self.turb_model, values=list(self.TURB_MODELS), state="readonly",
                           width=30)
        tmc.grid(row=1, column=1, sticky="w")
        Tooltip(tmc, "SA — полностью турбулентный слой. «SA + переход по вязкому методу» — точки перехода "
                     "при каждом угле находит вязкий метод (eᴺ, как XFOIL; Ñкрит или Tu и «переход не дальше "
                     "x/c» — из окна), до них у стенки порождение турбулентной вязкости выключено: быстро и "
                     "устойчиво (NLF(1)-0416: переход 0,42/0,61 при эксперименте 0,43/0,60). SA-AFT — переход "
                     "решает сам RANS (модель NASA, 2 уравнения): дольше, экспериментально. k-ω SST (Menter, "
                     "вариант NASA SST-V) — раньше и точнее SA предсказывает отрыв у задней кромки и Cl_max; "
                     "«k-ω SST + переход по вязкому методу» — то же с ламинарным участком до точек перехода.")
        ttk.Label(fr, text="предобусловливатель ILU(k), k").grid(row=2, column=0, sticky="w")
        self.prec_fill = tk.StringVar(value="3")
        ttk.Combobox(fr, textvariable=self.prec_fill, values=["0", "1", "2", "3", "4"], state="readonly",
                     width=3).grid(row=2, column=1, sticky="w")
        self.native_ilu = tk.BooleanVar(value=False)
        native_ilu = ttk.Checkbutton(fr, text="Нативный ILU (FP64, опытный)", variable=self.native_ilu)
        native_ilu.grid(row=3, column=0, columnspan=2, sticky="w")
        self.native_ilu_threads = tk.StringVar(value="1")
        threads_row = ttk.Frame(fr)
        threads_row.grid(row=4, column=0, columnspan=2, sticky="w")
        ttk.Label(threads_row, text="Потоков ILU:").pack(side="left", padx=(0, 6))
        from .bilu import native_ilu_thread_choices
        ilu_threads = ttk.Combobox(threads_row, values=tuple(map(str, native_ilu_thread_choices(cpu_count()))), width=4,
                                   textvariable=self.native_ilu_threads, state="disabled")
        ilu_threads.pack(side="left")
        self.local_ilu = tk.BooleanVar(value=False)
        local_ilu = ttk.Checkbutton(threads_row, text="Локальный ILU (тест)", variable=self.local_ilu,
                                    state="disabled")
        local_ilu.pack(side="left", padx=(8, 0))

        def update_ilu_controls(*_):
            enabled = self.native_ilu.get()
            ilu_threads.configure(state="readonly" if enabled else "disabled")
            local_ilu.configure(state="normal" if enabled else "disabled")
        self.native_ilu.trace_add("write", update_ilu_controls)
        Tooltip(local_ilu, "Опытный предобусловливатель: потоки ILU становятся подобластями "
                "с перекрытием в один слой ячеек. Выберите от 2 потоков. Не MPI.")
        Tooltip(ilu_threads, "Потоки только внутри нативного ILU одного угла; "
                "сетка, схема и порядок углов не меняются. Сравните 4, 8 и больше по времени итерации.")
        Tooltip(native_ilu, "Разложение и применение ILU в FP64 на CPU. Фактический режим показан "
                            "на вкладке «Невязки» и в сводке времени. При недоступной библиотеке "
                            "применяется штатный режим ILU.")
        self.coarse_start = tk.BooleanVar(value=True)
        ttk.Checkbutton(fr, text="старт на грубой сетке (если > 20 тыс. ячеек)",
                        variable=self.coarse_start).grid(row=5, column=0, columnspan=2, sticky="w")
        self.rans_parallel = tk.BooleanVar(value=False)
        cbp = ttk.Checkbutton(fr, text="углы параллельно (несколько процессов)", variable=self.rans_parallel)
        cbp.grid(row=6, column=0, columnspan=2, sticky="w")
        Tooltip(cbp, "Выключено (рекомендуется): углы по очереди — первый (ближайший к 0°) с грубой сетки, "
                     "каждый следующий — от решения соседнего угла; все ядра работают на один угол. "
                     "Включено: углы делятся на куски по числу «Ядер ЦП», каждый кусок — свой процесс со своим "
                     "стартом на грубой сетке; ядер на процесс меньше, и трудные углы считаются одновременно с "
                     "лёгкими — для RANS обычно дольше.")
        self.structured_kernel = tk.BooleanVar(value=False)
        block_kernel = ttk.Checkbutton(fr, text="Блочный расчёт потоков (опытный)",
                                        variable=self.structured_kernel)
        block_kernel.grid(row=7, column=0, columnspan=2, sticky="w")
        Tooltip(block_kernel, "Суммирование потоков и сборка градиентов по индексам структурированных "
                              "блоков. При отсутствии этих данных используется обычный расчёт.")
        ttk.Label(fr, text="сетка — вкладка «Сетка»; сходимость и шаг — «Невязки»", foreground="#555").grid(
            row=8, column=0, columnspan=2, sticky="w")
        self.sst_custom_inlet = tk.BooleanVar(value=False)
        self.sst_tu_text = tk.StringVar(value="5")
        self.sst_ratio_text = tk.StringVar(value="0.05")
        self.sst_sustaining = tk.BooleanVar(value=True)
        self.sst_inlet_label = tk.StringVar(value="Tu, μt/μ: по умолчанию…")
        self.sst_inlet_button = ttk.Button(fr, textvariable=self.sst_inlet_label,
                                           command=self.edit_sst_inlet)
        self.sst_inlet_button.grid(row=9, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        Tooltip(self.sst_inlet_button, "Входная турбулентность SST: отдельные Tu и μt/μ. "
                "Поле Tu рядом с Ñкрит относится только к модели перехода.")
        ff = ttk.LabelFrame(left, text="Параметры OpenFOAM", padding=6)
        ttk.Label(ff, text="Один угол («от»). Постройте сетку или откройте .a2d. "
                           "По кнопке ниже можно выбрать источник сетки.",
                  wraplength=414, justify="left").pack(anchor="w")
        self._method_frames = {"euler": fe, "rans": fr, "openfoam": ff}

        # --- кнопки
        f = ttk.Frame(left, padding=(0, 6))
        f.pack(fill="x")
        self.btn_run = ttk.Button(f, text="▶ Рассчитать", command=self.run)
        self.btn_run.pack(fill="x", pady=2)
        self.btn_stop = ttk.Button(f, text="■ Остановить", command=self.stop, state="disabled")
        self.btn_stop.pack(fill="x", pady=2)
        self.btn_skip = ttk.Button(f, text="⏭ Принять угол, следующий (RANS)", command=self.skip_angle,
                                   state="disabled")
        self.btn_skip.pack(fill="x", pady=2)
        mb = tk.Menu(self)
        fm = tk.Menu(mb, tearoff=0)
        fm.add_command(label="Открыть расчёты (.a2d)…", command=self.open_session)
        fm.add_command(label="Открыть автосохранение (последние расчёты)", command=self.open_autosave)
        fm.add_command(label="Сохранить расчёты с решениями RANS (.a2d)…", command=self.save_session)
        fm.add_separator()
        fm.add_command(label="Сохранить таблицу (CSV)…", command=self.save_csv)
        fm.add_command(label="Сохранить графики (PNG)…", command=self.save_png)
        fm.add_command(label="Сохранить ход невязок RANS (CSV)…", command=self.save_res_csv)
        fm.add_separator()
        fm.add_command(label="Очистить графики и таблицу", command=self.clear)
        fm.add_separator()
        fm.add_command(label="Выход", command=self._request_close)
        mb.add_cascade(label="Файл", menu=fm)
        vm = tk.Menu(mb, tearoff=0)
        vm.add_command(label="Крупнее шрифт", accelerator="Ctrl++", command=lambda: self.set_font_scale(+1))
        vm.add_command(label="Мельче шрифт", accelerator="Ctrl+−", command=lambda: self.set_font_scale(-1))
        vm.add_command(label="Обычный размер", accelerator="Ctrl+0", command=lambda: self.set_font_scale(0))
        vm.add_separator()
        vm.add_checkbutton(label="Тёмная тема", variable=self.dark_theme, command=self._apply_theme)
        mb.add_cascade(label="Вид", menu=vm)
        rm = tk.Menu(mb, tearoff=0)
        rm.add_command(label="Добавить углы к выбранному расчёту…", command=self.add_rans_angles)
        rm.add_command(label="Локальное сгущение RANS (эксперимент)…", command=self.refinement_dialog)
        rm.add_command(label="Отчёт о сгущении RANS…", command=self.saved_comparison_report)
        rm.add_command(label="Параметры сетки расчёта…", command=self.show_result_mesh_options)
        rm.add_command(label="y⁺ по полю RANS…", command=self.show_wall_yplus)
        rm.add_command(label="Диагностика сетки расчёта…", command=self.show_result_mesh_diagnostics)
        rm.add_command(label="OpenFOAM: один угол…", command=self.open_openfoam_dialog)
        from .gui_wing import WingWindow
        rm.add_command(label="3D — OpenFOAM (эксперимент)", command=lambda: WingWindow(self))
        rm.add_command(label="Открыть результат OpenFOAM…", command=self.open_openfoam_result)
        rm.add_command(label="Импорт сетки Fluent…", command=self.import_fluent_preview)
        rm.add_command(label="Экспорт сетки расчёта во Fluent…", command=self.export_result_fluent_mesh)
        rm.add_command(label="Шарнирные моменты…", command=self.hinge_results_dialog)
        rm.add_separator()
        rm.add_command(label="Переименовать расчёт…", command=self.rename_result)
        rm.add_command(label="Удалить выбранные точки…", command=self.delete_selected_points)
        rm.add_command(label="Удалить выбранный расчёт…", command=self.delete_selected_results)
        rm.add_separator()
        rm.add_command(label="Отменить последнее изменение", command=self.undo_result_edit)
        mb.add_cascade(label="Расчёты", menu=rm)
        dm = tk.Menu(mb, tearoff=0)
        dm.add_command(label="Обратное проектирование…", command=self.open_inverse_design)
        mb.add_cascade(label="Проектирование", menu=dm)
        for k in ("<Control-plus>", "<Control-equal>", "<Control-KP_Add>"):
            self.bind_all(k, lambda _: self.set_font_scale(+1))
        for k in ("<Control-minus>", "<Control-KP_Subtract>"):
            self.bind_all(k, lambda _: self.set_font_scale(-1))
        self.bind_all("<Control-Key-0>", lambda _: self.set_font_scale(0))
        self.config(menu=mb)
        self._buttons_frame = f
        Tooltip(self.btn_run, "Ctrl+Enter")
        Tooltip(self.btn_stop, "Esc")
        self.bind_all("<Control-Return>", lambda _: self.run())
        self.bind_all("<Escape>", lambda _: self.stop() if self.worker and self.worker.is_alive() else None)


        # --- вкладки
        nb = ttk.Notebook(right)
        nb.pack(fill="both", expand=True)
        self.t_geo = PlotTab(nb, "Профиль")
        self._build_mesh_tab(nb)
        self.t_cl = PlotTab(nb, "Cl(α)")
        self.t_cd = PlotTab(nb, "Cd")
        self.t_cm = PlotTab(nb, "Cm, Ch")
        self.t_cp = PlotTab(nb, "Cp")
        bar = ttk.Frame(self.t_cp.frame)
        bar.pack(side="top", fill="x", before=self.t_cp.canvas.get_tk_widget())
        ttk.Label(bar, text="  α, °: ").pack(side="left")
        self.cp_alpha = tk.StringVar()
        self.cb_alpha = ttk.Combobox(bar, textvariable=self.cp_alpha, width=8, state="readonly")
        self.cb_alpha.pack(side="left")
        self.cb_alpha.bind("<<ComboboxSelected>>", lambda _: self.plot_cp())
        self.t_bl = PlotTab(nb, "Погр. слой")
        bar = ttk.Frame(self.t_bl.frame)
        bar.pack(side="top", fill="x", before=self.t_bl.canvas.get_tk_widget())
        ttk.Label(bar, text="  α, °: ").pack(side="left")
        self.cb_alpha_bl = ttk.Combobox(bar, textvariable=self.cp_alpha, width=8, state="readonly")
        self.cb_alpha_bl.pack(side="left")
        self.cb_alpha_bl.bind("<<ComboboxSelected>>", lambda _: (self.plot_cp(), self.plot_bl()))
        self.cb_alpha.bind("<<ComboboxSelected>>", lambda _: (self.plot_cp(), self.plot_bl()))
        # поле течения
        self.t_fl = PlotTab(nb, "Поле течения")
        bar = ttk.Frame(self.t_fl.frame)
        bar.pack(side="top", fill="x", before=self.t_fl.canvas.get_tk_widget())
        ttk.Label(bar, text="  расчёт: ").pack(side="left")
        self.fl_polar = tk.StringVar()
        self.cb_fl_polar = ttk.Combobox(bar, textvariable=self.fl_polar, width=34, state="readonly")
        self.cb_fl_polar.pack(side="left")
        self.cb_fl_polar.bind("<<ComboboxSelected>>", self._field_selection_changed)
        ttk.Button(bar, text="Имя…", command=lambda: self.rename_result(from_field=True)).pack(side="left", padx=3)
        ttk.Label(bar, text="  α, °: ").pack(side="left")
        self.cb_alpha_fl = ttk.Combobox(bar, textvariable=self.cp_alpha, width=8, state="readonly")
        self.cb_alpha_fl.pack(side="left")
        self.cb_alpha_fl.bind("<<ComboboxSelected>>", lambda _: self._clear_field_display())
        bar = ttk.Frame(self.t_fl.frame)
        bar.pack(side="top", fill="x", before=self.t_fl.canvas.get_tk_widget())
        ttk.Label(bar, text="  величина: ").pack(side="left")
        self.fl_qty = tk.StringVar(value="Давление Cp")
        cq = ttk.Combobox(bar, textvariable=self.fl_qty,
                          values=["Давление Cp", "Скорость |V|/V∞", "Число Маха (RANS)",
                                  "Вихревая вязкость μt/μ∞ (RANS)", "Переменная SA ν̃/ν∞ (RANS, SA)",
                                  "Энергия турбулентности k/V∞² (RANS, SST)",
                                  "Удельная диссипация ω·c/V∞ (RANS, SST)", *self.RESIDUAL_MAPS,
                                  "Нет (только линии тока)"],
                          state="readonly", width=34)
        self._field_qty_box = cq
        self._native_field_quantities = list(cq["values"])
        cq.pack(side="left")
        Tooltip(cq, "μt/μ∞ — для обеих моделей турбулентности (SA: ρν̃·fv1, SST: ρk/ω). "
                    "ν̃ — только SA. k и ω — только k-ω SST. ω показана в логарифмической шкале.\n"
                    "Для невязки доступны итоговое поле и окно принятых итераций. "
                    "Колебания — размах без крайних значений в процентах от медианы. "
                    "Метки показывают ячейки с высокой устойчиво колеблющейся невязкой. "
                    "Карта до сгущения доступна на исходной сетке эксперимента.")
        cq.bind("<<ComboboxSelected>>", lambda _: self._redraw_field())
        ttk.Label(bar, text="   область: ").pack(side="left")
        from .field import REGIONS
        self.fl_reg = tk.StringVar(value=list(REGIONS)[0])
        region = ttk.Combobox(bar, textvariable=self.fl_reg, values=list(REGIONS), state="readonly", width=20)
        region.pack(side="left")
        region.bind("<<ComboboxSelected>>", lambda _: self._refresh_openfoam_field())
        self.fl_lines = tk.BooleanVar(value=True)
        self._field_lines_box = ttk.Checkbutton(bar, text="линии тока Aero2D", variable=self.fl_lines,
                                                command=self._redraw_field)
        self._field_lines_box.pack(side="left", padx=6)
        ttk.Button(bar, text="Построить", command=self.plot_field).pack(side="left", padx=6)
        b_ = ttk.Button(bar, text="Анимация по времени (GIF, RANS)…", command=self.animate_dialog)
        b_.pack(side="left", padx=6)
        Tooltip(b_, "Нестационарный расчёт RANS от выбранной точки поляры RANS и ролик поля течения. "
                    "Вязкий и панельный методы стационарные — у них поле строится кнопкой «Построить».")
        b_ = ttk.Button(bar, text="Сохранить картинку…", command=self.save_field_png)
        b_.pack(side="left", padx=6)
        Tooltip(b_, "Картинка поля течения для отчёта: PNG 300 dpi (или SVG/PDF — векторный формат)")
        livebar = ttk.Frame(self.t_fl.frame)
        livebar.pack(side="top", fill="x", before=self.t_fl.canvas.get_tk_widget())
        from .gui_openfoam_live import LiveField
        self.of_live = LiveField(self, livebar)
        self._field_cache = {}
        self._build_res_tab(nb)
        # таблица
        tf = ttk.Frame(nb)
        nb.add(tf, text="Таблица")
        self.t_table_frame = tf
        tb_ = ttk.Frame(tf)
        tb_.pack(side="top", fill="x")
        ttk.Label(tb_, text="  Cl = L′/(q∞·c), Cd = D′/(q∞·c), Cm = M′/(q∞·c²) — на единицу размаха "
                  "(S = c·1), c — опорная хорда (см. «Примечания»).", foreground="#555").pack(side="left")
        ttk.Button(tb_, text="Размерные силы…", command=self.forces_dialog).pack(side="right", padx=4, pady=2)
        b_ = ttk.Button(tb_, text="Удалить несошедшиеся", command=self.drop_bad_points)
        b_.pack(side="right", padx=4, pady=2)
        Tooltip(b_, "Убрать из выбранного расчёта точки, которые не сошлись (красные строки): "
                    "выберите в таблице строку расчёта или любую его точку")
        b_ = ttk.Button(tb_, text="Сохранить в CSV (Excel)…", command=self.save_csv)
        b_.pack(side="right", padx=4, pady=2)
        Tooltip(b_, "Все расчёты из таблицы: α, Cl, Cd, Cm, переход и т. д.; открывается в Excel. "
                    "Графики — меню «Файл → Сохранить графики (PNG)»")
        edits = ttk.Frame(tf)
        edits.pack(side="top", fill="x", pady=(0, 3))
        ttk.Button(edits, text="Переименовать расчёт…", command=self.rename_result).grid(row=0, column=0, sticky="w", padx=4)
        ttk.Button(edits, text="Удалить выбранные точки…", command=self.delete_selected_points).grid(row=0, column=1, sticky="w", padx=4)
        ttk.Button(edits, text="Шарнирные моменты…", command=self.hinge_results_dialog).grid(
            row=0, column=2, sticky="w", padx=4)
        ttk.Button(edits, text="Удалить расчёт…", command=self.delete_selected_results).grid(row=1, column=0, sticky="w", padx=4)
        ttk.Button(edits, text="Cd по элементам…", command=self.openfoam_wall_drag_dialog).grid(
            row=1, column=2, sticky="w", padx=4)
        self.btn_undo_results = ttk.Button(edits, text="Отменить изменение", command=self.undo_result_edit,
                                           state="disabled")
        self.btn_undo_results.grid(row=1, column=1, sticky="w", padx=4)
        # расчёт — строка-заголовок группы (свернуть/развернуть), под ней его углы атаки
        cols = ("alpha", "cl", "cd", "cdf", "cm", "ch", "xu", "xl", "ok")
        self.table = ttk.Treeview(tf, columns=cols, show="tree headings", selectmode="extended")
        self.table.bind("<Delete>", lambda _: self.delete_selected_points())
        self.table.bind("<F2>", lambda _: self.rename_result())
        self.result_menu = tk.Menu(self.table, tearoff=0)
        self.result_menu.add_command(label="Добавить углы…", command=self.add_rans_angles)
        self.result_menu.add_command(label="Локальное сгущение RANS (эксперимент)…", command=self.refinement_dialog)
        self.result_menu.add_command(label="Отчёт о сгущении RANS…", command=self.saved_comparison_report)
        self.result_menu.add_command(label="y⁺ по полю RANS…", command=self.show_wall_yplus)
        self.result_menu.add_command(label="Диагностика сетки расчёта…", command=self.show_result_mesh_diagnostics)
        self.result_menu.add_command(label="Экспорт сетки расчёта во Fluent…", command=self.export_result_fluent_mesh)
        self.result_menu.add_command(label="Переименовать расчёт…", command=self.rename_result)
        self.result_menu.add_command(label="Удалить выбранные точки…", command=self.delete_selected_points)
        self.result_menu.add_command(label="Удалить расчёт…", command=self.delete_selected_results)
        self.table.bind("<Button-3>", self._result_context_menu)
        self.table.heading("#0", text="Расчёт")
        self.table.column("#0", width=260, stretch=True)
        for c, t, w in zip(cols, ["α, °", "Cl", "Cd", "Cd трения", "Cm", "Ch", "x/c перехода, верх",
                                  "x/c перехода, низ", "Статус"], [55, 75, 80, 80, 75, 75, 145, 145, 145]):
            self.table.heading(c, text=t)
            self.table.column(c, width=w, anchor="e", stretch=False)
        self._table_widths = dict(zip(("#0",) + cols, (260, 55, 75, 80, 80, 75, 75, 145, 145, 145)))
        self.table.tag_configure("bad", foreground="#b03a2e")
        self.table.tag_configure("group", font="BoldFont")
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=sb.set)
        self.table.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        # примечания
        nf = ttk.Frame(nb)
        nb.add(nf, text="Примечания")
        self.notes = tk.Text(nf, wrap="word", height=10)
        self.notes.pack(fill="both", expand=True)
        self.nb = nb
        self.turb_model.trace_add("write", lambda *_: self._on_method())
        self.cp_alpha.trace_add("write", lambda *_: self._clear_field_display())
        self.fl_reg.trace_add("write", lambda *_: self._clear_field_display())
        for var in (self.src, self.naca, self.file, self.mfile, self.lib_name, self.smooth,
                    self.method, self.re, self.cref, self.mach, self.a0, self.a1, self.da,
                    self.ncrit, self.tu, self.xtru, self.xtrl, self.turb_model, self.mesh_gen,
                    self.mesh_wake, self.mesh_tr, self.mesh_corner_fan,
                    self.mesh_structured_divisions, *self.mesh_vars.values()):
            var.trace_add("write", self._schedule_mesh_input_check)
        self._on_method()
        self.replot()                                  # пустые графики — с подсказкой, что делать
        self.set_font_scale(None)                      # сохранённый размер шрифта — и для панелей, графиков

    # ------------------------------------------------------------- профиль
    def open_inverse_design(self):
        from .geometry import normalize, read_airfoil_coordinates
        from .gui_inverse import InverseDesignWindow

        window = getattr(self, "_inverse_window", None)
        if window is not None and window.winfo_exists():
            window.lift()
            return
        source = self.src.get()
        try:
            if source == "mfile" or self.hl_cfg["flap"] or self.hl_cfg["slat"]:
                raise ValueError("Выберите профиль с одним контуром и отключите механизацию.")
            if source in ("file", "lib"):
                path = self.file.get() if source == "file" else self._lib[self.lib_name.get()]
                if not path:
                    raise ValueError("Выберите файл координат профиля.")
                foil = normalize(read_airfoil_coordinates(path))
            else:
                foil = self.get_airfoil()
        except (OSError, ValueError, KeyError) as exc:
            messagebox.showerror("Обратное проектирование", str(exc), parent=self)
            return
        self._inverse_window = InverseDesignWindow(self, foil, self.a0.get(), self.mach.get())
        self.set_font_scale(None)

    def open_file(self):
        p = filedialog.askopenfilename(title="Файл координат профиля",
                                       filetypes=[("Координаты профиля", "*.dat *.txt *.csv"), ("Все файлы", "*.*")])
        if p:
            self.file.set(p)
            self.src.set("file")
            self.preview_airfoil()

    def open_mfile(self):
        p = filedialog.askopenfilename(title="Файл многоэлементного профиля (элементы разделены "
                                       "пустой строкой или строкой 999 999)",
                                       filetypes=[("Координаты", "*.dat *.txt *.csv"), ("Все файлы", "*.*")])
        if p:
            self.mfile.set(p)
            self.src.set("mfile")
            self.preview_airfoil()

    @staticmethod
    def _file_hinge(body, name, fields):
        try:
            x, y, chord = (float(value.strip().replace(",", ".")) for value in fields)
        except ValueError:
            raise ValueError(f"{name}. Укажите X, Y и хорду органа числами.") from None
        if not np.isfinite((x, y, chord)).all() or chord <= 0:
            raise ValueError(f"{name}. Укажите конечные координаты оси и положительную хорду органа.")
        return dict(body=body, name=name, axis=(x, y), chord=chord, direction=None)

    def open_file_hinges(self):
        from .multi import load_multi

        path = self.mfile.get()
        if not path or self.src.get() != "mfile":
            return
        try:
            elements = load_multi(path)
        except (OSError, ValueError) as error:
            messagebox.showerror("Оси шарниров", str(error), parent=self)
            return

        def remember(hinges):
            self._file_hinges[path] = hinges
            self.preview_airfoil()

        self._edit_hinge_axes(self, elements, self._file_hinges.get(path, ()), remember)

    def _edit_hinge_axes(self, parent, elements, specs, on_apply, *, saved_field=False):
        window = tk.Toplevel(parent)
        window.title("Оси шарниров")
        window.transient(parent)
        frame = ttk.Frame(window, padding=10)
        frame.pack(fill="both", expand=True)
        labels = ("Орган", "X оси", "Y оси", "Хорда органа")
        intro = "Отметьте подвижные элементы. X, Y и хорда органа задаются в единицах геометрии."
        if saved_field:
            labels += ("Направление к ЗК, °",)
            intro += ("\nДля отдельного элемента оставьте направление пустым. Для руля на цельном контуре "
                      "задайте угол от +X против часовой стрелки. Нагрузка будет взята за осью в этом направлении.")
        ttk.Label(frame, text=intro, wraplength=560).grid(
            row=0, column=0, columnspan=len(labels), sticky="w", pady=(0, 6))
        for col, label in enumerate(labels):
            ttk.Label(frame, text=label).grid(row=1, column=col, sticky="w", padx=4)
        saved = {entry["body"]: entry for entry in specs}
        rows = []
        for body, element in enumerate(elements):
            hinge = saved.get(body)
            name = hinge["name"] if hinge else element.name.capitalize()
            include = tk.BooleanVar(window, value=hinge is not None)
            values = (*hinge["axis"], hinge["chord"]) if hinge is not None else ("", "", "")
            direction, angle = None, ""
            if saved_field:
                direction = hinge.get("direction") if hinge else None
                if direction is not None:
                    angle = str(float(np.degrees(np.arctan2(direction[1], direction[0]))))
                values += (angle,)
            entries = [tk.StringVar(window, value=str(value)) for value in values]
            ttk.Checkbutton(frame, text=name, variable=include).grid(row=body + 2, column=0, sticky="w", padx=4)
            for col, entry in enumerate(entries, 1):
                ttk.Entry(frame, textvariable=entry, width=12).grid(row=body + 2, column=col, padx=4, pady=2)
            rows.append((body, name, include, entries, direction, angle))

        def apply():
            try:
                hinges = []
                for body, name, include, entries, direction, initial_angle in rows:
                    if not include.get():
                        continue
                    fields = [entry.get() for entry in entries]
                    hinge = self._file_hinge(body, name, fields[:3])
                    if saved_field and fields[3].strip():
                        try:
                            angle = float(fields[3].strip().replace(",", "."))
                            if not np.isfinite(angle):
                                raise ValueError
                        except ValueError:
                            raise ValueError(f"{name}. Введите числом угол направления к задней кромке.") from None
                        if fields[3].strip() == initial_angle:
                            hinge["direction"] = direction
                        else:
                            angle = np.radians(angle)
                            hinge["direction"] = (float(np.cos(angle)), float(np.sin(angle)))
                    hinges.append(hinge)
                if saved_field and not hinges:
                    raise ValueError("Отметьте хотя бы один орган управления и задайте его ось.")
            except ValueError as error:
                messagebox.showerror("Оси шарниров", str(error), parent=window)
                return
            window.destroy()
            on_apply(tuple(hinges))

        buttons = ttk.Frame(frame)
        buttons.grid(row=len(rows) + 2, column=0, columnspan=len(labels), sticky="e", pady=(8, 0))
        ttk.Button(buttons, text="Отмена", command=window.destroy).pack(side="left", padx=4)
        ttk.Button(buttons, text="Пересчитать" if saved_field else "Применить", command=apply).pack(side="left")
        window.bind("<Escape>", lambda _: window.destroy())
        window.grab_set()

    def open_highlift(self):
        """Окно настройки механизации: тип закрылка, дефлектор, предкрылок."""
        from .multi import FLAP_TYPES
        if getattr(self, "_hl_win", None) and self._hl_win.winfo_exists():
            self._hl_win.lift()
            return
        w = tk.Toplevel(self)
        self._hl_win = w
        w.title("Механизация профиля")
        w.resizable(False, False)
        presets = {
            "однощелевой": dict(chord=0.25, deflection=30, gap=0.015, overlap=0.02),
            "Фаулера": dict(chord=0.30, deflection=30, gap=0.02, overlap=0.0),
            "двухщелевой": dict(chord=0.35, deflection=45, gap=0.012, overlap=0.0,
                                vane_chord=0.12, vane_deflection=20, vane_gap=0.015, vane_overlap=0.0),
            "руль/элерон (поворотный)": dict(chord=0.30, deflection=10, balance=0.20, gap=0.0),
        }
        fl = self.hl_cfg["flap"] or {}
        sl = self.hl_cfg["slat"] or {}
        inv = {v: k for k, v in FLAP_TYPES.items()}
        ftype = tk.StringVar(value=inv.get(fl.get("type"), "нет"))
        V = {}

        def var(key, default):
            V[key] = tk.StringVar(value=str(default))
            return V[key]

        frm = ttk.LabelFrame(w, text="Закрылок", padding=6)
        frm.grid(row=0, column=0, sticky="nwe", padx=6, pady=4)
        ttk.Label(frm, text="тип").grid(row=0, column=0, sticky="w")
        cb = ttk.Combobox(frm, textvariable=ftype, values=list(FLAP_TYPES), state="readonly", width=14)
        cb.grid(row=0, column=1, sticky="w")
        rows = [("хорда закрылка/руля (от оси), доли хорды", "chord", 0.30),
                ("угол отклонения δ, °", "deflection", 30),
                ("зазор, доли хорды (руль: щель у носка, 0 — герметична)", "gap", 0.015),
                ("перекрытие, доли хорды", "overlap", 0.0),
                ("осевая компенсация руля, доли хорды руля", "balance", 0.0)]
        for r, (lbl, k, d) in enumerate(rows, start=1):
            ttk.Label(frm, text=lbl).grid(row=r, column=0, sticky="w")
            ttk.Entry(frm, textvariable=var("f_" + k, fl.get(k, d)), width=8).grid(row=r, column=1, sticky="w")
        frv = ttk.LabelFrame(w, text="Дефлектор (передний элемент двухщелевого закрылка)", padding=6)
        frv.grid(row=1, column=0, sticky="nwe", padx=6, pady=4)
        rows = [("хорда дефлектора, доли хорды", "vane_chord", 0.12), ("угол δ₁, °", "vane_deflection", 20),
                ("зазор до основной части", "vane_gap", 0.015), ("перекрытие", "vane_overlap", 0.0)]
        for r, (lbl, k, d) in enumerate(rows):
            ttk.Label(frv, text=lbl).grid(row=r, column=0, sticky="w")
            ttk.Entry(frv, textvariable=var("f_" + k, fl.get(k, d)), width=8).grid(row=r, column=1, sticky="w")
        frs = ttk.LabelFrame(w, text="Предкрылок", padding=6)
        frs.grid(row=2, column=0, sticky="nwe", padx=6, pady=4)
        slat_on = tk.BooleanVar(value=bool(sl))
        ttk.Checkbutton(frs, text="есть", variable=slat_on).grid(row=0, column=0, sticky="w")
        rows = [("хорда, доли хорды", "chord", 0.15), ("угол (носком вниз), °", "deflection", 25),
                ("зазор до основной части", "gap", 0.02), ("перекрытие", "overlap", 0.01)]
        for r, (lbl, k, d) in enumerate(rows, start=1):
            ttk.Label(frs, text=lbl).grid(row=r, column=0, sticky="w")
            ttk.Entry(frs, textvariable=var("s_" + k, sl.get(k, d)), width=8).grid(row=r, column=1, sticky="w")
        ttk.Label(w, wraplength=380, foreground="#555", justify="left", text=(
            "Зазор — наименьшее расстояние от задней кромки впереди стоящего элемента до "
            "следующего элемента. Перекрытие — на сколько носок закрылка (дефлектора) "
            "выдвинут вперёд за эту кромку; у предкрылка — на сколько его кромка позади "
            "носка основной части. Однощелевой: короткая ниша, перекрытие ~0,01–0,03. "
            "Фаулера: закрылок убран в глубокую нишу и выдвинут назад (перекрытие ~0 — "
            "наибольшее увеличение хорды). Коэффициенты отнесены к хорде исходного профиля.\n"
            "Руль/элерон: задняя часть поворачивается вокруг оси (одним контуром), считается "
            "вязким или невязким методом; перекрытие не используется. Зазор — щель у носка "
            "руля: 0 — герметична; 0,001–0,01 — открытая щель, учитывается эмпирической "
            "поправкой по продувкам NACA (меньше наклон cl(α) и эффективность руля). "
            "Осевая компенсация — длина носка руля впереди оси в долях хорды руля "
            "(обычно 0,15–0,30); влияет на шарнирный момент Ch.")
                  ).grid(row=3, column=0, padx=6, pady=4, sticky="w")

        def on_type(_=None):
            t = ftype.get()
            if t in presets:
                for k, v in presets[t].items():
                    V["f_" + k].set(str(v))
        cb.bind("<<ComboboxSelected>>", on_type)

        def apply(close=False):
            num = lambda k: float(V[k].get().replace(",", "."))
            try:
                t = FLAP_TYPES[ftype.get()]
                flap = None
                if t == "control":
                    flap = dict(type=t, chord=num("f_chord"), deflection=num("f_deflection"),
                                balance=num("f_balance"), gap=num("f_gap"))
                    if not 0.0 <= flap["balance"] <= 0.6:
                        raise ValueError("осевая компенсация — от 0 до 0,6 хорды руля")
                    if not 0.0 <= flap["gap"] <= 0.02:
                        raise ValueError("щель у носка руля — от 0 (герметична) до 0,02 хорды")
                elif t:
                    flap = dict(type=t, **{k: num("f_" + k) for k in ("chord", "deflection", "gap", "overlap")})
                    if t == "double":
                        flap.update({k: num("f_" + k) for k in
                                     ("vane_chord", "vane_deflection", "vane_gap", "vane_overlap")})
                        if flap["vane_chord"] >= flap["chord"] - 0.05:
                            raise ValueError("хорда дефлектора должна быть меньше хорды закрылка")
                    if not 0.05 <= flap["chord"] <= 0.5:
                        raise ValueError("хорда закрылка — от 0,05 до 0,5")
                slat = None
                if slat_on.get() and t == "control":
                    raise ValueError("руль считается одним контуром — предкрылок с ним пока не поддерживается")
                if slat_on.get():
                    slat = {k: num("s_" + k) for k in ("chord", "deflection", "gap", "overlap")}
                    if not 0.05 <= slat["chord"] <= 0.3:
                        raise ValueError("хорда предкрылка — от 0,05 до 0,3")
            except (ValueError, KeyError) as e:
                messagebox.showerror("Механизация", str(e), parent=w)
                return
            self.hl_cfg = {"flap": flap, "slat": slat}
            parts = []
            if slat:
                parts.append(f"предкрылок {slat['deflection']:g}°")
            if flap:
                nm = ftype.get()
                d = f"{flap['vane_deflection']:g}/{flap['deflection']:g}" if t == "double" else f"{flap['deflection']:g}"
                if t == "control":
                    parts.append(f"руль {flap['chord']:g}c, δ {d}°, компенсация {100 * flap['balance']:g} %"
                                 + (f", щель {flap['gap']:g}c" if flap.get("gap") else ""))
                else:
                    parts.append(f"закрылок {nm} {d}°")
            self.hl_desc.set(", ".join(parts) if parts else "нет")
            if self.src.get() == "mfile":
                self.src.set("naca")
            self.preview_airfoil()
            self.nb.select(0)
            if close:
                w.destroy()

        bf = ttk.Frame(w, padding=6)
        bf.grid(row=4, column=0, sticky="we")
        ttk.Button(bf, text="Показать", command=apply).pack(side="left")
        ttk.Button(bf, text="Готово", command=lambda: apply(True)).pack(side="left", padx=6)

        def reset():
            ftype.set("нет")
            slat_on.set(False)
            apply()
        ttk.Button(bf, text="Без механизации", command=reset).pack(side="right")

    SETTINGS = os.path.join(os.path.expanduser("~"), ".aero2d_gui.json")

    def _read_ui_settings(self):
        try:
            with open(self.SETTINGS, encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_ui_settings(self, **changes):
        data = self._read_ui_settings()
        data.update(changes)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                             dir=os.path.dirname(os.path.abspath(self.SETTINGS)),
                                             prefix=".aero2d-", suffix=".tmp", delete=False) as fh:
                temporary = fh.name
                json.dump(data, fh, ensure_ascii=False)
            os.replace(temporary, self.SETTINGS)
            temporary = None
        except OSError:
            pass
        finally:
            if temporary is not None:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass

    def _plot_canvases(self):
        canvases = [tab.canvas for tab in vars(self).values() if isinstance(tab, PlotTab)]
        canvases.extend(self.__dict__[name] for name in ("mesh_canvas", "res_canvas", "mesh_hcanvas")
                        if name in self.__dict__)
        foam = getattr(self,"_foam_tab",None)
        if foam is not None:
            canvases.append(foam.canvas)
        inverse_window = getattr(self, "_inverse_window", None)
        if inverse_window is not None and inverse_window.winfo_exists():
            canvases.append(inverse_window.canvas)
        return canvases

    def _apply_theme(self, save=True):
        dark = self.dark_theme.get()
        self._gui_theme.apply(dark)
        for canvas in self._plot_canvases():
            canvas.set_dark(dark)
        # ttk row sizes belong to the active theme.
        self.set_font_scale(None)
        if save:
            self._save_ui_settings(theme="dark" if dark else "light")

    def _set_foreground(self, widget, color):
        theme = self.__dict__.get("_gui_theme")
        if theme is None:
            widget.configure(foreground=color)
        else:
            theme.set_foreground(widget, color)

    def _init_fonts(self, settings):
        """Именованные шрифты окна; их размер меняется меню «Вид» и запоминается между запусками."""
        from tkinter import font as tkfont
        self._fonts = {n: tkfont.nametofont(n) for n in ("TkDefaultFont", "TkTextFont", "TkFixedFont",
                                                         "TkMenuFont", "TkHeadingFont", "TkTooltipFont")}
        self._font_base = {n: abs(int(f.cget("size"))) or 9 for n, f in self._fonts.items()}
        base = self._fonts["TkDefaultFont"].actual()
        self._fonts["BoldFont"] = tkfont.Font(self, name="BoldFont", family=base["family"], weight="bold")
        self._fonts["SmallFont"] = tkfont.Font(self, name="SmallFont", family=base["family"])
        self._font_base["BoldFont"] = self._font_base["TkDefaultFont"] + 1
        self._font_base["SmallFont"] = max(self._font_base["TkDefaultFont"] - 1, 7)
        self._font_step = 0
        try:
            self._font_step = min(max(int(settings.get("font_step", 0)), -3), 6)
        except (TypeError, ValueError, OverflowError):
            pass
        self.set_font_scale(None)

    def set_font_scale(self, d):
        """d = +1 / −1 — на пункт крупнее/мельче, 0 — обычный размер, None — применить сохранённый."""
        if d is not None:
            self._font_step = 0 if d == 0 else min(max(self._font_step + d, -3), 6)
        for n, f in self._fonts.items():
            f.configure(size=self._font_base[n] + self._font_step)
        rh = int(self._fonts["TkDefaultFont"].metrics("linespace") * 1.35)
        ttk.Style(self).configure("Treeview", rowheight=rh)
        k = (self._font_base["TkDefaultFont"] + self._font_step) / self._font_base["TkDefaultFont"]
        if hasattr(self, "_left"):
            self._left.configure(width=int(470 * k))
        if hasattr(self, "_table_widths"):
            for c, w in self._table_widths.items():
                self.table.column(c, width=int(w * k))
        # графики: надписи matplotlib крупнее вместе со шрифтом окна (dpi фигуры, размер в пикселях тот же)
        for c in self._plot_canvases():
            fig, w = c.figure, c.get_tk_widget()
            fig._original_dpi = 100 * k              # Tk-бэкенд пересчитывает dpi от исходного
            fig.set_dpi(100 * k)
            if w.winfo_width() > 1:
                fig.set_size_inches(w.winfo_width() / fig.dpi, w.winfo_height() / fig.dpi, forward=False)
            c.draw_idle()
        if d is not None:
            self._save_ui_settings(font_step=self._font_step)

    def show_error(self, title, text, details=""):
        """Понятное сообщение об ошибке; техническая трасса — по кнопке «Подробнее»."""
        w = tk.Toplevel(self)
        w.title(title)
        w.transient(self)
        w.resizable(False, False)
        fr_ = ttk.Frame(w, padding=12)
        fr_.pack(fill="both", expand=True)
        ttk.Label(fr_, text=text, wraplength=460, justify="left").pack(anchor="w")
        if isinstance(text, str) and not any(ord(c) > 0x400 for c in text):
            ttk.Label(fr_, text="Если сообщение непонятно — пришлите текст из «Подробнее» разработчику.",
                      foreground="#555", wraplength=460).pack(anchor="w", pady=(6, 0))
        box = tk.Text(fr_, width=80, height=14, font="TkFixedFont")
        box.insert("end", details)
        box.configure(state="disabled")
        bb = ttk.Frame(fr_)
        bb.pack(fill="x", pady=(10, 0))

        def toggle():
            if box.winfo_ismapped():
                box.pack_forget()
            else:
                box.pack(fill="both", expand=True, pady=(8, 0), before=bb)

        def copy():
            self.clipboard_clear()
            self.clipboard_append(f"{text}\n\n{details}")
        ttk.Button(bb, text="OK", command=w.destroy).pack(side="right")
        if details:
            ttk.Button(bb, text="Подробнее", command=toggle).pack(side="right", padx=6)
            ttk.Button(bb, text="Копировать", command=copy).pack(side="right")
        w.bind("<Return>", lambda _: w.destroy())
        w.bind("<Escape>", lambda _: w.destroy())
        self._center(w)
        w.grab_set()

    def _center(self, w):
        """Окно-диалог — по центру главного окна."""
        w.update_idletasks()
        x = self.winfo_rootx() + (self.winfo_width() - w.winfo_reqwidth()) // 2
        y = self.winfo_rooty() + (self.winfo_height() - w.winfo_reqheight()) // 3
        w.geometry(f"+{max(x, 0)}+{max(y, 0)}")

    def _on_method(self):
        """Смена метода: параметры и вкладки — только нужные этому методу."""
        m = dict(self.METHODS_UI).get(self.method_name.get(), "viscous")
        self.method.set(m)
        for key, fr_ in self._method_frames.items():
            if key == m:
                fr_.pack(fill="x", pady=4, before=self._buttons_frame)
            else:
                fr_.pack_forget()
        transition = self._uses_transition_inputs()
        need = {"re": m in ("viscous", "rans", "openfoam"), "ncrit": transition,
                "xtr": transition, "cref": m in ("viscous", "rans", "openfoam", "panel"),
                "cores": m in ("viscous", "rans")}
        model = self.TURB_MODELS.get(self.turb_model.get(), "sa")
        self.sst_inlet_button.configure(state="normal" if m == "rans" and model.startswith("sst") else "disabled")
        for key, (lb, fr_) in self._cond_rows.items():
            st = "normal" if need.get(key, True) else "disabled"
            self._set_foreground(lb, "" if st == "normal" else "#999")
            for ch_ in fr_.winfo_children():
                try:
                    ch_.configure(state=st)
                except tk.TclError:
                    pass
        self.btn_run.configure(text="▶ Настроить OpenFOAM…" if m == "openfoam" else "▶ Рассчитать")
        if m == "openfoam":
            for ch_ in self._cond_rows["alpha"][1].winfo_children()[3::2]:
                ch_.configure(state="disabled")
        if m == "rans":
            self.btn_skip.pack(fill="x", pady=2)
        else:
            self.btn_skip.pack_forget()
        # вкладки «Сетка» и «Невязки» нужны только для RANS
        for name, visible in (("t_mesh_frame", m in ("rans", "openfoam")), ("t_res_frame", m in ("rans", "openfoam"))):
            if (fr_ := getattr(self, name, None)) is not None:
                self.nb.tab(fr_, state="normal" if visible else "hidden")
        if m in ("rans","openfoam") and hasattr(self,"_foam_tab"):
            self._show_foam_residual_panel(m=="openfoam")
        # Оба RANS-решателя сохраняют геометрию тупой задней кромки.
        if getattr(self, "_last_method", None) not in (None, m) and (
                m in ("rans", "openfoam") or self._last_method in ("rans", "openfoam")):
            self.preview_airfoil()
        self._last_method = m

    def _cref(self, default):
        """Опорная хорда из поля окна («авто» — default)."""
        v = self.cref.get().strip().lower().replace(",", ".")
        if v in ("", "авто", "auto"):
            return default
        try:
            c = float(v)
        except ValueError:
            raise ValueError("Опорная хорда — число или «авто»") from None
        if not np.isfinite(c) or c <= 0:
            raise ValueError("Опорная хорда должна быть конечной и больше нуля")
        return c

    def get_config(self):
        af = self._get_config_original()
        editor = self.__dict__.get("profile_points")
        return editor.current(af) if editor is not None and self.method.get() in ("rans", "openfoam") else af

    def _get_config_original(self):
        """Один профиль (Airfoil) или список элементов механизации."""
        self._control = None
        self._hinges = ()
        if self.src.get() == "mfile":
            if not self.mfile.get():
                raise ValueError("Выберите файл многоэлементного профиля")
            from .multi import load_multi
            els = load_multi(self.mfile.get())
            self._hinges = self.__dict__.get("_file_hinges", {}).get(self.mfile.get(), ())
            if any(hinge["body"] >= len(els) for hinge in self._hinges):
                raise ValueError("Состав элементов файла изменился. Обновите оси шарниров.")
            rans = self.method.get() in ("rans", "openfoam")
            mesh_gen = self.__dict__.get("mesh_gen")
            if rans and mesh_gen is not None and self.MESH_GENERATORS.get(mesh_gen.get()) in ("ogrid", "ogrid_wake", "cgrid_reference"):
                # O-блоки строятся по отрезкам файла с сохранением углов и торцов.
                return els
            from .geometry import repanel
            from .contour_checks import check_contours
            # При перераспределении точек касание в исходных данных может исчезнуть.
            check_contours(els)
            # не меньше точек, чем в файле (мелкие детали — ниша, кромки — не теряются)
            te = 1e-5 if rans else 2e-3        # RANS: торцы кромок сохраняются
            return [repanel(e, max(80, len(e.x) // 2 + 1), keep_frame=True, te_merge=te) for e in els]
        af = self.get_airfoil()
        fl = self.hl_cfg["flap"]
        if fl and fl.get("type") == "control":
            from .controls import deflect, hinge_point
            xh = 1.0 - fl["chord"]
            self._control = dict(x_hinge=xh, deflection=fl["deflection"], balance=fl.get("balance", 0.0),
                                 hinge=hinge_point(af, xh), gap=fl.get("gap", 0.0), base=af)
            out = deflect(af, xh, fl["deflection"])
            out.name = af.name + f", руль {fl['deflection']:g}°"
            return out
        if fl or self.hl_cfg["slat"]:
            from .multi import highlift
            elements, self._hinges = highlift(af, flap=fl, slat=self.hl_cfg["slat"], with_hinges=True)
            return elements
        return af

    def get_airfoil(self):
        # RANS: тупая задняя кромка сохраняется как есть (торец — стенка сетки)
        keep = self.method.get() in ("rans", "openfoam")
        if self.src.get() == "lib":
            return core.make_airfoil("lib", self._lib[self.lib_name.get()], keep_te=keep)
        if self.src.get() == "file":
            if not self.file.get():
                raise ValueError("Выберите файл координат")
            return core.make_airfoil("file", self.file.get(), smooth=self.smooth.get(), keep_te=keep)
        return core.make_airfoil("naca", self.naca.get())

    def preview_airfoil(self):
        self._schedule_mesh_input_check()   # включает изменения механизации вне переменных Tk
        src = self.src.get()
        hinges_button = self.__dict__.get("btn_file_hinges")
        if hinges_button is not None:
            hinges_button.configure(state="normal" if src == "mfile" and self.mfile.get() else "disabled")
        self.file_disp.set(os.path.basename(self.file.get()) if src == "file" else
                           os.path.basename(self.mfile.get()) if src == "mfile" else "")
        try:
            af = self.get_config()
            if isinstance(af, list):
                from .contour_checks import check_contours
                gap, pair = check_contours(af)
        except Exception as e:  # noqa: BLE001
            self.status.set(f"Профиль: {e}")
            if src in ("mfile", "file"):
                self.airfoil = None
                ax = self.t_geo.ax
                ax.clear()
                ax.text(.5, .5, str(e), ha="center", va="center", transform=ax.transAxes, wrap=True)
                self.t_geo.draw()
            return
        self.airfoil = af
        ax = self.t_geo.ax
        ax.clear()
        if isinstance(af, list):
            for i, e in enumerate(af):
                ax.plot(e.x, e.y, "-", color=COLORS[i % len(COLORS)], lw=1.5, label=e.name)
                ax.plot(e.x, e.y, ".", color=COLORS[i % len(COLORS)], ms=2)
            for hinge in self.__dict__.get("_hinges", ()):
                x, y = hinge["axis"]
                ax.plot(x, y, "x", color=COLORS[hinge["body"] % len(COLORS)], label=f"Ось — {hinge['name']}",
                        ms=8, mew=1.7)
            ax.set_aspect("equal")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
            caption = f"Элементов {len(af)}"
            if pair is not None:
                caption += f"  ·  минимальная щель {gap:.6g} между элементами {pair[0]+1} и {pair[1]+1}"
            ax.set_title(caption)
            ax.set_xlabel("x, ед. файла" if src == "mfile" else "x/c")
            ax.set_ylabel("y, ед. файла" if src == "mfile" else "y/c")
            if src == "mfile" and not self.__dict__.get("_rans_job_active"):
                self.status.set(f"Профиль загружен. {caption}. Размеры в единицах файла.")
            self.t_geo.draw()
            return
        ax.plot(af.x, af.y, "-", color="#1f77b4", lw=1.5)
        ax.plot(af.x, af.y, ".", color="#1f77b4", ms=2)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        if self._control:
            h = self._control["hinge"]
            ax.plot([h[0]], [h[1]], "o", color="#d62728", ms=5, label="ось руля")
            b = self._control["balance"] * (1 - self._control["x_hinge"])
            if b > 0:
                ax.plot([h[0] - b, h[0]], [h[1], h[1]], "-", color="#d62728", lw=2.5,
                        label="осевая компенсация (носок руля в нише)")
            ax.legend(fontsize=8)
        tmax = self._thickness(af)
        ax.set_title(f"{af.name}: {len(af.x) - 1} панелей, наибольшая толщина {100 * tmax:.1f} %")
        ax.set_xlabel("x/c")
        ax.set_ylabel("y/c")
        self.t_geo.draw()

    @staticmethod
    def _thickness(af):
        i = int(np.argmin(af.x))
        xu, yu = af.x[:i + 1][::-1], af.y[:i + 1][::-1]
        xl, yl = af.x[i:], af.y[i:]
        xs = np.linspace(0.001, 0.999, 400)
        return float(np.max(np.interp(xs, xu, yu) - np.interp(xs, xl, yl)))

    # --------------------------------------------------------------- расчёт
    class InputError(ValueError):
        """Неверное значение в поле окна: какое поле и что в нём не так."""

        def __init__(self, var, field, msg):
            super().__init__(f"«{field}»: {msg}")
            self.var = var

    def _num(self, var, field, lo=None, hi=None, integer=False, example="1,5"):
        """Число из поля var (запятая или точка); при ошибке — InputError с названием поля."""
        t = var.get().strip().replace(" ", "").replace(",", ".")
        try:
            x = int(t) if integer else float(t)
        except ValueError:
            what = "целое число" if integer else f"число, например {example}"
            raise self.InputError(var, field, f"введите {what} (сейчас: «{var.get().strip()}»)") from None
        if (lo is not None and x < lo) or (hi is not None and x > hi):
            g = lambda v: f"{v:g}".replace(".", ",")
            rng = f"от {g(lo)} до {g(hi)}" if lo is not None and hi is not None else \
                f"не меньше {g(lo)}" if lo is not None else f"не больше {g(hi)}"
            raise self.InputError(var, field, f"допустимо {rng} (сейчас: {g(x)})")
        return x

    def _mark_field(self, var):
        """Подсветить поле с ошибкой и поставить в него курсор; подсветка снимается при правке."""
        def walk(w):
            for c in w.winfo_children():
                yield c
                yield from walk(c)
        for w in walk(self):
            try:
                if str(w.cget("textvariable")) != str(var):
                    continue
            except tk.TclError:
                continue
            old = w.cget("style")
            w.configure(style="Bad.TEntry")
            w.focus_set()
            w.select_range(0, "end")
            tid = []
            tid.append(var.trace_add("write", lambda *_: (w.configure(style=old),
                                                          var.trace_remove("write", tid[0]))))
            return

    def _params(self):
        mach = self._num(self.mach, "Число Маха M", 0.0, 3.0, example="0,15")
        alphas = core.alpha_range(self._num(self.a0, "Угол атаки: от", -90, 90, example="-4"),
                                  self._num(self.a1, "Угол атаки: до", -90, 90, example="14"),
                                  self._num(self.da, "Угол атаки: шаг", 1e-3, 90, example="0,5"))
        niter = self._num(self.niter, "Итераций Эйлера", 1, integer=True) if self.method.get() == "euler" else 100
        txt = self.re.get().strip().replace(", ", ";").replace(" ", ";")
        re_ = []
        for t in (t for t in txt.split(";") if t.strip()):
            try:
                re_.append(float(t.replace(",", ".")))
            except ValueError:
                raise self.InputError(self.re, "Число Рейнольдса Re",
                                      f"«{t}» — не число; пример: 1e6 или несколько через «;»: 3e5; 1e6") from None
        if not re_:
            raise self.InputError(self.re, "Число Рейнольдса Re", "введите число, например 1e6")
        for r in re_:
            if not 1e3 <= r <= 1e9:
                raise self.InputError(self.re, "Число Рейнольдса Re", f"допустимо от 1e3 до 1e9 (сейчас: {r:g})")
        from .parallel import resolve_workers
        try:
            self._workers = resolve_workers(self.cores.get())
        except ValueError:
            raise self.InputError(self.cores, "Ядер ЦП", "выберите «авто» или число ядер") from None
        if not self._uses_transition_inputs():
            ncrit, xtr = 9.0, (1.0, 1.0)
        elif self.tu.get().strip():
            from .rans import ncrit_from_tu
            ncrit = ncrit_from_tu(self._num(self.tu, "Степень турбулентности Tu, %", 0.01, 2.5, example="0,07"))
        else:
            ncrit = self._num(self.ncrit, "Ñкрит", 0.1, 20, example="9")
        if self._uses_transition_inputs():
            xtr = (self._num(self.xtru, "Переход не дальше x/c: верх", 0, 1, example="1"),
                   self._num(self.xtrl, "Переход не дальше x/c: низ", 0, 1, example="1"))
        return mach, alphas, niter, re_, ncrit, xtr

    def _input_error(self, e):
        if isinstance(e, self.InputError):
            self._mark_field(e.var)
        messagebox.showerror("Проверьте данные", str(e), parent=self)

    def run(self):
        brush = self.__dict__.get("mesh_brush")
        if brush and brush.busy:
            self.status.set("Подождите окончания проверки сетки после мазка.")
            return
        if (self.__dict__.get("_closing") or self.__dict__.get("_rans_job_active")
                or (self.worker and self.worker.is_alive())):
            return
        if (self.method.get() != "openfoam" and self.__dict__.get("_foam_tab") is not None
                and self._foam_tab.active):
            self.status.set("Дождитесь окончания расчёта OpenFOAM.")
            return
        if self.method.get() == "openfoam":
            self.open_openfoam_dialog(prefer_current=True)
            return
        imported = self.__dict__.get("_fluent_import")
        try:
            if imported and self.method.get() != "rans":
                raise ValueError("Импортированная сетка доступна только для RANS. Для другого метода "
                                 "нажмите «Вернуться к генератору» на вкладке «Сетка».")
            af = imported[1] if imported else self.get_config()
            if isinstance(af, list) and not imported:
                from .contour_checks import check_contours
                check_contours(af)
            mach, alphas, niter, re_, ncrit, xtr = self._params()
        except Exception as e:  # noqa: BLE001
            self._input_error(e)
            return
        is_mfile = self.src.get() == "mfile"
        try:
            ch_multi = None if imported else self._cref(None if is_mfile else 1.0)
            ch_rans = imported[2] if imported else self._cref(1.0 if isinstance(af, list) and not is_mfile else None)
        except ValueError as e:
            self._input_error(self.InputError(self.cref, "Опорная хорда c", str(e)))
            return
        self.airfoil = af
        method, grid = self.method.get(), self.grid_name.get()
        control = None if imported else self.__dict__.get("_control")
        hinges = (() if imported else (core.control_hinges(control) if method == "rans" and control
                                       else self.__dict__.get("_hinges", ())))
        ext = None                                       # поляра RANS, к которой добавляются углы
        if method == "rans":
            try:
                rit = int(self.rans_iter.get())
                if rit < 1:
                    raise ValueError("Число итераций на угол должно быть положительным.")
                conv = self.conv_settings()
                sopts = self.solver_settings()
                if imported:
                    from .rans_mesh import MeshOptions
                    re0, mopts, sig = re_[0], MeshOptions(), ("fluent-import", id(imported[0]))
                else:
                    els_, re0, a_mid, mopts, _, sig = self._mesh_inputs()
            except ValueError as e:
                self._input_error(e if str(e) else ValueError("Итераций на угол — целое число"))
                return
            mesh0 = imported[0] if imported else (self._mesh[1] if self._mesh and self._mesh[0] == sig else None)
            rejected_preview = None
            if not imported and mesh0 is not None and (self.__dict__.get("_mesh_rejection") or
                                      (getattr(mopts, "ogrid", False) and not self._same_mesh_mode(mesh0, mopts))):
                rejected_preview = self.__dict__.get("_mesh_rejection")
                mesh0 = None
            geo_sig = self._mesh_signature(af, re_[0], 0.0, None)     # профиль и Re — без настроек сетки
            # уже есть поляра RANS этого профиля на той же сетке, той же моделью — новые углы можно
            # добавить к ней: каждый стартует от ближайшего посчитанного решения, без грубой сетки
            ext = None
            if not imported and len(re_) == 1 and not getattr(mesh0, "brush_refinement", None):
                tm_, trn_ = sopts.get("turb_model", "sa"), sopts.get("xtr_source") == "viscous"
                bodies = af if isinstance(af, list) else [af]
                chord = ch_rans if ch_rans is not None else max(e.x.max() for e in bodies) - min(e.x.min() for e in bodies)
                for q_ in reversed(self.polars):
                    c_ = q_.field_ctx or {}
                    if q_.method != "rans" or c_.get("mesh") is None:
                        continue
                    if getattr(c_["mesh"], "brush_refinement", None):
                        continue  # a manually painted grid has a distinct size distribution
                    same_prod = (tm_ != "sst" or str(c_.get("sst_prod") or "V") == str(sopts.get("sst_prod", "V")))
                    same_inlet = tm_ != "sst" or core.sst_inlet_signature(c_) == core.sst_inlet_signature(sopts)
                    # тот же профиль и Re (сетка — сохранённая с этой поляры; настройки сетки в окне при
                    # продолжении не нужны: после открытия файла .a2d их не надо вспоминать)
                    same_geo = (c_.get("geo_sig") == geo_sig) if c_.get("geo_sig") is not None else c_.get("sig") == sig
                    saved_bodies = c_.get("elements") or ()
                    same_geo = (same_geo and len(saved_bodies) == len(bodies)
                                and all(a.n == b.n and np.allclose(a.coords(), b.coords(), rtol=0,
                                                                  atol=1e-10 * chord)
                                        for a, b in zip(saved_bodies, bodies)))
                    same_mesh_mode = self._same_mesh_mode(c_.get("mesh"), mopts)
                    same_chord = np.isclose(c_.get("chord", q_.chord_ref), chord, rtol=1e-10, atol=1e-12)
                    old_opts = c_.get("solver_opts") or {}
                    recipe = c_.get("transition_recipe")
                    same_transition = bool(c_.get("transition") or recipe) == trn_
                    if trn_:
                        same_transition = same_transition and recipe is not None and all(
                            recipe.get(k) == sopts.get(k) for k in ("ncrit", "tu", "xtr_forced"))
                    if tm_.endswith("aft"):
                        same_transition = same_transition and all(
                            old_opts.get(k) == sopts.get(k) for k in ("ncrit", "tu", "xtr_u", "xtr_l"))
                    if (same_geo and same_mesh_mode and same_chord and same_transition
                            and core.hinge_signature(c_) == core.hinge_signature(hinges)
                            and c_.get("turb_model", "sa") == tm_ and same_prod and same_inlet
                            and abs(q_.mach - max(mach, 0.1)) < 1e-9
                            and core.rans_seeds(q_)):
                        ext = q_
                        break
            if ext is not None:
                done_ = [a for a, ok in zip(ext.alpha, ext.ok) if ok]
                new_ = [float(a) for a in alphas if not any(abs(a - d) < 1e-9 for d in done_)]
                ans = messagebox.askyesnocancel(
                    "Продолжить поляру",
                    f"Для этого профиля этой же моделью уже посчитана поляра «{ext.label}»: сошлись "
                    f"α = {', '.join(f'{a:g}' for a in done_)}°.\n\n"
                    f"Да — добавить к ней углы {', '.join(f'{a:g}' for a in new_) or '(новых нет)'}° на её сетке "
                    f"({ext.field_ctx['mesh'].n_cells} ячеек; {getattr(ext.field_ctx['mesh'], 'generator', 'прежняя сетка')}; "
                    "с сохранёнными физическими условиями и текущим CFL). Готовые углы сохраняются.\n"
                    "Нет — отдельный расчёт с настройками окна.")
                if ans is None:
                    return
                if ans:
                    if not new_:
                        messagebox.showinfo("Продолжить поляру", "Все заданные углы в этой поляре уже сошлись.")
                        return
                    cfl = {k: sopts[k] for k in core.RANS_CFL_OPTIONS if k in sopts}
                    self._extend_saved_rans(ext, np.array(new_), rit, cfl, include_incomplete=True)
                    return
                else:
                    ext = None
            if ext is None and rejected_preview:
                self._input_error(ValueError(rejected_preview))
                return
            self._init_rans_controls()
        if isinstance(af, list) and method != "rans":
            if method == "euler":
                messagebox.showinfo("Механизация", "Для многоэлементного профиля доступны вязкий, RANS и "
                                    "невязкий панельный расчёты; выполняется вязкий.")
            method = "multi" if method == "panel" else "multi_viscous"
        self.stop_flag.clear()
        self.btn_run.configure(state="disabled")
        self.btn_stop.configure(state="normal" if method not in ("panel", "multi") else "disabled")
        self.btn_skip.configure(state="normal" if method == "rans" else "disabled")
        self.progress["value"] = 0
        self.status.set("Расчёт механизации: первая точка (холодный старт) ищется 1–5 мин, дальше — "
                        "десятки секунд на угол…" if method == "multi_viscous" else "Расчёт…")

        # всё, что нужно из окна, читается здесь: из потока расчёта переменные Tk
        # трогать нельзя (ошибка «main thread is not in main loop» или зависание)
        nm_multi = os.path.basename(self.mfile.get()) if is_mfile else self.hl_desc.get()
        coarse = "auto" if not imported and method == "rans" and self.coarse_start.get() else False
        rans_par = not imported and bool(self.rans_parallel.get())

        def job():
            try:
                def cb(text, frac):
                    self.q.put(("progress", text, frac))
                    return self.stop_flag.is_set()
                nw = self._workers
                if method == "rans" and not rans_par:
                    nw = 1                       # RANS: углы по очереди, все ядра — на один угол
                if method in ("multi", "multi_viscous"):
                    nm, ch = nm_multi, ch_multi
                    if method == "multi":
                        ps = [core.run_multi(af, alphas, mach, nm, chord=ch, hinges=hinges)]
                    else:
                        ps = core.run_multi_viscous_batch(af, alphas, mach, re_, ncrit, xtr, cb, nm,
                                                          chord=ch, workers=nw, hinges=hinges)
                elif method == "rans":
                    nm = f"Fluent: {imported[3]}" if imported else (nm_multi if isinstance(af, list) else None)
                    ps = []
                    for r_ in re_:
                        if self.stop_flag.is_set():
                            break
                        ctl = self._rans_ctl
                        ctl.stop = False
                        accumulated = None

                        def checkpoint(point):
                            nonlocal accumulated
                            point.field_ctx.update(sig=sig, geo_sig=geo_sig)
                            accumulated = point if accumulated is None else core.merge_polars(accumulated, point)
                            self.q.put(("checkpoint", None, (*ps, accumulated)))

                        p_ = core.run_rans(af, alphas, mach, r_, cb, rit, nm,
                                           chord=ch_rans,
                                           mesh=(mesh0 if imported or r_ == re0 else None), mesh_opts=mopts, conv=conv,
                                           control=ctl, workers=nw, solver_opts=sopts,
                                           coarse_start=coarse, hinges=hinges, checkpoint=checkpoint)
                        if p_.field_ctx is not None:
                            p_.field_ctx["sig"] = sig
                            p_.field_ctx["geo_sig"] = geo_sig
                        ps.append(p_)
                        if p_.field_ctx and r_ == re0 and mesh0 is None:
                            self.q.put(("mesh", sig, p_.field_ctx["mesh"], r_, p_.field_ctx["chord"]))
                elif method == "panel":
                    ps = [core.run_panel(af, alphas, mach, control=control)]
                elif method == "viscous":
                    ps = core.run_viscous_batch(af, alphas, mach, re_, ncrit, xtr, cb, control=control,
                                                workers=nw)
                else:
                    p = core.run_euler(af, alphas, mach, grid, niter, cb)
                    if self.stop_flag.is_set():
                        p.label += " (остановлен)"
                    ps = [p]
                for k, p in enumerate(ps):
                    self.q.put(("done" if k == len(ps) - 1 else "partial", p))
                if not ps:
                    self.q.put(("run_cancelled",))
            except Exception as e:  # noqa: BLE001
                self.q.put(("error", str(e) or type(e).__name__, traceback.format_exc()))

        self.worker = threading.Thread(target=job, daemon=True)
        self.worker.start()

    def stop(self):
        stop_external=self.__dict__.get("_openfoam_stop_request")
        if stop_external is not None:
            stop_external()
            self.btn_stop.configure(state="disabled")
            self.status.set("OpenFOAM: запрошена остановка с сохранением полей…")
            return
        self.stop_flag.set()
        ctl = getattr(self, "_rans_ctl", None)
        if ctl is not None:
            ctl.stop = True
        self.status.set("Остановка после текущей итерации…")

    def _request_close(self):
        if self.__dict__.get("_closing"):
            return
        if self.__dict__.get("_openfoam_stop_request") is not None:
            self.stop()
            self.status.set("OpenFOAM останавливается. Закройте программу после записи полей.")
            return
        if self.__dict__.get("_rans_job_active"):
            self._closing = True
            self.stop()
            return
        if self.__dict__.get("_save_writer") is not None:
            self._closing = True
            self.status.set("Сохраняю расчёты перед выходом…")
            return
        self.destroy()

    def _session_polars(self):
        polars = list(self.polars)
        # A recoverable angle is separate from completed rows and original polars.
        polars.extend(self.__dict__.get("_rans_snapshots", {}).values())
        pending = self.__dict__.get("_last_rans_checkpoint")
        if pending is None:
            return polars
        source, additions = pending
        if source is not None:
            for index, polar in enumerate(polars):
                if polar is source:
                    polars[index:index + 1] = additions
                    return polars
        return polars + list(additions)

    def _poll(self, reschedule=True):
        try:
            while True:
                msg = self.q.get_nowait()
                if msg[0] == "progress":
                    self.status.set(msg[1])
                    self.progress["value"] = msg[2]
                elif msg[0] == "partial":
                    self.add_polar(msg[1])
                elif msg[0] == "rans_snapshot":
                    if msg[2] is None:
                        self._rans_snapshots.pop(msg[1], None)
                    else:
                        self._rans_snapshots[msg[1]] = msg[2]
                        self._autosave_snapshot(self._session_polars())
                elif msg[0] == "checkpoint":
                    self._last_rans_checkpoint = (msg[1], msg[2])
                    self._autosave_snapshot(self._session_polars())
                elif msg[0] == "comparison_done":
                    self._finish_comparison(*msg[1:])
                elif msg[0] in ("done", "resumed"):
                    if msg[0] == "resumed":
                        self._retain_interrupted_angles()
                    self._last_rans_checkpoint = None
                    self._finish()
                    self._save_rans_timing(msg[1])
                    self.add_polar(msg[1])
                    self._autosave()
                    if msg[0] == "resumed":
                        self.res_src.set(msg[1].label)
                        self.res_angle.set("все углы")
                        self.nb.select(self.t_res_frame)
                        self.plot_res()
                elif msg[0] == "loaded":                   # расчёты из файла .a2d
                    for p_ in msg[1]:
                        self.add_polar(p_)
                    n_r = sum(1 for p_ in msg[1] if p_.method == "rans"
                              and (p_.field_ctx or {}).get("mesh") is not None)
                    self.status.set(f"Открыто расчётов: {len(msg[1])} из {msg[2]}"
                                    + (f" · RANS с сохранённой сеткой — {n_r}. Продолжение на вкладке «Невязки»."
                                       if n_r else ""))
                elif msg[0] == "load_error":
                    self.status.set("Ошибка открытия расчёта")
                    if not self.__dict__.get("_closing"):
                        self.show_error("Открытие расчётов", msg[1], msg[2])
                elif msg[0] == "saved":
                    self.status.set(msg[1])
                elif msg[0] == "save_error":
                    self.status.set(msg[1])
                    if self.__dict__.pop("_closing", False):
                        messagebox.showerror("Сохранение расчётов", msg[1], parent=self)
                elif msg[0] == "replace":                  # поляра дополнена новыми углами
                    self._retain_interrupted_angles()
                    self._last_rans_checkpoint = None
                    self._finish()
                    self._save_rans_timing(msg[2])
                    self.replace_polar(msg[1], msg[2])
                    self._autosave()
                elif msg[0] == "run_cancelled":
                    if self._retain_interrupted_angles():
                        self._autosave()
                    self._last_rans_checkpoint = None
                    self._finish()
                    self.status.set("Расчёт остановлен.")
                elif msg[0] == "hinge_done":
                    self._finish_hinge_postprocess(*msg[1:])
                elif msg[0] == "openfoam_live":
                    self.of_live.accept(*msg[1:])
                elif msg[0] == "field":
                    if not self.of_live.showing():
                        self._draw_field(*msg[1:])
                elif msg[0] == "field_error":
                    if len(msg) > 2 and self._field_key_polar(msg[2]) is None:
                        continue
                    self.status.set("Поле течения: " + msg[1])
                elif msg[0] == "anim_done":
                    self._anim_running = False
                    self.progress["value"] = 1.0
                    self.status.set(msg[2])
                    self._show_gif(msg[1])
                elif msg[0] == "anim_error":
                    self._anim_running = False
                    self.status.set("Анимация: ошибка")
                    messagebox.showerror("Анимация", msg[1])
                elif msg[0] == "iter":
                    self._on_iter(msg[1])
                elif msg[0] == "mesh":
                    if msg[1] == self._current_mesh_signature():
                        self._set_mesh(*msg[1:])
                elif msg[0] == "mesh_brush":
                    self.mesh_brush.finish(*msg[1:])
                elif msg[0] == "mesh_preview":
                    self._finish_mesh_preview(*msg[1:])
                elif msg[0] == "error":
                    self._retain_interrupted_angles()
                    pending = self.__dict__.pop("_last_rans_checkpoint", None)
                    if pending is not None:
                        source, polars = pending
                        for p in polars:
                            if source is None:
                                self.add_polar(p)
                            else:
                                self.replace_polar(source, p)
                        self._autosave()
                    self._finish()
                    self.status.set("Ошибка расчёта")
                    if not self.__dict__.get("_closing"):
                        self.show_error("Ошибка расчёта", msg[1], msg[2] if len(msg) > 2 else "")
        except queue.Empty:
            pass
        if reschedule:
            if (self.__dict__.get("_closing") and (self.worker is None or not self.worker.is_alive())
                    and self.__dict__.get("_save_writer") is None):
                self._poll(reschedule=False)
                if self.__dict__.get("_closing") and self.__dict__.get("_save_writer") is None:
                    self.destroy()
                    return
            self.after(150, self._poll)

    def _retain_interrupted_angles(self):
        # Продолжение и расширение поляры исключают остановленный угол
        # из слияния. Сохраняем его отдельно, не затирая исходное поле.
        pending = self.__dict__.pop("_rans_snapshots", {})
        for point in pending.values():
            self.add_polar(point)
        return bool(pending)

    def _finish(self):
        self.__dict__.pop("_rans_snapshots", None)
        self._rans_job_active = False
        if self.__dict__.pop("_comparison_active", False):
            for widget in self._manual_rans_widgets:
                widget.state(["!disabled"])
        self.btn_run.configure(state="normal")
        self._reset_pause()
        self.btn_stop.configure(state="disabled")
        self.btn_skip.configure(state="disabled")
        if self._live is not None:
            started = self._live.pop("run_started", None)
            if started is not None:
                self._live["timing"]["run_seconds"] = time.monotonic() - started
            if self.res_src.get() == "текущий расчёт":
                self.plot_res()
        self.progress["value"] = 1.0

    def _save_rans_timing(self, polar):
        live = self._live
        if polar.method == "rans" and polar.field_ctx is not None and live:
            timing = live["timing"]
            if timing["stages"]:
                polar.field_ctx["run_timing"] = copy.deepcopy(timing)

    # ------------------------------------------------------------ графики
    def add_polar(self, p):
        if not getattr(self, "_rebuilding_results", False):
            self._discard_result_undo()
        p.label = self._unique_result_name(p.label)
        self.polars.append(p)
        n_ok = int(p.ok.sum())
        external = p.method == "openfoam"
        counted = "Принято точек" if p.method == "rans" else "Надёжных точек"
        self.status.set(f"Готово: {p.label}. " + ("Сходимость не подтверждена." if external else
                                                      f"{counted} {n_ok} из {len(p.alpha)}."))
        self.notes.insert("end", f"■ {p.label}\n" + "".join(f"   • {t}\n" for t in p.notes + [core.coef_note(p)])
                          + "\n")
        fmt = lambda arr, k, f: "—" if arr is None or not np.isfinite(arr[k]) else format(arr[k], f)
        grp = self.table.insert("", "end", text=p.label, open=True, tags=("group",),
                                values=("", "", "", "", "", "", "", "", "OpenFOAM" if external else f"{n_ok} из {len(p.alpha)}"))
        self.__dict__.setdefault("_grp_polar", {})[grp] = p
        hinges = self._hinge_series(p)
        for k in range(len(p.alpha)):
            ch = fmt(hinges[0]["ch"], k, ".4f") if len(hinges) == 1 else ("см. список" if hinges else "—")
            row = self.table.insert(grp, "end", text="", tags=() if p.ok[k] else ("bad",), values=(
                f"{p.alpha[k]:g}", f"{p.cl[k]:.4f}", fmt(p.cd, k, ".5f"), fmt(p.cdf, k, ".5f"),
                fmt(p.cm,k,".4f"), ch, fmt(p.xtr_u, k, ".3f"), fmt(p.xtr_l, k, ".3f"),
                "Не проверено" if external else
                (core.rans_point_status(p, k) or ("Принято" if p.ok[k] else "Не принято"))))
            self.__dict__.setdefault("_point_rows", {})[row] = (p, k)
        if not getattr(self, "_rebuilding_results", False):
            self._refresh_result_selectors(field_choice=p.label if p.field_ctx is not None else None)
            self.replot()
            self.nb.select(self.t_cl.frame)

    @staticmethod
    def _hinge_series(p):
        """Show named series, with a fallback for saved single-rudder results."""
        series = getattr(p, "hinge_moments", None)
        if series:
            return series
        ch = getattr(p, "ch", None)
        return (dict(name="Руль", ch=ch),) if ch is not None else ()

    @staticmethod
    def _polar_choices(polars):
        choices = {}
        for p in polars:
            label = p.label
            number = 1
            while label in choices:
                number += 1
                label = f"[{number}] {p.label}"
            choices[label] = p
        return choices

    @staticmethod
    def _has_saved_rans_field(p):
        ctx = p.field_ctx or {}
        states = ctx.get("states")
        return (p.method == "rans" and ctx.get("mesh") is not None
                and bool(ctx.get("elements")) and states is not None
                and len(states) == len(p.alpha) and any(state is not None for state in states))

    def hinge_results_dialog(self):
        choices = self._polar_choices(p for p in self.polars if self._hinge_series(p) or self._has_saved_rans_field(p))
        if not choices:
            messagebox.showinfo("Шарнирные моменты", "Откройте расчёт .a2d с сохранённым полем RANS "
                                "или выполните расчёт с заданными осями шарниров.", parent=self)
            return
        picked = self._result_for_edit()
        selected = next(reversed(choices))
        if picked is not None:
            selected = next((label for label, p in choices.items() if p is picked), selected)
        window = tk.Toplevel(self)
        window.title("Шарнирные моменты")
        window.transient(self)
        frame = ttk.Frame(window, padding=8)
        frame.pack(fill="both", expand=True)
        controls = ttk.Frame(frame)
        controls.pack(fill="x")
        ttk.Label(controls, text="Расчёт").pack(side="left", padx=(0, 6))
        current = tk.StringVar(window, value=selected)
        selector = ttk.Combobox(controls, textvariable=current, values=list(choices), state="readonly", width=54)
        selector.pack(side="left", fill="x", expand=True)
        ttk.Label(frame, justify="left", text="Ch = M′ш / (q∞ · c²орг), где cорг — хорда органа.\n"
                   "Положительный момент направлен по часовой стрелке на чертеже.\n"
                   "По опорной хорде — тот же момент относительно оси шарнира с нормировкой на q∞ · c²оп.").pack(
                       anchor="w", pady=6)
        message = tk.StringVar(window)
        ttk.Label(frame, textvariable=message, anchor="w").pack(fill="x", pady=(0, 4))
        columns = ("alpha", "organ", "ch", "pressure", "friction", "reference", "x", "y", "chord", "ok")
        table = ttk.Treeview(frame, columns=columns, show="headings", selectmode="browse", height=14)
        labels = ("α, °", "Орган", "Ch", "Давление", "Трение", "По опорной хорде", "X оси", "Y оси",
                  "Хорда органа", "Надёжно")
        for key, label, width in zip(columns, labels, (50, 130, 85, 84, 84, 128, 83, 83, 108, 80)):
            table.heading(key, text=label)
            table.column(key, width=width, anchor="w" if key == "organ" else "e", stretch=key == "organ")
        table.tag_configure("bad", foreground="#b03a2e")
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=table.yview)
        scrollbar.pack(side="right", fill="y")
        table.configure(yscrollcommand=scrollbar.set)
        table.pack(side="left", fill="both", expand=True)

        def refresh(_=None):
            table.delete(*table.get_children())
            p = choices[current.get()]
            entries = self._hinge_series(p)
            has_field = self._has_saved_rans_field(p)
            edit.configure(state="normal" if has_field else "disabled")
            message.set("" if entries else "Задайте оси, чтобы вычислить моменты по сохранённому полю RANS.")
            show = lambda value: "—" if value is None or not np.isfinite(value) else f"{value:.6g}"
            for k, alpha in enumerate(p.alpha):
                for entry in entries:
                    x, y = entry.get("axis", (None, None))
                    chord = entry.get("chord")
                    ch = entry["ch"][k]
                    pressure, friction = entry.get("ch_pressure"), entry.get("ch_friction")
                    table.insert("", "end", tags=() if p.ok[k] else ("bad",), values=(
                        f"{alpha:g}", entry["name"], show(ch),
                        show(pressure[k] if pressure is not None else None),
                        show(friction[k] if friction is not None else None),
                        show(ch * (chord / p.chord_ref)**2 if chord is not None else None),
                        show(x), show(y), show(chord), "—" if not np.isfinite(ch) else ("да" if p.ok[k] else "нет")))

        def recalculate():
            if not self._edit_results_allowed() or getattr(self, "_hinge_pending", False):
                return
            label = current.get()
            p = choices[label]
            if not any(result is p for result in self.polars):
                messagebox.showinfo("Шарнирные моменты", "Этот расчёт изменился. Откройте список заново.",
                                    parent=window)
                return
            ctx = p.field_ctx
            specs = (ctx.get("solver_opts") or {}).get("hinges") or self._hinge_series(p)
            specs = tuple(spec for spec in specs if "body" in spec)

            def on_finish(replacement):
                if window.winfo_exists():
                    if replacement is not None:
                        choices[label] = replacement
                    refresh()

            def apply(hinges):
                edit.configure(state="disabled")
                message.set("Интегрирование нагрузки по сохранённому полю…")
                self._start_hinge_postprocess(p, hinges, on_finish)

            self._edit_hinge_axes(window, ctx["elements"], specs, apply, saved_field=True)

        edit = ttk.Button(controls, text="Задать оси и пересчитать…", command=recalculate)
        edit.pack(side="left", padx=(6, 0))
        selector.bind("<<ComboboxSelected>>", refresh)
        refresh()

    def _start_hinge_postprocess(self, p, hinges, on_finish):
        self._hinge_pending = True
        self.status.set("Шарнирные моменты по сохранённому полю RANS…")

        def job():
            try:
                new = core.recompute_rans_hinges(p, hinges)
                self.q.put(("hinge_done", p, new, on_finish, None))
            except Exception as error:  # noqa: BLE001
                self.q.put(("hinge_done", p, None, on_finish, (str(error), traceback.format_exc())))

        threading.Thread(target=job, daemon=True).start()

    def _finish_hinge_postprocess(self, old, new, on_finish, error):
        self._hinge_pending = False
        if error is not None:
            self.status.set("Ошибка пересчёта шарнирных моментов")
            self.show_error("Шарнирные моменты", *error)
        elif any(p is old for p in self.polars):
            self._remember_result_edit()
            self.replace_polar(old, new, preserve_undo=True)
            self._autosave()
            self.status.set(f"Шарнирные моменты пересчитаны · {new.label}")
        else:
            new = None
            self.status.set("Выбранный расчёт был изменён, шарнирные моменты не записаны.")
        on_finish(new)

    def _style(self, ax, xl, yl):
        ax.grid(alpha=0.3)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        if self.polars and ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)

    def _series(self, ax, x, y, ok, color, label, linestyle="-"):
        ax.plot(x, y, linestyle, color=color, lw=1.4, label=label)
        ax.plot(np.asarray(x)[ok], np.asarray(y)[ok], "o", color=color, ms=3.5)
        if (~ok).any():
            ax.plot(np.asarray(x)[~ok], np.asarray(y)[~ok], "x", color=color, ms=7, mew=1.5)

    def replot(self):
        for t in (self.t_cl, self.t_cd, self.t_cm):
            t.fig.clear()
        axl = self.t_cl.fig.add_subplot(111)
        hinges = [self._hinge_series(p) for p in self.polars]
        any_ch = any(hinges)
        axm = self.t_cm.fig.add_subplot(121 if any_ch else 111)
        axh = self.t_cm.fig.add_subplot(122) if any_ch else None
        axd1 = self.t_cd.fig.add_subplot(121)
        axd2 = self.t_cd.fig.add_subplot(122)
        any_cd = False
        for i, (p, entries) in enumerate(zip(self.polars, hinges)):
            c = COLORS[i % len(COLORS)]
            self._series(axl, p.alpha, p.cl, p.ok, c, p.label)
            self._series(axm, p.alpha, p.cm, p.ok, c, p.label)
            for j, entry in enumerate(entries):
                self._series(axh, p.alpha, entry["ch"], p.ok, c, f"{p.label} · {entry['name']}",
                             linestyle=("-", "--", "-.", ":")[j % 4])
            if not np.all(np.isnan(p.cd)):
                any_cd = True
                self._series(axd1, p.alpha, p.cd, p.ok, c, p.label)
                self._series(axd2, p.cd, p.cl, p.ok, c, p.label)
        self._style(axl, "α, °", "Cl")
        self._style(axm, "α, °", "Cm (относительно 1/4 хорды)")
        if axh is not None:
            self._style(axh, "α, °", "Ch (> 0 — по часовой стрелке)")
        if any_cd:
            self._style(axd1, "α, °", "Cd")
            self._style(axd2, "Cd", "Cl")
        else:
            axd1.text(0.5, 0.5, "Сопротивление даёт вязкий метод\n(и метод Эйлера — только волновое)",
                      ha="center", va="center", transform=axd1.transAxes, color="#555")
            axd1.set_axis_off(); axd2.set_axis_off()
        axl.set_title("× — расчёт не сошёлся или вне границ применимости метода", fontsize=8, color="#555")
        if not self.polars:
            for ax in (axl, axm, axd1, axd2):
                ax.clear()
                ax.set_axis_off()
            for ax in (axl, axm, axd1):
                self._empty(ax)
        for t in (self.t_cl, self.t_cd, self.t_cm):
            t.draw()
        self.plot_cp()
        self.plot_bl()

    EMPTY = "Результатов пока нет.\nЗадайте условия слева и нажмите «Рассчитать» (Ctrl+Enter)."

    def _empty(self, ax, text=None):
        """Пустое состояние графика: что здесь будет и как это получить."""
        ax.set_axis_off()
        ax.text(0.5, 0.5, text or self.EMPTY, ha="center", va="center", transform=ax.transAxes,
                color="#666", fontsize=11)

    def plot_cp(self):
        ax = self.t_cp.ax
        ax.clear()
        ax.set_axis_on()
        try:
            a = float(self.cp_alpha.get())
        except ValueError:
            if not self.polars:
                self._empty(ax)
            self.t_cp.draw()
            return
        for i, p in enumerate(self.polars):
            k = np.where(np.isclose(p.alpha, a))[0]
            if len(k) == 0:
                continue
            k = k[0]
            if k >= len(p.cp_x) or k >= len(p.cp) or p.cp_x[k] is None or p.cp[k] is None:
                # Сохранённое поле можно просматривать и без кривой Cp.
                continue
            ax.plot(p.cp_x[k], p.cp[k], "-", color=COLORS[i % len(COLORS)], lw=1.3,
                    label=p.label + ("" if p.ok[k] else " (НЕ сошёлся)"))
            if p.cp_inv is not None and k < len(p.cp_inv) and p.cp_inv[k] is not None:
                ax.plot(p.cp_x[k], p.cp_inv[k], ":", color=COLORS[i % len(COLORS)], lw=1.0,
                        label="  то же без вязкости")
        if self.polars and self.polars[-1].mach > 0:
            from .panel import critical_cp
            cs = critical_cp(self.polars[-1].mach)
            ax.axhline(cs, color="#999", ls="--", lw=0.8)
            ax.text(1.0, cs, " Cp*", va="center", color="#999", fontsize=8)
        ax.invert_yaxis()
        ax.set_title(f"α = {a:g}°")
        self._style(ax, "x/c", "Cp")
        self.t_cp.draw()

    def plot_bl(self):
        fig = self.t_bl.fig
        fig.clear()
        try:
            a = float(self.cp_alpha.get())
        except ValueError:
            if not self.polars:
                self._empty(fig.add_subplot(111))
            self.t_bl.draw()
            return
        axs = fig.subplots(2, 2, sharex=True)
        labels = [("cf_inf", "τ стенки / q∞ (трение)"), ("H", "H = δ*/θ"), ("dstar", "δ*/c"),
                  ("n", "Ñ (рост возмущений)")]
        found = False
        for i, p in enumerate(self.polars):
            k = np.where(np.isclose(p.alpha, a))[0]
            if not p.bl or len(k) == 0:
                continue
            found = True
            side = p.bl[k[0]]
            c = COLORS[i % len(COLORS)]
            for ax, (key, title) in zip(axs.ravel(), labels):
                for nm, ls in (("upper", "-"), ("lower", "--")):
                    d = side[nm]
                    ax.plot(d["x"], np.real(d[key]), ls, color=c, lw=1.2,
                            label=(p.label + (", верх" if nm == "upper" else ", низ")) if key == "cf_inf" else None)
                if key in ("H", "dstar"):
                    d = side["wake"]
                    ax.plot(d["x"], np.real(d[key]), ":", color=c, lw=1.0)
                ax.set_title(title, fontsize=9)
                ax.grid(alpha=0.3)
            if p.xtr_u is not None:
                for ax in axs.ravel():
                    ax.axvline(p.xtr_u[k[0]], color=c, lw=0.6, ls="-", alpha=0.5)
                    ax.axvline(p.xtr_l[k[0]], color=c, lw=0.6, ls="--", alpha=0.5)
        if not found:
            axs[0, 0].text(0.5, 0.5, "Распределения пограничного слоя\nдаёт вязкий метод",
                           ha="center", va="center", transform=axs[0, 0].transAxes, color="#555")
        else:
            axs[0, 0].legend(fontsize=7)
            axs[0, 0].axhline(0, color="#999", lw=0.6)
            axs[0, 1].set_ylim(1, min(8, axs[0, 1].get_ylim()[1]))
            axs[1, 1].axhline(9, color="#999", lw=0.6)
        for ax in axs[1]:
            ax.set_xlabel("x/c (вертикали — точки перехода; пунктир — низ; точки — след)")
        fig.suptitle(f"α = {a:g}°", fontsize=10)
        self.t_bl.draw()

    def plot_field(self):
        """Поле течения для последнего расчёта, в котором есть выбранный α."""
        if self.of_live.showing():
            self.of_live.redraw()
            return
        try:
            a = float(self.cp_alpha.get())
        except ValueError:
            messagebox.showinfo("Поле течения", "Сначала выполните расчёт и выберите α.")
            return
        cand = [p for p in self.polars if p.field_ctx is not None and np.isclose(p.alpha, a).any()]
        sel = [p for p in cand if p.label == self.fl_polar.get()]
        if not cand:
            messagebox.showinfo("Поле течения", "Для выбранного α нет расчёта с полем течения (поле строится "
                                "для вязкого, панельного и RANS-расчёта; для Эйлера — пока нет).")
            return
        if self.fl_polar.get() and not sel:
            messagebox.showinfo("Поле течения", f"В расчёте «{self.fl_polar.get()}» нет α = {a:g}°.")
            return
        p = sel[-1] if sel else cand[-1]
        k = int(np.where(np.isclose(p.alpha, a))[0][0])
        from .field import REGIONS, compute_field
        box = REGIONS[self.fl_reg.get()]
        key = (id(p), k, self.fl_reg.get(), getattr(self, "_field_generation", 0))
        if key in self._field_cache:
            self._draw_field(p.label, self._field_cache[key], key)
            return
        self.status.set(f"Поле течения: расчёт для α = {a:g}°…")

        def job():
            try:
                if p.method == "openfoam":
                    from .openfoam_field import read_field
                    f = read_field(p.field_ctx, box)
                else:
                    f = compute_field(p.field_ctx, k, box, chord_axes=True)
                self.q.put(("field", p.label, f, key))
            except Exception as e:  # noqa: BLE001
                self.q.put(("field_error", str(e), key))
        threading.Thread(target=job, daemon=True).start()

    # ------------------------------------------------------------ размерные силы
    def forces_dialog(self):
        """Силы в ньютонах по коэффициентам выбранного расчёта: ρ, V, хорда и размах."""
        if not self.polars:
            messagebox.showinfo("Силы", "Сначала выполните расчёт.")
            return
        w = tk.Toplevel(self)
        w.title("Размерные силы")
        w.transient(self)
        fr = ttk.Frame(w, padding=8)
        fr.pack(fill="both", expand=True)
        choices = self._polar_choices(self.polars)
        labels = list(choices)
        v_p = tk.StringVar(value=labels[-1])
        ttk.Label(fr, text="Расчёт").grid(row=0, column=0, sticky="w")
        ttk.Combobox(fr, textvariable=v_p, values=labels, state="readonly", width=60).grid(row=0, column=1,
                                                                                          columnspan=5, sticky="w")
        p0 = self.polars[-1]
        a_snd = 340.29
        vals = dict(rho=tk.StringVar(value="1.225"), v=tk.StringVar(value=f"{max(p0.mach, 0.05) * a_snd:.1f}" if np.isfinite(p0.mach) else ""),
                    c=tk.StringVar(value="1.0"), b=tk.StringVar(value="1.0"))
        for j, (k, t) in enumerate((("rho", "ρ, кг/м³"), ("v", "V∞, м/с"), ("c", "хорда c, м"), ("b", "размах b, м"))):
            ttk.Label(fr, text=t).grid(row=1, column=2 * j, sticky="e", padx=(6, 2))
            ttk.Entry(fr, textvariable=vals[k], width=8).grid(row=1, column=2 * j + 1, sticky="w")
        ttk.Label(fr, text="хорда c — физический размер опорной хорды расчёта (её значение в координатах — "
                  "в «Примечаниях»); V∞ по умолчанию — M·340,3 м/с. Для силы на 1 м размаха b = 1.",
                  foreground="#555", wraplength=700).grid(row=2, column=0, columnspan=8, sticky="w", pady=(2, 4))
        txt = tk.Text(fr, width=110, height=22, font="TkFixedFont")
        txt.grid(row=4, column=0, columnspan=8, sticky="nsew")
        out = {}

        def calc(*_):
            p = choices.get(v_p.get())
            if p is None or not any(q is p for q in self.polars):
                out.clear()
                txt.delete("1.0", "end")
                txt.insert("end", "Этот расчёт удалён или его точки изменены. Откройте окно размерных сил заново.")
                return
            try:
                rho, v, c, b = (float(vals[k].get().replace(",", ".")) for k in ("rho", "v", "c", "b"))
            except ValueError:
                messagebox.showerror("Силы", "Проверьте числа", parent=w)
                return
            f = core.dimensional_forces(p, rho, v, c, b)
            out["p"], out["f"] = p, f
            lines = [f"{p.label}",
                     f"q∞ = ρV²/2 = {f['q']:.1f} Па; S = c·b = {f['S']:.4g} м²; опорная хорда расчёта "
                     f"c = {p.chord_ref:.4g} (в координатах профиля), момент — относительно "
                     f"({p.xref[0]:.4g}; {p.xref[1]:.4g}).",
                     "L — подъёмная (⊥ потоку), D — сопротивление (вдоль потока), X, Y — по осям профиля; "
                     "M > 0 — на кабрирование.", "",
                     f"{'α, °':>7} {'Cl':>8} {'Cd':>9} {'Cm':>8} {'L, Н':>11} {'D, Н':>10} {'M, Н·м':>10} "
                     f"{'X, Н':>10} {'Y, Н':>11}"]
            for i, a in enumerate(p.alpha):
                lines.append(f"{a:7.2f} {p.cl[i]:8.4f} {p.cd[i]:9.5f} {p.cm[i]:8.4f} {f['L'][i]:11.2f} "
                             f"{f['D'][i]:10.3f} {f['M'][i]:10.3f} {f['X'][i]:10.3f} {f['Y'][i]:11.2f}")
            if "elem_L" in f:
                lines += ["", "По элементам (L, Н; D, Н — где рассчитано):"]
                for i, a in enumerate(p.alpha):
                    eL, eD = f["elem_L"][i], f["elem_D"][i]
                    if eL is None:
                        continue
                    parts = [f"эл. {j + 1}: L {l_:.2f}" + (f", D {d_:.3f}" if np.isfinite(d_) else "")
                             for j, (l_, d_) in enumerate(zip(eL, eD))]
                    lines.append(f"{a:7.2f}°  " + ";  ".join(parts))
            if f.get("hinge_M"):
                lines += ["", "Шарнирные моменты, Н·м. Положительный — по часовой стрелке на чертеже."]
                for i, a in enumerate(p.alpha):
                    parts = [f"{entry['name']}  {entry['M'][i]:.4g}" if np.isfinite(entry["M"][i])
                             else f"{entry['name']}  —" for entry in f["hinge_M"]]
                    lines.append(f"{a:7.2f}°  " + "  |  ".join(parts))
            txt.delete("1.0", "end")
            txt.insert("end", "\n".join(lines))

        def save():
            calc()
            if "f" not in out:
                return
            path = filedialog.asksaveasfilename(parent=w, defaultextension=".csv", filetypes=[("CSV", "*.csv")])
            if not path:
                return
            import csv
            p, f = out["p"], out["f"]
            hinge_moments = f.get("hinge_M", ())
            with open(path, "w", newline="", encoding="utf-8-sig") as fh:
                wr = csv.writer(fh, delimiter=";")
                wr.writerow(["alpha", "Cl", "Cd", "Cm", "L_N", "D_N", "M_Nm", "X_N", "Y_N"]
                            + [f"M_hinge_Nm [{entry['name']}]" for entry in hinge_moments])
                for i, a in enumerate(p.alpha):
                    wr.writerow([f"{a:g}"] + [f"{v_:.6g}" for v_ in (p.cl[i], p.cd[i], p.cm[i], f["L"][i], f["D"][i],
                                                                        f["M"][i], f["X"][i], f["Y"][i])]
                                + [f"{entry['M'][i]:.6g}" for entry in hinge_moments])
        bb = ttk.Frame(fr)
        bb.grid(row=3, column=0, columnspan=8, sticky="w")
        ttk.Button(bb, text="Рассчитать", command=calc).pack(side="left")
        ttk.Button(bb, text="Сохранить CSV…", command=save).pack(side="left", padx=6)
        calc()

    # ------------------------------------------------------------ анимация (GIF)
    def animate_dialog(self):
        """Нестационарный RANS для выбранного угла поляры RANS и GIF поля течения."""
        if getattr(self, "_anim_running", False) or (self.worker and self.worker.is_alive()):
            messagebox.showinfo("Анимация", "Дождитесь окончания текущего расчёта.")
            return
        try:
            a = float(self.cp_alpha.get())
        except ValueError:
            a = None
        cand = [p for p in self.polars if p.method == "rans" and p.field_ctx]
        sel = [p for p in cand if p.label == self.fl_polar.get()] or cand[-1:]
        if not sel:
            messagebox.showinfo("Анимация", "Анимация показывает развитие течения во времени, а это есть "
                                "только в нестационарном расчёте RANS.\n\nВязкий метод (панели + пограничный "
                                "слой) стационарный: поле течения для любого α — кнопка «Построить».\n\n"
                                "Для ролика: выберите метод RANS, посчитайте точку или поляру, затем снова "
                                "нажмите эту кнопку.", parent=self)
            return
        p = sel[-1]
        if a is None or not np.isclose(p.alpha, a).any():
            a = float(p.alpha[0])
        k = int(np.where(np.isclose(p.alpha, a))[0][0])
        from .animate import QUANTITIES
        w = tk.Toplevel(self)
        w.title("Анимация поля течения по времени")
        w.transient(self)
        fr = ttk.Frame(w, padding=10)
        fr.pack(fill="both", expand=True)
        ttk.Label(fr, text=f"{p.label}, α = {a:g}°", font="BoldFont").grid(row=0, column=0, columnspan=3,
                                                                                sticky="w", pady=(0, 6))
        v_t = tk.StringVar(value="4")
        v_n = tk.StringVar(value="40")
        v_sub = tk.StringVar(value="12")
        v_fe = tk.StringVar(value="2")
        v_start = tk.StringVar(value="steady")
        v_q = tk.StringVar(value=list(QUANTITIES)[0])
        v_reg = tk.StringVar(value="Весь профиль и след")
        v_sl = tk.BooleanVar(value=False)
        regs = {"Весь профиль и след": (-0.5, 2.5, -0.9, 0.9), "Профиль крупно": (-0.3, 1.5, -0.55, 0.55),
                "Задняя кромка и след": (0.6, 2.0, -0.45, 0.45)}
        rows = [("Время расчёта t·V∞/c (хорд пройдено потоком)", v_t,
                 "срыв вихрей за Cl_max — несколько периодов (~2–6); разгонный вихрь — 1–3"),
                ("Шагов по времени на одну хорду", v_n, "40 — обычно; 80–100 — мелкие вихри точнее"),
                ("Внутренних итераций Ньютона на шаг (не больше)", v_sub, "останавливаются раньше при падении невязки в 100 раз"),
                ("Кадр каждые N шагов", v_fe, "меньше — плавнее и тяжелее GIF")]
        for i, (t_, v_, h_) in enumerate(rows, start=1):
            ttk.Label(fr, text=t_).grid(row=i, column=0, sticky="w")
            ttk.Entry(fr, textvariable=v_, width=8).grid(row=i, column=1, sticky="w", padx=4)
            ttk.Label(fr, text=h_, foreground="#666").grid(row=i, column=2, sticky="w")
        i = len(rows) + 1
        others = [f"{float(x_):g}" for j_, x_ in enumerate(p.alpha)
                  if j_ != k and p.field_ctx["states"][j_] is not None]
        v_from = tk.StringVar(value=(min(others, key=lambda t_: abs(float(t_) - a)) if others else ""))
        ttk.Label(fr, text="Начало").grid(row=i, column=0, sticky="w")
        ttk.Radiobutton(fr, text="с установившегося решения этого угла (устойчиво ли течение)",
                        variable=v_start, value="steady").grid(row=i, column=1, columnspan=2, sticky="w")
        rf = ttk.Frame(fr)
        rf.grid(row=i + 1, column=1, columnspan=2, sticky="w")
        ttk.Radiobutton(rf, text="резкий поворот потока: начальное поле — решение при α =", variable=v_start,
                        value="pitch", state=("normal" if others else "disabled")).pack(side="left")
        ttk.Combobox(rf, textvariable=v_from, values=others, width=6, state="readonly").pack(side="left")
        ttk.Label(rf, text="°").pack(side="left")
        ttk.Radiobutton(fr, text="разгон из покоя (поток набирает скорость за 0,5 хорды пути — разгонный вихрь)",
                        variable=v_start, value="start").grid(row=i + 2, column=1, columnspan=2, sticky="w")
        i += 1
        ttk.Label(fr, text="Величина").grid(row=i + 2, column=0, sticky="w")
        ttk.Combobox(fr, textvariable=v_q, values=list(QUANTITIES), state="readonly",
                     width=28).grid(row=i + 2, column=1, columnspan=2, sticky="w")
        ttk.Label(fr, text="Область").grid(row=i + 3, column=0, sticky="w")
        ttk.Combobox(fr, textvariable=v_reg, values=list(regs), state="readonly",
                     width=28).grid(row=i + 3, column=1, columnspan=2, sticky="w")
        scales = {"логарифмическая — видны и слой у стенки, и слабый след, и вихри": "log",
                  "линейная": "linear"}
        v_sc = tk.StringVar(value=next(iter(scales)))
        ttk.Label(fr, text="Шкала цвета").grid(row=i + 4, column=0, sticky="w")
        cb_sc = ttk.Combobox(fr, textvariable=v_sc, values=list(scales), state="readonly", width=56)
        cb_sc.grid(row=i + 4, column=1, columnspan=2, sticky="w")
        Tooltip(cb_sc, "Завихренность у стенки в десятки–сотни раз больше, чем в следе и вихрях: в линейной "
                       "шкале видна только тонкая полоса у профиля. Логарифмическая — для завихренности и турбулентных величин (ω — всегда логарифмическая).")
        i += 1
        ttk.Checkbutton(fr, text="линии тока на кадрах (медленнее)", variable=v_sl).grid(
            row=i + 4, column=1, columnspan=2, sticky="w")
        ttk.Label(fr, text="Расчёт по времени — та же сетка и модель, что в поляре; на ЦП это минуты–десятки "
                  "минут (шагов = время × шагов на хорду).", foreground="#666", wraplength=560).grid(
            row=i + 5, column=0, columnspan=3, sticky="w", pady=(6, 0))

        def go():
            try:
                t_end = float(v_t.get().replace(",", "."))
                nsc = int(float(v_n.get()))
                nsub = int(float(v_sub.get()))
                fe = int(float(v_fe.get()))
                if t_end <= 0 or nsc < 2 or nsub < 1 or fe < 1:
                    raise ValueError
            except ValueError:
                messagebox.showerror("Анимация", "Проверьте числа: время > 0, шагов на хорду ≥ 2, итераций ≥ 1.",
                                     parent=w)
                return
            path = filedialog.asksaveasfilename(parent=w, title="Сохранить анимацию", defaultextension=".gif",
                                                initialfile=f"aero2d_a{a:g}.gif", filetypes=[("GIF", "*.gif")])
            if not path:
                return
            k_from = None
            if v_start.get() == "pitch":
                k_from = int(np.where(np.isclose(p.alpha, float(v_from.get())))[0][0])
            w.destroy()
            self._run_animation(p, k, t_end, nsc, nsub, fe, v_start.get(), QUANTITIES[v_q.get()],
                                regs[v_reg.get()], v_sl.get(), path, k_from, scales[v_sc.get()])
        b = ttk.Frame(fr)
        b.grid(row=i + 6, column=0, columnspan=3, sticky="e", pady=(10, 0))
        ttk.Button(b, text="Рассчитать и сохранить GIF", command=go).pack(side="right")
        ttk.Button(b, text="Отмена", command=w.destroy).pack(side="right", padx=6)

    def _run_animation(self, p, k, t_end, nsc, nsub, fe, start, qty, box, streamlines, path, k_from=None,
                       scale="log"):
        if not any(q is p for q in self.polars):
            messagebox.showinfo("Анимация", "Расчёт удалён или его точки изменены. Откройте окно анимации заново.", parent=self)
            return
        from .rans import RansControl
        self._anim_running = True
        self.stop_flag.clear()
        self.btn_stop.configure(state="normal")
        self._rans_ctl = RansControl()
        sopts = {}
        try:
            sopts = core.sst_resume_options(p.field_ctx, self.solver_settings(include_sst_inlet=False))
        except Exception:                                   # noqa: BLE001
            pass

        def job():
            try:
                def cb(text, frac):
                    self.q.put(("progress", text, 0.9 * frac))
                    return self.stop_flag.is_set()
                run = core.run_rans_unsteady(p.field_ctx, k, t_end, nsc, nsub, start, fe, cb,
                                             control=self._rans_ctl, solver_opts=sopts, k_from=k_from)
                from .animate import make_gif
                self.q.put(("progress", "Сборка GIF…", 0.9))
                nm = p.label.split(",")[0]
                ttl = f"{nm}, α = {run['alpha']:g}°"
                if run.get("alpha_from") is not None:
                    ttl = f"{nm}, α {run['alpha_from']:g}° → {run['alpha']:g}°"
                n = make_gif(run["mesh"], run["elements"], run, path, quantity=qty, box=box,
                             streamlines=streamlines, title=ttl, scale=scale,
                             progress=lambda i, n_: self.q.put(("progress", f"Сборка GIF: кадр {i}/{n_}",
                                                                0.9 + 0.1 * i / max(n_, 1))) and False)
                self._anim_last = run
                self.q.put(("anim_done", path, f"Анимация сохранена: {path} ({n} кадров, "
                                               f"{len(run['t'])} шагов, {run['status']})"))
            except Exception as e:  # noqa: BLE001
                self.q.put(("anim_error", f"{e}\n\n{traceback.format_exc(limit=3)}"))
        threading.Thread(target=job, daemon=True).start()

    def _show_gif(self, path):
        """Просмотр GIF в окне программы (Tk показывает кадры GIF сам)."""
        try:
            frames = []
            i = 0
            while True:
                try:
                    frames.append(tk.PhotoImage(file=path, format=f"gif -index {i}"))
                except tk.TclError:
                    break
                i += 1
        except Exception:                                   # noqa: BLE001
            return
        if not frames:
            return
        w = tk.Toplevel(self)
        w.title(os.path.basename(path))
        lab = ttk.Label(w, image=frames[0])
        lab.pack()
        w._frames = frames

        def step(j=0):
            if not w.winfo_exists():
                return
            lab.configure(image=frames[j % len(frames)])
            w.after(90, step, j + 1)
        step()

    RESIDUAL_MAPS = {"Невязка по ячейкам (RANS)": "final",
                     "Невязка · медиана окна": "median",
                     "Невязка · колебания окна": "oscillation",
                     "Невязка · до сгущения": "before"}

    @staticmethod
    def _residual_map(f, mode):
        """Return one value per visible triangle. Never average markers across a wall."""
        from .residual_window import WINDOW_SIZE

        data = f.get("residual", {})
        window = data.get("before" if mode == "before" else "current")
        caption = ""
        if window and mode != "final":
            count = window["count"]
            caption = f"Принято в окне {count}/{WINDOW_SIZE} · порядок {window['order']}"
            if count == WINDOW_SIZE:
                marker = "Кандидаты у профиля" if mode == "before" else "Высокая колеблющаяся невязка"
                caption += f" · {marker.lower()} в {len(window['xy'])} яч."
            if mode == "before":
                caption = f"До сгущения, итерация {window['iteration']} · " + caption
        if mode == "final":
            if "final" not in data:
                raise ValueError("Для этого угла нет сохранённой карты невязки RANS.")
            values = data["final"]
            xy, marker = data["worst_xy"], "Максимумы итоговой невязки"
            name = "lg невязки в ячейке (сохранённое поле)"
        else:
            if not window:
                if mode == "before":
                    raise ValueError("Выберите контрольный результат на исходной сетке эксперимента. "
                                     "Для этого угла нет среза до сгущения.")
                raise ValueError("Для этого угла нет статистики окна. Она собирается при стационарном расчёте RANS.")
            needed = 4 if mode == "oscillation" else 1
            if count < needed:
                raise ValueError(f"{caption}. Для карты нужно минимум {needed}.")
            xy = window["xy"] if count == WINDOW_SIZE else ()
            marker = marker if count == WINDOW_SIZE else ""
            if mode == "oscillation":
                values = window["oscillation"]
                name = "Размах без крайних значений, % от медианы"
            else:
                values = window["median"]
                name = "lg медианы нормированной невязки"
        z = np.asarray(values[data["tri_cells"]], float)
        if not np.isfinite(z).any():
            raise ValueError("В выбранной области нет значений невязки.")
        if mode == "oscillation":
            z, cmap, limits = 100. * z, "magma", (0., 100.)
        else:
            z = np.log10(np.maximum(z, 1e-30))
            hi = np.max(z[np.isfinite(z)])
            cmap, limits = "inferno", (hi - 6, hi)
        return z, cmap, name, limits, caption, xy, marker

    def _redraw_field(self):
        """Перерисовать уже рассчитанное поле (смена величины, линий тока)."""
        if self.of_live.showing():
            self.of_live.redraw()
            return
        last = getattr(self, "_field_last", None)
        if last:
            self._draw_field(*last)

    def _draw_field(self, label, f, key):
        p = self._field_key_polar(key)
        if p is None:
            return
        label = p.label
        previous = getattr(self, "_field_last", None)
        self._field_cache[key] = f
        if self.fl_polar.get() and self.fl_polar.get() != label:
            return
        try:
            if not np.isclose(float(self.cp_alpha.get()), p.alpha[key[1]]):
                return
        except (ValueError, IndexError):
            return
        if self.fl_reg.get() != key[2]:
            return
        self._field_last = (label, f, key)
        if f.get("openfoam"):
            from .openfoam_field import draw_field
            viewport=None
            if previous is not None and previous[2]==key and self.t_fl.fig.axes:
                old_ax=self.t_fl.fig.axes[0]
                viewport=(*old_ax.get_xlim(),*old_ax.get_ylim())
            draw_field(self.t_fl.fig, label, f, self.fl_qty.get(), viewport=viewport,
                       mesh=self.of_live.mesh.get(), streamlines=self.of_live.streamlines.get())
            self.t_fl.draw()
            self.status.set(f"OpenFOAM: показано поле итерации {f['step']:g}.")
            return
        fig = self.t_fl.fig
        fig.clear()
        ax = fig.add_subplot(111)
        X, Y = f["X"], f["Y"]
        qty = self.fl_qty.get()
        residual = self.RESIDUAL_MAPS.get(qty)
        caption = ""
        if qty.startswith("Давление"):
            z, cmap, name = f["cp"], "RdBu_r", "Cp"
            lo = max(np.nanpercentile(z, 1), -6.0)
            levels = np.linspace(lo, 1.0, 41)
        elif qty.startswith("Скорость"):
            z, cmap, name = f["speed"], "viridis", "|V| / V∞"
            levels = np.linspace(np.nanpercentile(z, 0.5), min(np.nanpercentile(z, 99.5), 3.0), 41)
        elif residual:
            try:
                z, cmap, name, levels, caption, markers, marker_label = self._residual_map(f, residual)
            except ValueError as exc:
                ax.set_axis_off()
                ax.text(.5, .5, str(exc), ha="center", va="center", transform=ax.transAxes, wrap=True)
                self.status.set(str(exc))
                self.t_fl.draw()
                return
        elif qty.startswith(("Число Маха", "Вихревая", "Переменная SA", "Энергия турб", "Удельная дисс")):
            key, cmap, name = {"Число": ("mach_local", "viridis", "M"),
                               "Вихре": ("mut", "magma", "μt / μ∞"),
                               "Перем": ("nut", "magma", "ν̃/ν∞ (переменная SA)"),
                               "Энерг": ("k_turb", "magma", "k / V∞²"),
                               "Удель": ("omega", "magma", "ω·c / V∞ (лог. шкала)")}[qty[:5]]
            if key not in f:
                z = None
                name = ("линии тока (k и ω есть только в модели k-ω SST)" if key in ("k_turb", "omega") and "mut" in f
                        else "линии тока (ν̃ есть только в модели SA)" if key == "nut" and "mut" in f
                        else "линии тока (эта величина есть только в расчёте RANS)")
            elif key == "omega":
                z = np.log10(np.maximum(f[key], 1e-30))
                levels = np.linspace(np.nanpercentile(z, 0.5), np.nanpercentile(z, 99.5) + 1e-9, 41)
                name = "lg(ω·c / V∞)"
            else:
                z = f[key]
                levels = np.linspace(np.nanmin(z), np.nanpercentile(z, 99.7) + 1e-9, 41)
        else:
            z, name = None, "линии тока"
        nk = {"Cp": "cp", "|V| / V∞": "speed"}.get(name, key if z is not None else None)
        if residual:
            c = ax.tripcolor(*f["tri"], facecolors=z, shading="flat", cmap=cmap,
                             vmin=levels[0], vmax=levels[-1], rasterized=True)
            fig.colorbar(c, ax=ax, label=name, shrink=0.85,
                         extend="max" if residual == "oscillation" else "min")
        elif z is not None and "node" in f and nk in f["node"]:
            # RANS: заливка по самой расчётной сетке (плавно внутри треугольников) — гладкий контур
            # тел, слой и след с той же детализацией, что в расчёте
            from matplotlib.tri import Triangulation
            xn, yn, tris = f["tri"]
            zn = f["node"][nk]
            if nk == "omega":
                zn = np.log10(np.maximum(zn, 1e-30))
            nrm = None
            if nk == "cp":                           # белый — ровно Cp = 0 (разрежение синее, напор красный)
                from matplotlib.colors import TwoSlopeNorm
                nrm = TwoSlopeNorm(vcenter=0.0, vmin=min(levels[0], -1e-3), vmax=max(levels[-1], 1e-3))
            c = ax.tripcolor(Triangulation(xn, yn, tris), zn, shading="gouraud", cmap=cmap,
                             norm=nrm, vmin=None if nrm else levels[0], vmax=None if nrm else levels[-1],
                             rasterized=True)
            fig.colorbar(c, ax=ax, label=name, shrink=0.85, extend="both")
        elif z is not None:
            c = ax.contourf(X, Y, z, levels=levels, cmap=cmap, extend="both")
            fig.colorbar(c, ax=ax, label=name, shrink=0.85)
        # The saved flow vectors belong to the final field, not the pre-split snapshot.
        if residual != "before" and (self.fl_lines.get() or z is None):
            ys = np.linspace(Y.min(), Y.max(), 34)
            seeds = np.column_stack([np.full_like(ys, X.min() + 1e-3 * (X.max() - X.min())), ys])
            U = np.nan_to_num(f["U"]); V = np.nan_to_num(f["V"])
            if z is None:      # только линии тока — цвет по скорости
                sp = ax.streamplot(X, Y, U, V, start_points=seeds, density=4, color=f["speed"],
                                   cmap="viridis", linewidth=1.0, arrowsize=0.6, broken_streamlines=False)
                fig.colorbar(sp.lines, ax=ax, label="|V| / V∞", shrink=0.85)
            else:
                dark = cmap in ("magma", "inferno", "viridis")      # на тёмной заливке — светлые линии
                # без стрелок: у линий тока от одного сечения они выстраиваются в столбик посреди картинки
                sp = ax.streamplot(X, Y, U, V, start_points=seeds, density=4, color="w" if dark else "k",
                                   linewidth=0.55, arrowstyle="-", broken_streamlines=False)
                if dark:
                    sp.lines.set_alpha(0.55)
                    sp.arrows.set_alpha(0.55)
        for bx, by in f.get("bodies", [f["body"]]):
            ax.fill(bx, by, facecolor="#3a3a3a", edgecolor="#d8d8d8", lw=0.6, zorder=3)
        if residual and len(markers):
            ax.plot(*markers.T, "o", mfc="none", mec="#00e5ff", ms=8 if residual == "final" else 4,
                    mew=1.2, zorder=5, label=marker_label)
            ax.legend(loc="upper right", fontsize=7)
        if "disp" in f:
            for dx, dy in f["disp"]:
                ax.plot(dx, dy, "-", color="#ffd400", lw=1.0, zorder=4)
            for wk in f.get("wakes", [f.get("wake")]):
                if wk is not None:
                    ax.plot(*wk, "--", color="#ffd400", lw=0.9, zorder=4)
        ax.set_xlim(X.min(), X.max())
        ax.set_ylim(Y.min(), Y.max())
        ax.set_aspect("equal")
        extra = "; жёлтым — граница вытеснения (контур + δ*) и линия следа" if "disp" in f else ""
        warn = "" if f.get("converged", True) else " — РАСЧЁТ НЕ СОШЁЛСЯ"
        ax.set_title(f"{label}, α = {f['alpha']:g}°{warn}\n{name}{extra}" +
                     ("\n" + caption if caption else ""), fontsize=9)
        shifted = np.any(f.get("origin", 0))
        ax.set_xlabel("(x−x₀)/c" if shifted else "x/c")
        ax.set_ylabel("(y−y₀)/c" if shifted else "y/c")
        self.t_fl.draw()
        self.status.set("Поле течения построено.")

    # ------------------------------------------------------------ сетка RANS
    MESH_FULL_VIEW = "Вся расчётная область"
    MESH_UPPER_FIELDS = (
        ("upper_refine_height", "Высота по нормали, c", "0", ""),
        ("upper_refine_size", "Размер ячейки, c", "0.003", ""),
    )
    MESH_FIELDS = [
        ("yplus", "y⁺ первой ячейки", "1", "1 — для SA без пристеночных функций; больше — грубее и быстрее"),
        ("ratio", "рост высоты слоя", "1.2", "целевое отношение высот соседних рядов (может уменьшаться в узких местах)"),
        ("layer_count", "Рядов у стенки (0 — авто)", "0", ""),
        ("bl_thickness", "толщина слоя четырёхуг., c", "0", "0 — авто: O-grid 0,006c; 0,02c у одного профиля, 0,01c с механизацией (до 0,3 ширины щели)"),
        ("n_surface", "точек на сторону (осн. эл.)", "0", "0 — как в контуре; у закрылков — пропорц. хорде. Для O-grid с механизацией оставьте 0."),
        ("near_size", "ячейки у стенок и в щелях, c", "0", "0 — авто: 0,004c у профиля, 0,001c с механизацией. Для O-grid с механизацией — 0,01c до подстройки под щель."),
        ("growth", "рост ячеек внешней области", "0", "0 — авто: 0,12 у профиля (точный Cd давления: NACA 0012 0,0060 при эталоне 0,0061), 0,25 с механизацией; размер = на краю слоя + доля × расстояние от края слоя"),
        ("wake_size", "ячейки по следу, c", "0.008", "сгущение по линиям следа за задними кромками"),
        ("wake_length", "длина сгущения следа, c", "1.2", "за самой дальней задней кромкой; след — для α от −4° до 20°"),
        ("wake_half_width", "полуширина сгущения, c", "0", "С-блок. 0 — сгущение только по линиям"),
        ("far_radius", "радиус внешней границы, c", "50", "20–100 хорд"),
        ("far_size", "ячейки на внешней границе, c", "8", ""),
        *MESH_UPPER_FIELDS,
    ]

    def _build_mesh_tab(self, nb):
        fr = ttk.Frame(nb)
        nb.add(fr, text="Сетка")
        self.t_mesh_frame = fr
        side = ttk.Frame(fr, padding=6)
        side.pack(side="left", fill="y")
        ttk.Label(side, text="Сетка для RANS", font="BoldFont").grid(row=0, column=0, columnspan=2,
                                                                                 sticky="w")
        self.mesh_vars = {}
        for r, (key, lbl, val, tip) in enumerate(self.MESH_FIELDS, start=1):
            v = tk.StringVar(value=val)
            self.mesh_vars[key] = v
            if key in ("upper_refine_height", "upper_refine_size"):
                continue  # эти два поля редактируются в отдельном окне
            ttk.Label(side, text=lbl).grid(row=2 * r + 1, column=0, sticky="w", pady=(3, 0))
            entry = ttk.Entry(side, textvariable=v, width=8)
            entry.grid(row=2 * r + 1, column=1, sticky="w", pady=(3, 0))
            if key == "layer_count":
                self._mesh_layer_count_entry = entry
                Tooltip(entry, "Число ячеек по нормали к стенке. При 0 программа подбирает его по толщине слоя. "
                               "При ручном числе рядов толщина рассчитывается по y⁺ и росту высоты. "
                               "Для слоя gmsh число рядов служит целью. "
                               "В режиме all-quad введите чётное число от 4. Для структурированной сетки "
                               "число рядов кратно удвоенному числу делений внешнего блока, с минимумом в две такие группы.")
            if key == "bl_thickness":
                self._mesh_bl_thickness_entry = entry
            if key == "wake_half_width":
                self._wake_half_width_entry = entry
                Tooltip(entry, "Полоса мелких внешних ячеек вокруг линий следа за последней задней кромкой. "
                               "0,05 — по 5% опорной хорды в обе стороны от линии.")
            if tip:
                ttk.Label(side, text=tip, foreground="#555", font="SmallFont", wraplength=230).grid(
                    row=2 * r + 2, column=0, columnspan=2, sticky="w")
        r0 = 2 * len(self.MESH_FIELDS) + 3
        self.mesh_wake = tk.BooleanVar(value=True)
        ttk.Checkbutton(side, text="сгущать по линиям следа", variable=self.mesh_wake,
                        command=self._sync_wake_band_control).grid(
            row=r0, column=0, columnspan=2, sticky="w", pady=(4, 0))
        self.mesh_gen = tk.StringVar(value=list(self.MESH_GENERATORS)[0])
        self.mesh_corner_fan = tk.BooleanVar(value=False)
        gcb = ttk.Combobox(side, textvariable=self.mesh_gen, values=list(self.MESH_GENERATORS),
                           state="readonly", width=30)
        gcb.grid(row=1, column=0, columnspan=2, sticky="we", pady=(4, 0))
        gcb.bind("<<ComboboxSelected>>", lambda _: self._sync_structured_controls())
        Tooltip(gcb, "С-блок — четырёхугольники у стенок и по следу, треугольники снаружи. "
                     "Слой gmsh — прежний гибридный генератор с веером у кромки. "
                     "All-quad — отдельный опытный режим: опорная С-сетка согласованно делится так, "
                     "чтобы все ячейки стали четырёхугольными. Высота первой пристеночной ячейки "
                     "подбирается под заданный y⁺. Число ячеек увеличивается; качество проверяйте "
                     "по таблице. Размеры внешних ячеек после деления приблизительные. "
                     "Четырёхугольники могут быть вытянутыми и скошенными. "
                     "Структурированная блочная — отдельный опытный генератор с регулярной "
                     "нумерацией внутри блоков и согласованными границами блоков. "
                     "Автоматический C/H/O blocking — отдельный опытный генератор с общими "
                     "параметрами сетки и прямоугольной внешней границей. В этом режиме "
                     "используются блоки следа; сгущение по невязким линиям тока разных углов "
                     "не применяется. Все ячейки проходят проверку Quality ≥ 0,5, Volume change ≤ 5 и Non-orthogonality ≤ 60°. При неудаче построение завершается с диагностикой. "
                     "O-grid blocking — опытный генератор с O-блоком вокруг каждого элемента, "
                     "согласованными внешними блоками и пределом 400 000 ячеек. "
                     "O-grid со следом — отдельная схема для двух контуров с полосой за закрылком. "
                     "C-grid по статье — отдельная схема NLR 7301 с шагом стенки по y⁺ и областью "
                     "10c перед профилем/сверху/снизу и 14c позади. Значение y⁺ задаёт первый шаг у стенки. "
                     "Хорда берётся из условий расчёта. Для NLR-валидации "
                     "доступна кнопка «Хорда c = 1». Угол расчёта не меняет построенную сетку.")
        self.mesh_structured_divisions = tk.StringVar(value="2")
        self.mesh_show_blocks = tk.BooleanVar(value=False)
        self._structured_controls = ttk.Frame(side)
        self._structured_controls.grid(row=2, column=0, columnspan=2, sticky="w", pady=(3, 0))
        self._structured_division_controls = ttk.Frame(self._structured_controls)
        self._structured_division_controls.grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(self._structured_division_controls, text="делений внешнего блока").grid(row=0, column=0, sticky="w")
        self.mesh_structured_entry = ttk.Entry(self._structured_division_controls,
                                               textvariable=self.mesh_structured_divisions, width=3)
        self.mesh_structured_entry.grid(row=0, column=1, sticky="w", padx=(5, 0))
        Tooltip(self.mesh_structured_entry, "Целое число от 2 до 4. Большее значение увеличивает "
                "разрешение внешних блоков и число ячеек. Используется только структурированным генератором.")
        ttk.Checkbutton(self._structured_controls, text="границы блоков", variable=self.mesh_show_blocks,
                        command=self.draw_mesh).grid(row=1, column=0, columnspan=2, sticky="w")
        self._reference_controls = ttk.Frame(self._structured_controls)
        self._reference_controls.grid(row=2, column=0, columnspan=2, sticky="w")
        ttk.Label(self._reference_controls, text="Область 10c/14c. Первый шаг задаётся через y⁺.",
                  foreground="#555", font="SmallFont", wraplength=230).grid(row=0, column=0, sticky="w")
        ttk.Button(self._reference_controls, text="Хорда c = 1", command=self._reference_chord_preset).grid(
            row=1, column=0, sticky="w", pady=(2, 0))
        self.mesh_vars["layer_count"].trace_add("write", self._sync_wall_layer_controls)
        self._sync_structured_controls()
        self.mesh_tr = tk.BooleanVar(value=True)
        cbt = ttk.Checkbutton(side, text="сгущать у точки перехода (SA-AFT)", variable=self.mesh_tr)
        cbt.grid(row=r0 + 1, column=0, columnspan=2, sticky="w", pady=(4, 0))
        Tooltip(cbt, "Только с моделью перехода SA-AFT: точки перехода заранее находятся вязким методом "
                     "(как XFOIL) при углах поляры, Ñкрит и числе Маха из окна; в зоне ±0,1 хорды вокруг них "
                     "шаг вдоль поверхности 0,001 хорды (обычно ~0,003). Переход в RANS решается на мелкой "
                     "сетке — точнее положение перехода и Cd.")
        r0 += 1
        self._corner_fan_checkbox = ttk.Checkbutton(side, text="Веер у выпуклых углов",
                                                     variable=self.mesh_corner_fan)
        self._corner_fan_checkbox.grid(row=r0 + 1, column=0, columnspan=2, sticky="w", pady=(4, 0))
        Tooltip(self._corner_fan_checkbox, "Опытный режим гибридной сетки. Для элемента с резким выпуклым углом "
                "пристеночные ряды замыкаются вокруг контура; внешнее сгущение по линиям следа остаётся. "
                "Контур и высота первого ряда при построении веера не меняются. "
                "После включения нужно заново построить сетку.")
        self._sync_structured_controls()
        r0 += 1
        self._upper_refinement_button = ttk.Button(side, text="Сгущение над закрылками…",
                                                   command=self.edit_upper_refinement)
        self._upper_refinement_button.grid(row=r0 + 1, column=0, columnspan=2, sticky="we", pady=(5, 0))
        ttk.Button(side, text="Построить и показать сетку", command=self.build_mesh_preview).grid(
            row=r0 + 2, column=0, columnspan=2, sticky="we", pady=(8, 2))
        ttk.Button(side, text="Параметры по умолчанию", command=self.reset_mesh_opts).grid(
            row=r0 + 3, column=0, columnspan=2, sticky="we", pady=2)
        self.mesh_info = tk.StringVar(value="Сетка строится для текущего профиля, первого Re и среднего α "
                                            "(по нему идут линии следа). Построенная здесь сетка используется "
                                            "в расчёте RANS, пока не изменены профиль, Re или параметры.")
        ttk.Label(side, textvariable=self.mesh_info, wraplength=240, justify="left").grid(
            row=r0 + 4, column=0, columnspan=2, sticky="w", pady=(6, 0))
        right = ttk.Frame(fr)
        right.pack(side="left", fill="both", expand=True)
        files = ttk.LabelFrame(fr, text="Файлы сетки · Fluent (.msh)", padding=(6, 2))
        files.pack(side="top", fill="x", before=side, padx=4, pady=(2, 4))
        actions = ttk.Frame(files)
        actions.pack(fill="x")
        self.mesh_import_button = ttk.Button(actions, text="Импорт…", command=self.import_fluent_preview)
        self.mesh_import_button.pack(side="left", padx=(0, 4))
        self.mesh_export_button = ttk.Button(actions, text="Экспорт…", command=self.export_preview_fluent_mesh)
        self.mesh_export_button.pack(side="left", padx=(0, 4))
        self.mesh_reset_import_button = ttk.Button(actions, text="К генератору",
                                                    command=self.clear_fluent_preview, state="disabled")
        self.mesh_reset_import_button.pack(side="left")
        Tooltip(self.mesh_import_button, "Открыть двумерную сетку Fluent Legacy ASCII (.msh).")
        Tooltip(self.mesh_export_button, "Сохранить сетку, показанную на этой вкладке, в Fluent Legacy ASCII (.msh).")
        Tooltip(self.mesh_reset_import_button, "Отключить импортированную сетку и вернуться к генератору Aero2D.")
        self.fluent_mesh_status = tk.StringVar(value="Источник: генератор Aero2D")
        source_label = ttk.Label(files, textvariable=self.fluent_mesh_status, justify="left", wraplength=480)
        source_label.pack(fill="x", anchor="w", pady=(2, 0))
        files.bind("<Configure>", lambda e: source_label.configure(wraplength=max(140, e.width - 18)))
        bar = ttk.Frame(right)
        bar.pack(side="top", fill="x")
        from .field import REGIONS
        ttk.Label(bar, text="  область: ").pack(side="left")
        self.mesh_reg = tk.StringVar(value=self.MESH_FULL_VIEW)
        cr = ttk.Combobox(bar, textvariable=self.mesh_reg, values=(self.MESH_FULL_VIEW, *REGIONS, "След закрылка"),
                          state="readonly", width=26)
        cr.pack(side="left")
        cr.bind("<<ComboboxSelected>>", lambda _: self.draw_mesh())
        from .rans_mesh import QUALITY_METRICS
        self._qm_names = {"нет (только сетка)": None}
        self._qm_names.update({v[0]: k for k, v in QUALITY_METRICS.items()})
        from .mesh_diagnostics import FACE_GUIDES
        self._qm_names.update({v[0]: k for k, v in FACE_GUIDES.items()})
        ttk.Label(bar, text="   качество: ").pack(side="left")
        self.mesh_qm = tk.StringVar(value="нет (только сетка)")
        cq_ = ttk.Combobox(bar, textvariable=self.mesh_qm, values=list(self._qm_names), state="readonly", width=20)
        cq_.pack(side="left")
        cq_.bind("<<ComboboxSelected>>", lambda _: (self._sync_quality_row(), self.draw_mesh()))
        # --- качество: итог, таблица показателей с нормами и гистограмма выбранного
        qp = ttk.LabelFrame(right, text="Качество сетки", padding=(6, 2))
        qp.pack(side="top", fill="x", padx=4, pady=(2, 4))
        self.mesh_qsum = tk.StringVar(value="Сетка ещё не построена — «Построить и показать сетку» слева "
                                            "или запустите расчёт RANS.")
        self.mesh_qsum_lbl = ttk.Label(qp, textvariable=self.mesh_qsum, font="BoldFont")
        self.mesh_qsum_lbl.grid(row=0, column=0, columnspan=2, sticky="w")
        self.mesh_qsum2 = tk.StringVar(value="")
        ttk.Label(qp, textvariable=self.mesh_qsum2, foreground="#555").grid(row=1, column=0, columnspan=2,
                                                                          sticky="w")
        cols = ("worst", "norm", "bad", "where")
        self.mesh_qt = ttk.Treeview(qp, columns=cols, show="tree headings", height=7, selectmode="browse")
        self.mesh_qt.heading("#0", text="Показатель")
        self.mesh_qt.column("#0", width=180, stretch=False)
        for c, t, w in zip(cols, ("Худшее", "Норма", "Хуже нормы", "Где худшая (x; y)"),
                           (60, 56, 88, 136)):
            self.mesh_qt.heading(c, text=t)
            self.mesh_qt.column(c, width=w, anchor="w" if c == "where" else "e", stretch=(c == "where"))
        for tag, col in (("ok", "#1e7b34"), ("warn", "#9a5b00"), ("bad", "#b03a2e")):
            self.mesh_qt.tag_configure(tag, foreground=col)
        self.mesh_qt.grid(row=2, column=0, sticky="nsew", pady=(2, 0))
        self.mesh_qt.bind("<<TreeviewSelect>>", lambda _: self._on_quality_row())
        self.mesh_qhint = tk.StringVar(value="Щёлкните строку — сетка раскрасится этим показателем.")
        ttk.Label(qp, textvariable=self.mesh_qhint, foreground="#555", wraplength=560).grid(
            row=3, column=0, sticky="w")
        self.mesh_hfig = Figure(figsize=(2.6, 1.6), dpi=100, layout="constrained")
        self.mesh_hcanvas = ThemedCanvas(self.mesh_hfig, master=qp)
        self.mesh_hcanvas.get_tk_widget().grid(row=2, column=1, rowspan=2, sticky="nsew", padx=(8, 0))
        ttk.Button(qp, text="Диагностика сетки…", command=self.show_preview_mesh_diagnostics).grid(
            row=4, column=0, sticky="w", pady=(3, 0))
        qp.columnconfigure(0, weight=1)
        self._mesh_qrows = {}
        self._draw_quality_hist(None)
        self.mesh_fig = Figure(figsize=(7, 5), dpi=100, layout="constrained")
        self.mesh_canvas = ThemedCanvas(self.mesh_fig, master=right)
        NavigationToolbar2Tk(self.mesh_canvas, right).update()
        self.mesh_canvas.get_tk_widget().pack(fill="both", expand=True)
        self._mesh = None            # (подпись, сетка)
        self._mesh_preview_request = None
        self._mesh_input_check_pending = False
        from .gui_mesh_brush import MeshBrush
        self.mesh_brush = MeshBrush(self, right, qp)
        from .gui_profile_points import ProfilePoints
        self.profile_points = ProfilePoints(self, qp, grid_row=7)
        Tooltip(self.mesh_brush.toggle, "Постройте гибридную сетку С-блока, затем выделите область "
                "левой кнопкой мыши. Радиус задаётся в долях хорды. Шаг уменьшается к центру мазка. "
                "Кисть не меняет пристеночные ряды. Перед рисованием выключите панораму и лупу.")

    def reset_mesh_opts(self):
        for key, _, val, _ in self.MESH_FIELDS:
            self.mesh_vars[key].set(val)
        self.mesh_wake.set(True)
        self.mesh_corner_fan.set(False)
        self.mesh_tr.set(True)
        self.mesh_structured_divisions.set("2")
        self._sync_structured_controls()

    def _sync_structured_controls(self):
        generator = self.MESH_GENERATORS.get(self.mesh_gen.get(), True)
        self._sync_wall_layer_controls()
        self._sync_wake_band_control()
        upper_button = self.__dict__.get("_upper_refinement_button")
        if upper_button is not None:
            upper_button.configure(state="normal" if generator is True else "disabled")
        corner_checkbox = self.__dict__.get("_corner_fan_checkbox")
        if corner_checkbox is not None:
            corner_checkbox.configure(state="normal" if generator is True else "disabled")
        if generator in ("structured", "icem", "ogrid", "ogrid_wake", "cgrid_reference"):
            self._structured_controls.grid()
        else:
            self._structured_controls.grid_remove()
            self.mesh_show_blocks.set(False)
        if generator == "structured":
            self._structured_division_controls.grid()
        else:
            self._structured_division_controls.grid_remove()
        reference_controls = self.__dict__.get("_reference_controls")
        if reference_controls is not None:
            if generator == "cgrid_reference":
                reference_controls.grid()
            else:
                reference_controls.grid_remove()
        if getattr(self, "_mesh", None):
            self.draw_mesh()

    def _sync_wall_layer_controls(self, *_):
        entry = self.__dict__.get("_mesh_layer_count_entry")
        if entry is None:
            return
        generator = self.MESH_GENERATORS.get(self.mesh_gen.get(), True)
        enabled = generator in self.WALL_LAYER_GENERATORS
        try:
            prescribed_count = enabled and int(self.mesh_vars["layer_count"].get()) > 0
        except ValueError:
            prescribed_count = False
        entry.configure(state="normal" if enabled else "disabled")
        self._mesh_bl_thickness_entry.configure(state="disabled" if prescribed_count else "normal")

    def _sync_wake_band_control(self):
        entry = self.__dict__.get("_wake_half_width_entry")
        if entry is not None:
            enabled = self.MESH_GENERATORS.get(self.mesh_gen.get(), True) is True and self.mesh_wake.get()
            entry.configure(state="normal" if enabled else "disabled")

    def edit_upper_refinement(self):
        win = tk.Toplevel(self)
        win.title("Сгущение над закрылками")
        win.transient(self)
        frame = ttk.Frame(win, padding=16)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, wraplength=340, justify="left",
                  text="Внешние ячейки над верхними поверхностями элементов 2 и далее. "
                       "Размеры в долях опорной хорды. Высота 0 выключает сгущение.").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))
        inputs = {}
        for row, (key, label, _, _) in enumerate(self.MESH_UPPER_FIELDS, start=1):
            inputs[key] = tk.StringVar(value=self.mesh_vars[key].get())
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w")
            ttk.Entry(frame, textvariable=inputs[key], width=11).grid(row=row, column=1, padx=(10, 0), pady=2)

        def apply():
            try:
                values = {key: float(var.get().replace(",", ".")) for key, var in inputs.items()}
                height, size = values["upper_refine_height"], values["upper_refine_size"]
                if not (np.isfinite(height) and height >= 0 and np.isfinite(size) and size > 0):
                    raise ValueError
            except ValueError:
                messagebox.showerror("Сетка", "Высота должна быть ≥ 0, размер ячейки > 0. "
                                              "Введите конечные числа.", parent=win)
                return
            for key, value in values.items():
                self.mesh_vars[key].set(repr(value))
            win.destroy()

        buttons = ttk.Frame(frame)
        buttons.grid(row=3, column=0, columnspan=2, pady=(12, 0), sticky="e")
        ttk.Button(buttons, text="Отмена", command=win.destroy).pack(side="right", padx=(6, 0))
        ttk.Button(buttons, text="Применить", command=apply).pack(side="right")
        win.bind("<Escape>", lambda _: win.destroy())
        win.grab_set()

    def _reference_chord_preset(self):
        """Apply only the explicitly requested unit reference chord."""
        self.cref.set("1")
        self.status.set("Опорная хорда c = 1. Остальные условия расчёта сохранены.")

    @staticmethod
    def _reference_mesh_notes(mesh):
        """Describe only guide information actually recorded by the generator."""
        report = getattr(mesh, "icem_report", {})
        guide = report.get("reference_wake_guide") or {}
        note = "\nОбласть 10c/14c. Опорная хорда задаётся в условиях расчёта."
        step = mesh.icem_report.get("reference_normal_step")
        if step is not None:
            note += f" Первый шаг {step:.4g} c."
        if report.get("slot_separator") == "curved":
            note += "\nВ щели построен криволинейный разделитель."
        if guide.get("applied"):
            method = str(guide.get("method", "")).lower()
            origin = "невязкая панельная оценка" if "panel" in method else "предварительное поле"
            note += "\nНаправляющие следа: " + origin
            try:
                angle = float(guide["alpha"])
            except (KeyError, ValueError, TypeError):
                angle = None
            if angle is not None and np.isfinite(angle):
                note += f" при фиксированном α = {angle:g}°"
            note += "."
        elif guide:
            note += "\nНаправляющие следа: геометрическая оценка."
        columns = report.get("reference_wake_columns") or []
        if columns:
            note += "\nПоперечных ячеек в полосах следа: " + ", ".join(str(int(count)) for _, count in columns) + "."
        return note

    MESH_GENERATORS = {"генератор: С-блок (качество лучше)": True,
                       "генератор: слой gmsh (сходится надёжнее)": False,
                       "генератор: all-quad (опытный)": "all_quad",
                       "генератор: структурированная блочная (опытный)": "structured",
                       "генератор: C/H/O blocking (Quality ≥ 0,5)": "icem",
                       "O-grid blocking (до 400 000 ячеек)": "ogrid",
                       "O-grid со следом закрылка": "ogrid_wake",
                       "C-grid по статье (NLR 7301)": "cgrid_reference"}
    WALL_LAYER_GENERATORS = (True, False, "all_quad", "structured", "icem", "ogrid", "ogrid_wake")

    def mesh_opts(self):
        from .rans_mesh import MeshOptions, validate_wall_layer_count
        generator = self.MESH_GENERATORS.get(self.mesh_gen.get(), True)
        wake_refine = self.mesh_wake.get()
        layer_count = 0
        if generator in self.WALL_LAYER_GENERATORS:
            try:
                layer_count = int(self.mesh_vars["layer_count"].get())
            except ValueError:
                raise ValueError("Сетка: число рядов у стенки — целое число, 0 — авто") from None
        kw = {}
        for key, lbl, _, _ in self.MESH_FIELDS:
            if key == "layer_count" or (layer_count > 0 and key == "bl_thickness"):
                continue
            if key == "wake_half_width" and (generator is not True or not wake_refine):
                continue
            if key in ("upper_refine_height", "upper_refine_size") and generator is not True:
                continue
            try:
                v = float(self.mesh_vars[key].get().replace(",", "."))
            except ValueError:
                raise ValueError(f"Сетка: «{lbl}» — не число") from None
            kw[key] = int(v) if key == "n_surface" else v
        if kw["yplus"] <= 0 or not 1.0 < kw["ratio"] < 2.0:
            raise ValueError("Сетка: y⁺ > 0, рост слоя от 1 до 2")
        width = kw.get("wake_half_width", 0.0)
        if not np.isfinite(width) or width < 0.0:
            raise ValueError("Сетка: полуширина сгущения должна быть конечной и неотрицательной")
        structured = generator == "structured"
        divisions = 2
        if structured:
            try:
                divisions = int(self.mesh_structured_divisions.get().strip())
                if not 2 <= divisions <= 4:
                    raise ValueError
            except (ValueError, AttributeError):
                raise ValueError("Структурированная сетка: делений внешнего блока — целое число от 2 до 4") from None
        validate_wall_layer_count(layer_count, all_quad=generator == "all_quad",
                                  structured=structured, structured_subdivisions=divisions)
        return MeshOptions(wake_refine=wake_refine, transition_refine=None if self.mesh_tr.get() else False,
                           cblock=generator is not False, all_quad=generator == "all_quad",
                           corner_fan=generator is True and bool(
                               self.__dict__.get("mesh_corner_fan") and self.mesh_corner_fan.get()),
                           layer_count=layer_count,
                           structured=structured, structured_subdivisions=divisions,
                           icem=generator == "icem", ogrid=generator in ("ogrid", "ogrid_wake", "cgrid_reference"),
                           ogrid_wake=generator == "ogrid_wake", cgrid_reference=generator == "cgrid_reference", **kw)

    @staticmethod
    def _same_mesh_mode(mesh, opts):
        """Reuse a stored grid only with the same generator and generation."""
        from .rans_mesh import ALL_QUAD_GENERATION, STRUCTURED_GENERATION, ICEM_GENERATION, OGRID_GENERATION
        reference = bool(getattr(opts, "cgrid_reference", False))
        if bool(getattr(mesh, "cgrid_reference", False)) != reference:
            return False
        ogrid = bool(getattr(opts, "ogrid", False)) or reference
        if bool(getattr(mesh, "ogrid", False)) != ogrid:
            return False
        if ogrid:
            return (getattr(mesh, "ogrid_generation", None) == OGRID_GENERATION
                    and bool(getattr(mesh, "ogrid_wake", False)) == bool(getattr(opts, "ogrid_wake", False))
                    and getattr(mesh, "ogrid_quality_passed", False))
        icem = bool(getattr(opts, "icem", False))
        if bool(getattr(mesh, "icem", False)) != icem:
            return False
        if icem:
            return getattr(mesh, "icem_generation", None) == ICEM_GENERATION
        structured = bool(getattr(opts, "structured", False))
        if bool(getattr(mesh, "structured", False)) != structured:
            return False
        if structured:
            return (getattr(mesh, "structured_generation", None) == STRUCTURED_GENERATION
                    and getattr(mesh, "structured_subdivisions", None) == getattr(opts, "structured_subdivisions", 2))
        wanted = bool(getattr(opts, "all_quad", False))
        if bool(getattr(mesh, "all_quad", False)) != wanted:
            return False
        return not wanted or getattr(mesh, "all_quad_generation", 1) == ALL_QUAD_GENERATION

    @staticmethod
    def _mesh_singular_points(mesh, trailing_edges):
        """Strict blocking counts every cell; legacy metadata keeps its fan rule."""
        points = getattr(mesh, "quality_singular_points", None)
        if getattr(mesh, "icem", False) and getattr(mesh, "icem_generation", 0) >= 2:
            return points if points is not None and len(points) == 0 else []
        if points is not None:
            return points
        if getattr(mesh, "all_quad", False) or getattr(mesh, "structured", False) or getattr(mesh, "icem", False):
            return []
        return [] if str(getattr(mesh, "generator", "")).startswith("С-блок") else trailing_edges

    @staticmethod
    def _mesh_signature(af, re, alpha, opts, chord=None):
        els = af if isinstance(af, list) else [af]
        xy = np.concatenate([np.r_[e.x, e.y] for e in els])
        # угол атаки в подпись не входит: сетка от него не зависит (MeshOptions.wake_alphas)
        signature = (len(xy), round(float(xy.sum()), 9), round(float((xy ** 2).sum()), 9), float(re), repr(opts))
        if chord is not None:
            signature += (float(chord),)
        if getattr(opts, "ogrid", False) or getattr(opts, "cgrid_reference", False):
            from .rans_mesh import OGRID_GENERATION
            signature += (OGRID_GENERATION,)
        elif getattr(opts, "icem", False):
            from .rans_mesh import ICEM_GENERATION
            signature += (ICEM_GENERATION,)
        elif getattr(opts, "structured", False):
            from .rans_mesh import STRUCTURED_GENERATION
            signature += (STRUCTURED_GENERATION,)
        elif getattr(opts, "all_quad", False):
            from .rans_mesh import ALL_QUAD_GENERATION
            signature += (ALL_QUAD_GENERATION,)
        return signature

    @staticmethod
    def _structured_block_sides(mesh):
        """Logical block sides for an optional overlay; no triangulation diagonals."""
        sides = []
        if not getattr(mesh, "structured", False):
            return sides
        for block in getattr(mesh, "structured_blocks", ()):
            ids = np.asarray(block.get("node_ids", ()), dtype=int)
            if ids.ndim == 2 and min(ids.shape) >= 2:
                for edge in (ids[0, :], ids[-1, :], ids[:, 0], ids[:, -1]):
                    sides.append(mesh.nodes[edge])
        return sides

    @staticmethod
    def _structured_block_info(mesh):
        if not getattr(mesh, "structured", False):
            return ""
        shapes = [np.shape(block.get("node_ids", ())) for block in getattr(mesh, "structured_blocks", ())]
        sizes = [(s[0] - 1, s[1] - 1) for s in shapes if len(s) == 2 and min(s) >= 2]
        if not sizes:
            return "\nСтруктурированные блоки: нет данных."
        ni, nj = zip(*sizes)
        span = lambda a: str(min(a)) if min(a) == max(a) else f"{min(a)}–{max(a)}"
        return f"\nБлоков: {len(sizes)}; ячеек по направлениям блока: {span(ni)} × {span(nj)}."

    @staticmethod
    def _wall_layer_info(mesh, chord, show_requested=True):
        parts = []
        counts = getattr(mesh, "wall_layer_counts", ())
        target = getattr(mesh, "wall_layer_target_thickness", None)
        requested = (getattr(mesh, "mesh_opts", None) or {}).get("layer_count", 0)
        if counts:
            if all(count == counts[0] for count in counts):
                parts.append(f"Рядов у стенки — {counts[0]}.")
            else:
                parts.append("Рядов у стенки по элементам — " + ", ".join(map(str, counts)) + ".")
        elif requested and show_requested:
            parts.append(f"Целевое число рядов у стенки — {requested}.")
        if target is not None and chord:
            parts.append(f"Расчётная толщина слоя — {target / chord:.4g} c.")
        return " ".join(parts)

    def _openfoam_conditions(self):
        return (self._num(self.mach, "Число Маха M", 0.0, 0.3, example="0,15"),
                self._num(self.a0, "Угол атаки: от", -90, 90, example="4"),
                self._num(self.re, "Число Рейнольдса Re (одно значение)", 1e3, 1e9, example="1e6"))

    def _mesh_inputs(self):
        af = self.get_config()
        if self.method.get() == "openfoam":
            mach, alpha, re = self._openfoam_conditions()
            alphas, re_ = [alpha], [re]
        else:
            mach, alphas, niter, re_, ncrit, xtr = self._params()
        opts = self.mesh_opts()
        if self.method.get() == "rans":
            # модель перехода — сгущение у точек перехода (Ñкрит, M, углы поляры — из окна)
            from .rans import transition_mesh_options
            try:
                so = self.solver_settings()
            except ValueError:
                so = {}
            opts = transition_mesh_options(opts, so, alphas, mach)
        chord = self._cref(1.0 if isinstance(af, list) and self.src.get() != "mfile" else None)
        els = af if isinstance(af, list) else [af]
        if not chord:
            chord = float(max(np.max(e.x) for e in els) - min(np.min(e.x) for e in els))
        a_mid = float(np.median(alphas))
        return els, re_[0], a_mid, opts, chord, self._mesh_signature(af, re_[0], a_mid, opts, chord)

    def _current_mesh_signature(self):
        if imported := self.__dict__.get("_fluent_import"):
            return ("fluent-import", id(imported[0]))
        try:
            return self._mesh_inputs()[-1]
        except Exception:  # незавершённый ввод или недоступный файл профиля
            return None

    def _schedule_mesh_input_check(self, *_):
        if not (self.__dict__.get("_mesh") or self.__dict__.get("_mesh_preview_request")):
            return
        if not self.__dict__.get("_mesh_input_check_pending"):
            self._mesh_input_check_pending = True
            self.after_idle(self._invalidate_stale_mesh)

    def _invalidate_stale_mesh(self):
        self._mesh_input_check_pending = False
        mesh = self.__dict__.get("_mesh")
        request = self.__dict__.get("_mesh_preview_request")
        if mesh is None and request is None:
            return None
        sig = self._current_mesh_signature()
        stale_request = request is not None and request[1] != sig
        if stale_request:
            self._mesh_preview_request = None
        if (mesh is not None and mesh[0] != sig) or (mesh is None and stale_request):
            message = "Параметры изменились. Постройте сетку для текущего профиля."
            self._clear_mesh_preview(message)
            if not self.worker or not self.worker.is_alive():
                self.status.set(message)
        return sig

    def _clear_mesh_preview(self, message):
        if editor := self.__dict__.get("profile_points"):
            editor.invalidate()
        if brush := self.__dict__.get("mesh_brush"):
            brush.bind_grid()
        self._mesh = None
        self._mesh_rejection = None
        self._mesh_cq = None
        self._preview_diagnostics = None
        self._mesh_face_cq = {}
        self._mesh_qrows = {}
        self.mesh_qt.delete(*self.mesh_qt.get_children())
        self.mesh_qsum.set("Постройте сетку для текущих параметров.")
        self._set_foreground(self.mesh_qsum_lbl, "#555")
        self.mesh_qsum2.set("")
        self.mesh_qhint.set("")
        self._draw_quality_hist(None)
        self.mesh_fig.clear()
        self.mesh_canvas.draw_idle()
        self.mesh_info.set(message)

    def build_mesh_preview(self):
        if self.__dict__.get("_fluent_import"):
            self._show_fluent_preview()
            return
        try:
            els, re, a_mid, opts, chord, sig = self._mesh_inputs()
        except Exception as e:  # noqa: BLE001
            self._mesh_preview_request = None
            self._show_mesh_preview_error(str(e))
            return
        request = (object(), sig)
        self._mesh_preview_request = request
        if self.__dict__.get("_mesh") and self._mesh[0] != sig:
            self._clear_mesh_preview("Строю сетку…")
        else:
            self.mesh_info.set("Строю сетку…")
        if not self.worker or not self.worker.is_alive():
            self.status.set("Строю сетку…")

        def job():
            from .icem_quality import ICEMQualityError
            try:
                from .rans import mesh_for
                from .mesh_check import validate_rans_mesh
                from .rans_mesh import Mesh
                m = mesh_for(els, a_mid, re, chord, opts=opts)
                if isinstance(m, Mesh):
                    validate_rans_mesh(m)
                self.q.put(("mesh_preview", request, m, re, chord))
            except ICEMQualityError as e:
                m = getattr(e, "mesh", None)
                if getattr(opts, "ogrid", False) and getattr(m, "ogrid", False):
                    self.q.put(("mesh_preview", request, m, re, chord, str(e)))
                else:
                    self.q.put(("mesh_preview", request, None, re, chord, str(e)))
            except Exception as e:  # noqa: BLE001
                self.q.put(("mesh_preview", request, None, re, chord, str(e)))
        threading.Thread(target=job, daemon=True).start()

    def _show_mesh_preview_error(self, text):
        from .icem_ogrid_exterior import SLOT_DIAGNOSTICS_MARKER

        summary, separator, details = text.partition(SLOT_DIAGNOSTICS_MARKER)
        message = "Ошибка построения сетки: " + summary
        self._clear_mesh_preview(message)
        if not self.worker or not self.worker.is_alive():
            self.status.set(message)
        if separator:
            self.show_error("Сетка", summary, separator.lstrip() + details)
        else:
            messagebox.showerror("Сетка", text)

    def _finish_mesh_preview(self, request, mesh, re, chord, rejection=None):
        if request is not self.__dict__.get("_mesh_preview_request"):
            return
        if request[1] != self._invalidate_stale_mesh():
            return
        self._mesh_preview_request = None
        if mesh is None:
            self._show_mesh_preview_error(rejection)
        else:
            self._set_mesh(request[1], mesh, re, chord, rejection)

    @staticmethod
    def _section_info(mesh, chord):
        from .mesh_sections import mesh_sections

        measured = mesh_sections(mesh, chord)
        lines = []
        gap = measured["gap"]
        if gap:
            i, j = gap["pair"]
            lines.append(f"Щель {i+1}–{j+1} ({gap['length']/chord:.5g}c). "
                         f"Интервалов {gap['count']}, макс. шаг {gap['largest']/chord:.3g}c.")
        wake = measured["wake"]
        if wake:
            lines.append(f"За кромкой на 0,25c по x. На высоте ±0,05c интервалов {wake['count']}, "
                         f"макс. шаг {wake['largest']/chord:.3g}c.")
        return "".join("\n" + line for line in lines)

    def _set_mesh(self, sig, m, re, chord, rejection=None):
        from .rans_mesh import quality, cell_quality, quality_summary
        if brush := self.__dict__.get("mesh_brush"):
            brush.bind_grid(None if rejection or self.__dict__.get("_fluent_import") else m, re, chord)
        self._mesh = (sig, m)
        self._mesh_rejection = rejection
        self._preview_diagnostics = (m, chord, re)
        q = quality(m)
        self._mesh_cq = cell_quality(m)
        from .mesh_diagnostics import face_quality_rows
        advisory, self._mesh_face_cq = face_quality_rows(m)
        wall = m.face_tag == 1
        wc = m.face_cells[wall, 0]
        dn = np.einsum("ij,ij->i", m.face_center[wall] - m.centroid[wc], m.face_normal[wall])
        h1_over_c = float(np.median(2 * dn)) / chord
        cf = 0.026 * re ** (-1 / 7)
        yp = h1_over_c * re * np.sqrt(cf / 2)
        # задние кромки — самые дальние по x узлы стенки каждого тела (вершины вееров)
        wf = np.where(m.face_tag == 1)[0]
        te = []
        for b in np.unique(m.face_body[wf]):
            nd = np.unique(m.face_nodes[wf[m.face_body[wf] == b]])
            te.append(m.nodes[nd[np.argmax(m.nodes[nd, 0])]])
        # особые точки (вершины вееров у острых кромок) — только у запасной сетки gmsh с веером;
        # у С-блока слой продолжается по разрезу за кромкой, особых точек нет
        rows = quality_summary(m, self._mesh_cq, singular=self._mesh_singular_points(m, te))
        fmt = lambda r: (f"{r['worst']:.0f}" if r["key"] == "vol_ratio" else f"{r['worst']:.1f}°"
                         if r["key"] in ("angle", "nonortho") else f"{r['worst']:.3f}")
        mark = {"ok": "✓", "warn": "!", "bad": "✗", "na": "–"}
        self.mesh_qt.delete(*self.mesh_qt.get_children())
        self._mesh_qrows = {}
        for r in rows + advisory:
            where = (f"{r['xy'][0]:.5g}; {r['xy'][1]:.5g}" + (" (ЗК)" if r["note"] else "")
                     if r["xy"] is not None else "—")
            shown = fmt(r) if r["worst"] is not None else "—"
            count = f"{r['n_bad']:,}".replace(",", " ") if r["worst"] is not None else "—"
            iid = self.mesh_qt.insert("", "end", text=f"{mark[r['status']]}  {r['name']}", tags=(r["status"],),
                                      values=(shown, r["norm"], count, where))
            self._mesh_qrows[iid] = r
        worst = {"ok": 0, "warn": 1, "bad": 2}
        st = max(worst[r["status_rest"]] for r in rows)
        only_singular = any(r["status"] != r["status_rest"] for r in rows)
        verdict = ["базовые показатели в норме", "есть замечания", "есть плохие ячейки"][st]
        if rejection:
            st = 2
            verdict = "сетка не прошла проверку. Расчёт отключён"
        self.mesh_qsum.set(f"Итог: {verdict}")
        self.mesh_qsum2.set(f"Ячеек {q['cells']:,} (четырёхугольников {q['quads']:,}), оценка y⁺ по высоте ≈ {yp:.2f}"
                            .replace(",", " ") + ("; вершины острых кромок (ЗК) в итог не входят"
                                                  if only_singular else ""))
        self._set_foreground(self.mesh_qsum_lbl, ["#1e7b34", "#9a5b00", "#b03a2e"][st])
        readiness = rejection if rejection else "Эта сетка будет использована в расчёте RANS."
        sections = "" if rejection else self._section_info(m, chord)
        layers = self._wall_layer_info(m, chord)
        detail = ""
        if brush_info := getattr(m, "brush_refinement", None):
            detail = f"\nКисть сгущения добавила {brush_info['added']:,} ячеек за последнее применение.".replace(",", " ")
        if getattr(m, "ogrid", False):
            report = m.icem_report
            source_label = "Пристеночных областей" if getattr(m, "cgrid_reference", False) else "O-блоков"
            detail = (f"\n{source_label}: {len(report['source_layers'])}. "
                      f"Ячеек у тел: {report['layer_cells']:,}, в ближней области: "
                      f"{report['near_exterior_cells']:,}, в дальней: {report['far_cells']:,}."
                      .replace(",", " "))
            detail += "\n" + m.icem_topology + "."
            if getattr(m, "cgrid_reference", False):
                detail += self._reference_mesh_notes(m)
            if report.get("compact_layout_reason"):
                detail += " Компактный каркас не подошёл по форме щели или стыкам."
            if report.get("wake"):
                wake = report["wake"]
                detail += f"\nНаружных блоков: {report['outer_blocks']}. Блок следа за закрылком."
                if wake['graded_length']:
                    detail += f" Длина зоны сгущения от кромки: {wake['requested_length']:g} c."
                else:
                    detail += " Заданная длина лежит в пределах ближнего блока."
            elif getattr(m, "ogrid_wake", False) and not rejection:
                detail += "\nСгущение следа выключено."
            else:
                detail += "\nСлед разрешается внешними блоками."
        self.mesh_info.set(
            f"Построение: {getattr(m, 'generator', 'gmsh')}.\n"
            f"Опорная хорда c = {chord:.8g} (в координатах профиля).\n"
            f"Граней на стенках: {q['wall_faces']}. Высота первой ячейки ≈ {h1_over_c:.2e} c, оценка y⁺ ≈ {yp:.2f} "
            f"(по полной высоте и Cf пластины). {readiness}" + sections +
            (f"\n{layers}" if layers else "") + self._structured_block_info(m) + detail +
            ("\n⚠ y⁺ > 2: для модели SA без пристеночных функций слой у стенки грубоват." if yp > 2 else "") +
            ("\n⚠ Резкий скачок размеров соседних ячеек (> 300): возможен развал счёта — уменьшите "
             "«рост ячеек внешней области» или «ячейки у стенок и в щелях»." if q["vol_ratio_max"] > 300 else ""))
        if rejection:
            self.status.set(rejection)
        elif not self.worker or not self.worker.is_alive():
            self.status.set(f"Сетка построена. Ячеек {q['cells']:,}. {readiness}".replace(",", " "))
        # сразу показать самый плохой показатель (без особых точек): где проблема — видно без щелчка
        if st > 0:
            iid = max((k for k, r in self._mesh_qrows.items() if "status_rest" in r),
                      key=lambda k: worst[self._mesh_qrows[k]["status_rest"]])
            self.mesh_qm.set(self._mesh_qrows[iid]["name"])
        self._sync_quality_row()
        self.draw_mesh()

    def _on_quality_row(self):
        """Строка таблицы качества выбрана: раскраска сетки и гистограмма этого показателя."""
        sel = self.mesh_qt.selection()
        if not sel or sel[0] not in self._mesh_qrows:
            return
        r = self._mesh_qrows[sel[0]]
        note = " Справочно. Для каждой ячейки показано худшее значение по её граням." if r["key"] in self._mesh_face_cq else ""
        self.mesh_qhint.set(f"{r['name']}: {r['hint']}.{note}" + (" ЗК — вершина острой задней кромки: там худшая "
                            "ячейка неизбежна (веер слоя сходится в точку)." if r["note"] else ""))
        if self.mesh_qm.get() != r["name"]:
            self.mesh_qm.set(r["name"])
            self.draw_mesh()
        self._draw_quality_hist(r["key"])

    def _sync_quality_row(self):
        """Показатель выбран в списке над рисунком — выделить его строку в таблице."""
        for iid, r in self._mesh_qrows.items():
            if r["name"] == self.mesh_qm.get():
                if self.mesh_qt.selection() != (iid,):
                    self.mesh_qt.selection_set(iid)
                self._draw_quality_hist(r["key"])
                return
        self.mesh_qt.selection_remove(*self.mesh_qt.selection())
        self.mesh_qhint.set("Щёлкните строку — сетка раскрасится этим показателем.")
        self._draw_quality_hist(None)

    def _draw_quality_hist(self, key):
        """Гистограмма показателя (как в ICEM): число ячеек по интервалам, граница нормы."""
        from .rans_mesh import quality_norms, QUALITY_METRICS
        fig = self.mesh_hfig
        fig.clear()
        cq = getattr(self, "_mesh_cq", None)
        ax = fig.add_subplot(111)
        if key is None or cq is None:
            ax.set_axis_off()
            ax.text(0.5, 0.5, "выберите показатель\nв таблице", ha="center", va="center", color="#666",
                    transform=ax.transAxes)
            self.mesh_hcanvas.draw_idle()
            return
        from .mesh_diagnostics import FACE_GUIDES
        if key in FACE_GUIDES:
            name, good, higher, _ = FACE_GUIDES[key]
            v = self._mesh_face_cq[key].compressed()
            if not len(v):
                ax.set_axis_off()
                ax.text(.5, .5, "нет подходящих граней", ha="center", va="center", transform=ax.transAxes)
                self.mesh_hcanvas.draw_idle()
                return
        else:
            name = QUALITY_METRICS[key][0]
            v = cq[key]
            current = getattr(self, "_mesh", None)
            good, _, higher = quality_norms(current[1] if current else None)[key]
        if key == "face_offset":
            # Keep a visible overflow bin rather than letting an outlier hide the bulk.
            bins = np.r_[np.linspace(0.0, 1.5, 13), 1.625]
            bins[bins == good] = np.nextafter(good + 1e-10, np.inf)
            ax.set_xticks([0., .5, 1., 1.5], ["0", "0,5", "1", "≥1,5"])
        elif key == "face_balance":
            bins = np.unique(np.r_[np.linspace(0, .5, 11), good])
        elif key in ("det", "quality"):
            bins = np.linspace(0.0, 1.0, 11)
        elif key == "vol_ratio":
            bins = np.geomspace(1.0, max(10.0, float(v.max()) * 1.01), 12)
            ax.set_xscale("log")
        else:
            bins = np.linspace(0.0, 90.0, 10)
        h, e = np.histogram(np.clip(v, bins[0], bins[-1]), bins=bins)
        c = e[:-1] if key != "vol_ratio" else np.sqrt(e[:-1] * e[1:])
        good_bin = (c >= good) if higher else (c <= good)
        nz = h > 0
        ax.bar(e[:-1][nz], h[nz], width=np.diff(e)[nz], align="edge", log=True,
               color=np.where(good_bin[nz], "#7fb88a", "#e0907f"), edgecolor="white", linewidth=0.5)
        ax.set_xlim(e[0], e[-1])
        ax.axvline(good, color="#333", lw=1, ls="--")
        ax.set_title(name, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_ylabel("ячеек", fontsize=7)
        self.mesh_hcanvas.draw_idle()

    def draw_mesh(self):
        if not self._mesh:
            return
        from matplotlib.collections import PolyCollection, LineCollection
        from .field import REGIONS
        m = self._mesh[1]
        fig = self.mesh_fig
        fig.clear()
        ax = fig.add_subplot()
        polys = [m.nodes[c] for c in m.cells]
        key = self._qm_names.get(self.mesh_qm.get())
        cq = getattr(self, "_mesh_cq", None)
        block_var = self.__dict__.get("mesh_show_blocks")
        block_sides = self._structured_block_sides(m) if block_var is not None and block_var.get() else []
        region = self.mesh_reg.get()
        box = REGIONS.get(region)
        if region == "След закрылка":
            wake = getattr(m, "icem_report", {}).get("wake")
            block = next((b for b in getattr(m, "structured_blocks", ()) if b.get("region") == "wake"), None)
            if wake and block is not None:
                tip_x, tip_y = wake["tip"]
                length = wake["length_in_coordinates"]
                lane = m.nodes[block["node_ids"]].reshape(-1, 2)
                visible = lane[lane[:, 0] <= tip_x+length]
                if len(visible):
                    bottom = min(visible[:, 1].min(), tip_y)-.10*length
                    top = max(visible[:, 1].max(), tip_y)+.10*length
                    box = tip_x-.18*length, tip_x+1.05*length, bottom, top
            brush = self.__dict__.get("mesh_brush")
            if box is None and brush and brush.chord and str(getattr(m, "generator", "")).startswith("С-блок"):
                points = m.nodes[m.face_nodes[m.face_tag == 1].ravel()]
                tip_x, tip_y = points[np.argmax(points[:, 0])]
                c = brush.chord
                box = tip_x - .30*c, tip_x + .9*c, tip_y - .35*c, tip_y + .35*c
            if box is None:
                region, box = next((name, limit) for name, limit in REGIONS.items() if limit is not None)
        full = box is None
        from .mesh_diagnostics import FACE_GUIDES
        diagnostic = self.__dict__.get("_mesh_face_cq", {})
        if key in diagnostic:
            name, _, higher, _ = FACE_GUIDES[key]
            v = diagnostic[key]
            pc = PolyCollection(polys, array=v, cmap="RdYlGn" if higher else "RdYlGn_r",
                                norm=mpl_colors.Normalize(0, .5 if higher else 1),
                                edgecolor="#1a1a1a", lw=(0.15 if full else 0.45))
            ax.add_collection(pc)
            fig.colorbar(pc, ax=ax, shrink=0.8, label=name, extend="neither" if higher else "max")
            good = ~np.ma.getmaskarray(v)
            if box is not None:
                cx, cy = m.centroid.T
                good &= (cx >= box[0]) & (cx <= box[1]) & (cy >= box[2]) & (cy <= box[3])
            ids = np.flatnonzero(good)
            worst = ids[np.argsort(v.data[ids] if higher else -v.data[ids])[:10]]
            if len(worst):
                ax.plot(m.centroid[worst, 0], m.centroid[worst, 1], "o", mfc="none", mec="#0050ff", ms=9,
                        mew=1.4, zorder=5, label="10 худших ячеек в области")
                ax.legend(fontsize=7, loc="upper right")
        elif key and cq is not None:
            from .rans_mesh import QUALITY_METRICS
            v = cq[key]
            if key in ("det", "quality"):
                norm, cmap = mpl_colors.Normalize(0.0, 1.0), "RdYlGn"
            elif key == "angle":
                norm, cmap = mpl_colors.Normalize(0.0, 90.0), "RdYlGn"
            elif key == "vol_ratio":
                norm, cmap = mpl_colors.LogNorm(1.0, max(10.0, float(v.max()))), "RdYlGn_r"
            else:
                norm, cmap = mpl_colors.Normalize(0.0, 90.0), "RdYlGn_r"
            pc = PolyCollection(polys, array=v, cmap=cmap, norm=norm, edgecolor="#1a1a1a",
                                lw=(0.15 if full else 0.45))
            ax.add_collection(pc)
            fig.colorbar(pc, ax=ax, shrink=0.8, label=QUALITY_METRICS[key][0])
            worst = np.argsort(v if key in ("det", "quality", "angle") else -v)[:10]
            ax.plot(m.centroid[worst, 0], m.centroid[worst, 1], "o", mfc="none", mec="#0050ff", ms=9,
                    mew=1.4, zorder=5, label="10 худших ячеек")
            ax.legend(fontsize=7, loc="upper right")
        else:
            ax.add_collection(PolyCollection(polys, facecolor="none", edgecolor="#333",
                                             lw=(0.15 if full else 0.4)))
        if block_sides:
            ax.add_collection(LineCollection(block_sides, colors="#2255bb", linewidths=.8, alpha=.8, zorder=4))
        wall_segments = m.nodes[m.face_nodes[m.face_tag == 1]]
        ax.add_collection(LineCollection(wall_segments, colors="#d62728", linewidths=0.8, zorder=2))
        if full:
            lo, hi = m.nodes.min(axis=0), m.nodes.max(axis=0)
            margin = 0.025 * (hi - lo)
            ax.set_xlim(lo[0] - margin[0], hi[0] + margin[0])
            ax.set_ylim(lo[1] - margin[1], hi[1] + margin[1])
            ax.set_title(self.MESH_FULL_VIEW, fontsize=9)
        else:
            ax.set_xlim(box[0], box[1])
            ax.set_ylim(box[2], box[3])
            ax.set_title(region, fontsize=9)
        ax.set_aspect("equal")
        if editor := self.__dict__.get("profile_points"):
            editor.overlay(ax)
        if self.mesh_canvas.toolbar is not None:
            self.mesh_canvas.toolbar.update()
        self.mesh_canvas.draw_idle()

    # ------------------------------------------------------------ невязки RANS
    def _build_res_tab(self, nb):
        """Вкладка «Невязки»: полоса настроек (критерий / шаг CFL / защита от развала, сворачивается),
        панель действий во время расчёта, строка состояния и графики."""
        fr = ttk.Frame(nb)
        nb.add(fr, text="Невязки")
        self.t_res_frame = fr
        self._native_res_body = ttk.Frame(fr)
        self._foam_res_body = ttk.Frame(fr)
        self._native_res_body.pack(fill="both",expand=True)
        from .openfoam_tab import FoamTab
        self._foam_tab = FoamTab(self._foam_res_body,self)
        fr = self._native_res_body
        num_w = 7

        def pair(parent, r, c, text, var, width=num_w, tip=None):
            ttk.Label(parent, text=text).grid(row=r, column=c, sticky="w", padx=(0, 4), pady=1)
            e = ttk.Entry(parent, textvariable=var, width=width)
            e.grid(row=r, column=c + 1, sticky="w", padx=(0, 10), pady=1)
            if tip:
                Tooltip(e, tip)
            return e

        # --- полоса настроек: три группы рядом
        self.res_settings = ttk.Frame(fr, padding=(4, 4, 4, 0))
        self.res_settings.pack(side="top", fill="x")
        st = self.res_settings
        for c_ in range(3):
            st.columnconfigure(c_, weight=1, uniform="grp")

        g1 = ttk.LabelFrame(st, text="Критерий перехода к следующему углу", padding=(6, 2))
        g1.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.cv_orders = tk.StringVar(value="4.5")
        self.cv_hold = tk.StringVar(value="20")
        self.cv_cl = tk.StringVar(value="0.02")
        self.cv_cd = tk.StringVar(value="0.00002")
        pair(g1, 0, 0, "невязка упала на, порядков", self.cv_orders, 5,
             "Невязка ниже 10^−N от невязки однородного потока.")
        pair(g1, 1, 0, "держится итераций подряд", self.cv_hold, 5)
        pair(g1, 2, 0, "Cl меняется меньше, %", self.cv_cl, 8)
        pair(g1, 3, 0, "Cd меняется меньше на", self.cv_cd, 8)
        self.cv_stall = tk.BooleanVar(value=True)
        cs_ = ttk.Checkbutton(g1, text="принимать «застрявшую» невязку", variable=self.cv_stall)
        cs_.grid(row=4, column=0, columnspan=2, sticky="w", pady=(2, 0))
        Tooltip(cs_, "Невязка на порядок выше заданной, но Cl и Cd не меняются ≥ 30 итераций — угол "
                     "считается сошедшимся.")

        g2 = ttk.LabelFrame(st, text="Шаг по псевдовремени (CFL)", padding=(6, 2))
        g2.grid(row=0, column=1, sticky="nsew", padx=4)
        ttk.Label(g2, text="режим").grid(row=0, column=0, sticky="w", padx=(0, 4))
        self.cfl_preset = tk.StringVar(value="обычный")
        self.cfl_mode_v = "grow"
        cp_ = ttk.Combobox(g2, textvariable=self.cfl_preset, values=list(self.CFL_PRESETS) + ["свой"],
                           state="readonly", width=15)
        cp_.grid(row=0, column=1, columnspan=2, sticky="we", pady=1)
        cp_.bind("<<ComboboxSelected>>", lambda _: self._apply_cfl_preset())
        Tooltip(cp_, "«адаптивный (отрыв)»: рост CFL зависит от спада невязки и числа шагов GMRES. "
                     "После неудачного шага CFL восстанавливается постепенно. "
                     "Для SA-AFT действует обычное правило роста и собственный предел CFL перехода.")
        self.cfl_vars = {}
        ttk.Label(g2, text="CFL нач. / наиб.").grid(row=1, column=0, sticky="w", padx=(0, 4))
        for key, lbl, val, r, c in (("cfl_start", None, "5", 1, 1), ("cfl_limit", None, "1e6", 1, 2),
                                    ("cfl_growth", "рост ×", "1.25", 2, 0),
                                    ("first_order", "1-й порядок, итер.", "30", 3, 0)):
            v = tk.StringVar(value=val)
            if lbl is None:
                e_ = ttk.Entry(g2, textvariable=v, width=6)
                e_.grid(row=r, column=c, sticky="w", padx=(0, 4), pady=1)
            else:
                e_ = pair(g2, r, c, lbl, v, 6)
            e_.bind("<KeyRelease>", lambda _: self.cfl_preset.set("свой"))
            self.cfl_vars[key] = v
        ttk.Label(g2, text="CFL k, ω = CFL ×").grid(row=4, column=0, sticky="w", padx=(0, 4))
        self.cfl_turb = tk.StringVar(value="авто")
        ct_ = ttk.Combobox(g2, textvariable=self.cfl_turb, values=["авто", "1", "0.5", "0.2", "0.1", "0.05"],
                           width=6)
        ct_.grid(row=4, column=1, columnspan=2, sticky="w", pady=1)
        Tooltip(ct_, "Отдельный (меньший) шаг для уравнений турбулентности — как schedule_cflturb в FUN3D "
                     "(там CFL турбулентности на порядок меньше основного) и CFL_REDUCTION_TURB в SU2. "
                     "«авто»: 1 (одинаковый шаг для всех уравнений).")

        ttk.Label(g2, text="Инициализация").grid(row=5, column=0, sticky="w", padx=(0, 4))
        self.rans_initialization = tk.StringVar(value=next(iter(self.INITIALIZATIONS)))
        init_ = ttk.Combobox(g2, textvariable=self.rans_initialization,
                             values=list(self.INITIALIZATIONS), state="readonly", width=19)
        init_.grid(row=5, column=1, columnspan=2, sticky="we", pady=1)
        Tooltip(init_, "Только для нового расчёта без сохранённого поля. "
                       "Потенциальный режим поворачивает набегающий поток вокруг стенок, "
                       "не меняя модуль скорости до пристеночного затухания, давление и турбулентность. "
                       "Для сравнения на рабочей сетке выключите грубый старт.")

        g3 = ttk.LabelFrame(st, text="Защита от развала", padding=(6, 2))
        g3.grid(row=0, column=2, sticky="nsew", padx=(4, 0))
        self.rb_auto = tk.BooleanVar(value=True)
        cb_ = ttk.Checkbutton(g3, text="автоматический откат и отмена шага", variable=self.rb_auto,
                              command=self._sync_rollback)
        cb_.grid(row=0, column=0, columnspan=2, sticky="w", pady=1)
        Tooltip(cb_, "Включено: если невязка выросла в N раз от наименьшей — откат к лучшему состоянию "
                     "(CFL ×0,1); если выросла за шаг больше чем в 3 раза — шаг отменяется. Выключено: расчёт "
                     "идёт без вмешательства (при NaN откат всё равно будет — иначе расчёт не продолжить); "
                     "кнопка «Откат к лучшему» работает всегда.")
        v = tk.StringVar(value="100")
        self.cfl_vars["rollback_factor"] = v
        self.e_rb = pair(g3, 1, 0, "откат при росте невязки, раз", v, 6,
                         "Откат к лучшему состоянию, если невязка выросла во столько раз от наименьшей.")
        self.e_rb.bind("<KeyRelease>", lambda _: self.cfl_preset.set("свой"))
        ttk.Label(g3, text="ограничитель Венкатакришнана").grid(row=2, column=0, columnspan=2, sticky="w",
                                                              pady=(4, 0))
        self.lim_zone = tk.StringVar(value="у задних кромок")
        ttk.Combobox(g3, textvariable=self.lim_zone, values=list(self.LIMITER_ZONES), state="readonly",
                     width=20).grid(row=3, column=0, columnspan=2, sticky="w", pady=1)

        # формула CFL — только в режиме «по формуле»
        self.res_formula = ttk.LabelFrame(st, text="CFL по формуле", padding=(6, 2))
        rf = self.res_formula
        rf.columnconfigure(1, weight=1)
        ttk.Label(rf, text="CFL(n) =").grid(row=0, column=0, sticky="w", padx=(0, 4))
        self.cfl_formula = tk.StringVar(value="min(5*1.2**n, 1000)")
        self.e_cfl_formula = ttk.Entry(rf, textvariable=self.cfl_formula, width=40)
        self.e_cfl_formula.grid(row=0, column=1, sticky="we", pady=1)
        Tooltip(self.e_cfl_formula, "Переменные: n — номер итерации на угле (1, 2, 3, …), orders — на сколько "
                                    "порядков упала невязка, res — невязка / начальная, dres — невязка / невязка "
                                    "прошлой итерации, cfl — текущий CFL. Функции: min, max, exp, log, log10, "
                                    "sqrt, abs, pow, tanh, floor, ceil, где(условие, a, b). Степень — ** или ^. "
                                    "«наиб.» ограничивает CFL сверху.")
        ttk.Label(rf, text="  готовые:").grid(row=0, column=2, sticky="w")
        self.cfl_example = tk.StringVar(value="")
        cbx = ttk.Combobox(rf, textvariable=self.cfl_example, values=list(self.CFL_FORMULAS),
                           state="readonly", width=36)
        cbx.grid(row=0, column=3, sticky="w", padx=(4, 0), pady=1)
        cbx.bind("<<ComboboxSelected>>", lambda _: self._apply_cfl_example())
        Tooltip(cbx, "Формулы наращивания CFL из распространённых решателей (неявная схема, локальный шаг "
                     "Δt = CFL·Ω/(Λc + Λv) по Blazek). Выбор подставляет формулу.")
        self.cfl_formula_hint = tk.StringVar(value="")
        ttk.Label(rf, textvariable=self.cfl_formula_hint, foreground="#555").grid(
            row=1, column=0, columnspan=4, sticky="w")
        self.cfl_formula.trace_add("write", lambda *_: self._check_cfl_formula())
        self._check_cfl_formula()

        # --- панель: что показать + действия во время расчёта
        bar = ttk.Frame(fr, padding=(4, 4, 4, 0))
        bar.pack(side="top", fill="x")
        self.btn_res_set = ttk.Button(bar, text="▲ Скрыть настройки", width=19, command=self._toggle_res_settings)
        self.btn_res_set.pack(side="left")
        ttk.Label(bar, text="  Показать").pack(side="left")
        self.res_src = tk.StringVar(value="текущий расчёт")
        self.cb_res_src = ttk.Combobox(bar, textvariable=self.res_src, values=["текущий расчёт"],
                                       state="readonly", width=30)
        self.cb_res_src.pack(side="left", padx=4)
        self.cb_res_src.bind("<<ComboboxSelected>>", lambda _: (self.res_angle.set("все углы"), self.plot_res()))
        ttk.Label(bar, text="угол").pack(side="left")
        self.res_angle = tk.StringVar(value="все углы")
        self.cb_res_angle = ttk.Combobox(bar, textvariable=self.res_angle, values=["все углы"],
                                         state="readonly", width=9)
        self.cb_res_angle.pack(side="left", padx=4)
        self.cb_res_angle.bind("<<ComboboxSelected>>", lambda _: self.plot_res())
        ttk.Button(bar, text="Досчитать несошедшиеся", command=self.continue_rans).pack(side="right")
        ttk.Button(bar, text="Добавить углы…", command=self.add_rans_angles).pack(side="right", padx=4)
        act = ttk.Frame(fr, padding=(4, 3, 4, 0))
        act.pack(side="top", fill="x")
        ttk.Label(act, text="Во время расчёта:", foreground="#555").pack(side="left")
        b1 = ttk.Button(act, text="⏭ Принять угол", command=self.skip_angle)
        b1.pack(side="left", padx=(6, 0))
        Tooltip(b1, "Считать текущий угол сошедшимся и перейти к следующему.")
        b2 = ttk.Button(act, text="CFL ×0,5", command=self.halve_cfl)
        b2.pack(side="left", padx=4)
        b3 = ttk.Button(act, text="↶ Откат к лучшему", command=self.rollback_now)
        b3.pack(side="left")
        Tooltip(b3, "Вернуться к состоянию с наименьшей невязкой на этом угле (CFL ×0,1).")
        ttk.Separator(act, orient="vertical").pack(side="left", fill="y", padx=8)
        self.btn_pause = ttk.Button(act, text="⏸ Пауза", width=13, command=self.toggle_pause)
        self.btn_pause.pack(side="left")
        Tooltip(self.btn_pause, "Приостановить расчёт после текущей итерации (как во Fluent): можно спокойно "
                                "посмотреть графики и задать CFL, затем «Продолжить».")
        ttk.Label(act, text="  CFL =").pack(side="left")
        self.cfl_manual = tk.StringVar(value="")
        e_cm = ttk.Entry(act, textvariable=self.cfl_manual, width=8)
        e_cm.pack(side="left", padx=(2, 2))
        e_cm.bind("<Return>", lambda _: self.apply_cfl())
        apply_button = ttk.Button(act, text="Применить", command=self.apply_cfl)
        apply_button.pack(side="left")
        self.cfl_manual_hold = tk.BooleanVar(value=True)
        ch_ = ttk.Checkbutton(act, text="держать", variable=self.cfl_manual_hold)
        ch_.pack(side="left", padx=(4, 0))
        self._manual_rans_widgets = (b1, b2, b3, self.btn_pause, e_cm, apply_button, ch_)
        Tooltip(e_cm, "Новое число CFL — со следующей итерации, во всех процессах расчёта. "
                      "Enter — применить.")
        Tooltip(ch_, "Включено: CFL остаётся заданным до конца расчёта (как Courant number во Fluent; кнопка "
                     "«CFL ×0,5» и откаты его уменьшают). Выключено: дальше CFL меняется по режиму шага, "
                     "начиная с заданного значения.")
        status_row = ttk.Frame(fr)
        status_row.pack(side="top", fill="x")
        self.res_live_plots = tk.BooleanVar(value=True)
        live_toggle = ttk.Checkbutton(status_row, text="Обновлять графики во время расчёта",
                                      variable=self.res_live_plots, command=self._refresh_live_res)
        live_toggle.pack(side="right", padx=6)
        Tooltip(live_toggle, "Живые графики обновляются на вкладке «Невязки». "
                             "При снятой галочке отображается строка состояния, "
                             "а полная история строится после расчёта.")
        self.res_relative = tk.BooleanVar(value=True)
        relative_toggle = ttk.Checkbutton(status_row, text="От старта (R/R₀)",
                                          variable=self.res_relative, command=self.plot_res)
        relative_toggle.pack(side="right", padx=6)
        Tooltip(relative_toggle, "Только масштаб графика: для каждого угла и уравнения "
                                 "делим на первое положительное конечное значение в истории. "
                                 "Не влияет на расчёт, критерий сходимости и CSV.")
        self.res_state = tk.StringVar(value="")
        st_l = ttk.Label(status_row, textvariable=self.res_state, foreground="#1a4f8a", padding=(6, 2))
        st_l.pack(side="left", fill="x", expand=True)
        st_l.bind("<Configure>", lambda e: st_l.configure(wraplength=max(200, e.width - 12)))
        timing_row = ttk.Frame(fr, padding=(6, 0, 6, 2))
        timing_row.pack(side="top", fill="x")
        self.res_timing = tk.StringVar(value="")
        ttk.Button(timing_row, text="Копировать сводку времени", command=self.copy_rans_timing).pack(side="right")
        timing_label = ttk.Label(timing_row, textvariable=self.res_timing, foreground="#555")
        timing_label.pack(side="left", fill="x", expand=True)
        timing_label.bind("<Configure>", lambda e: timing_label.configure(wraplength=max(180, e.width - 6)))

        self.res_fig = Figure(figsize=(7, 5), dpi=100, layout="constrained")
        self.res_canvas = ThemedCanvas(self.res_fig, master=fr)
        NavigationToolbar2Tk(self.res_canvas, fr).update()
        self.res_canvas.get_tk_widget().pack(fill="both", expand=True)
        self._live = None
        self._res_drawn = 0.0
        nb.bind("<<NotebookTabChanged>>", self._refresh_live_res, add="+")
        self._sync_formula_frame()

    def _show_foam_residual_panel(self, external):
        source = self._native_res_body if external else self._foam_res_body
        target = self._foam_res_body if external else self._native_res_body
        source.pack_forget()
        if not target.winfo_manager():
            target.pack(fill="both",expand=True)

    def show_openfoam_monitor(self, history, cfl, automatic=False, stop=None, request_stop=None, *, fixed_step=False):
        self._openfoam_stop_request=request_stop
        if request_stop is not None:
            self.btn_stop.configure(state="normal")
        self.nb.tab(self.t_res_frame,state="normal")
        self._show_foam_residual_panel(True)
        self._foam_tab.begin(history,cfl,automatic=automatic,stop=stop,fixed_step=fixed_step)
        self.nb.select(self.t_res_frame)

    def update_openfoam_monitor(self, history, state, final=False):
        if self._foam_tab.history is history:
            if final:
                self._openfoam_stop_request=None
                self.btn_stop.configure(state="disabled")
            self._foam_tab.tick(state,final=final)

    def _toggle_res_settings(self):
        if self.res_settings.winfo_manager():
            self.res_settings.pack_forget()
            self.btn_res_set.configure(text="▼ Показать настройки")
        else:
            self.res_settings.pack(side="top", fill="x", before=self.btn_res_set.master)
            self.btn_res_set.configure(text="▲ Скрыть настройки")

    def _sync_formula_frame(self):
        """Строка формулы CFL — только в режиме «по формуле»."""
        if not hasattr(self, "res_formula"):
            return
        if getattr(self, "cfl_mode_v", "") == "formula":
            self.res_formula.grid(row=1, column=0, columnspan=3, sticky="we", pady=(4, 0))
        else:
            self.res_formula.grid_remove()

    def _sync_rollback(self):
        self.e_rb.configure(state="normal" if self.rb_auto.get() else "disabled")

    TURB_MODELS = {"SA (Спаларт–Аллмарас)": "sa",
                   "SA-RC (поправка на кривизну)": "sa-rc",
                   "SA + переход по вязкому методу (eᴺ)": "sa-vtr",
                   "SA-AFT (переход, Ñкрит из окна)": "sa-aft",
                   "k-ω SST-V (NASA: порождение по завихренности)": "sst",
                   "k-ω SST (как Fluent: порождение по деформации)": "sst-s",
                   "k-ω SST-KL (Като–Лаундер)": "sst-kl",
                   "k-ω SST + переход по вязкому методу (eᴺ)": "sst-vtr"}

    # режимы шага: "обычный" — CFL растёт, пока шаги Ньютона удаются (адаптивный, как в SU2);
    # «как Fluent» — CFL растёт до 200 и дальше постоянный (число Куранта coupled-решателя
    # Fluent: по умолчанию 200, при плохой сходимости советуют 50–100); «осторожный» — медленно
    INITIALIZATIONS = {"Набегающий поток": "freestream", "Потенциальная": "potential"}

    CFL_PRESETS = {"обычный": dict(cfl_start="5", cfl_limit="1e6", cfl_growth="1.25", first_order="30",
                                   rollback_factor="100", mode="grow"),
                   "адаптивный (отрыв)": dict(cfl_start="5", cfl_limit="1e6", cfl_growth="1.25",
                                             first_order="30", rollback_factor="100", mode="adaptive"),
                   "как Fluent (Courant 200)": dict(cfl_start="5", cfl_limit="200", cfl_growth="1.25",
                                                    first_order="30", rollback_factor="100", mode="fixed"),
                   "осторожный": dict(cfl_start="2", cfl_limit="1e4", cfl_growth="1.1", first_order="60",
                                      rollback_factor="20", mode="grow"),
                   "по формуле": dict(mode="formula")}

    # готовые формулы CFL (режим «по формуле») — по источникам: FUN3D (schedule_cfl, линейный рост),
    # NASA WIND (cfl1, cflfac каждые inccfl итераций), SER Mulder–van Leer, SU2 v7 (FactorUp/Down)
    CFL_FORMULAS = {
        "FUN3D: линейно 10 → 200 за 50 итераций": "10 + 190*min(n/50, 1)",
        "WIND: ×2 каждые 10 итераций, до 1e4": "min(5*2**floor(n/10), 1e4)",
        "SER (Mulder–van Leer): CFL·(R прошл./R)": "cfl*min(2, max(0.1, 1/dres))",
        "SER по падению от начала: 5·10^orders": "min(5*10**orders, 1e5)",
        "SU2 v7: ×1.2 при спаде, ×0.7 при росте": "где(dres < 1, cfl*1.2, cfl*0.7)",
        "Экспонента: 5·1.2^n до 1000": "min(5*1.2**n, 1000)",
    }

    def _apply_cfl_example(self):
        f = self.CFL_FORMULAS.get(self.cfl_example.get())
        if f:
            self.cfl_formula.set(f)
            self.cfl_preset.set("по формуле")
            self._apply_cfl_preset()

    def _apply_cfl_preset(self):
        p = self.CFL_PRESETS.get(self.cfl_preset.get())
        if p:
            self._cfl_preset_selected = True
            for k, v in p.items():
                if k == "mode":
                    self.cfl_mode_v = v
                else:
                    self.cfl_vars[k].set(v)
        self._check_cfl_formula()
        self._sync_formula_frame()

    def _check_cfl_formula(self):
        """Проверка формулы CFL при вводе: CFL при n = 0, 10, 50, 200 — или ошибка."""
        if not hasattr(self, "cfl_formula_hint"):
            return
        from .rans import cfl_formula
        try:
            from .rans import _cfl_recursive
            ex = self.cfl_formula.get()
            if _cfl_recursive(ex):
                # пробный прогон: невязка падает в 1,07 раза за итерацию (0,03 порядка)
                c_, vals = 5.0, []
                for n_ in range(1, 201):
                    c_ = cfl_formula(ex, n=n_, orders=0.03 * n_, res=10 ** (-0.03 * n_), dres=10 ** -0.03, cfl=c_)
                    if n_ in (1, 10, 50, 200):
                        vals.append(c_)
                txt = "CFL (при ровном спаде невязки), n = 1/10/50/200: "
            else:
                vals = [cfl_formula(ex, n=n_, orders=0.03 * n_, res=10 ** (-0.03 * n_), dres=10 ** -0.03, cfl=5.0)
                        for n_ in (1, 10, 50, 200)]
                txt = "CFL, n = 1/10/50/200: "
            txt += " / ".join(f"{v:.3g}" for v in vals) + " (≤ «наиб.»)"
            self.cfl_formula_hint.set(txt)
        except ValueError as e:
            self.cfl_formula_hint.set("⚠ " + str(e))

    # зона ограничителя Венкатакришнана (RansSolver.limiter_zone)
    LIMITER_ZONES = {"у задних кромок": "te", "везде (как раньше)": "all", "нет": "off"}

    def _uses_transition_inputs(self):
        method = self.method.get()
        model = self.TURB_MODELS.get(self.turb_model.get(), "sa")
        return method == "viscous" or (method == "rans" and (model.endswith("-vtr") or model.endswith("aft")))

    def _sst_inlet_values(self):
        if not self.sst_custom_inlet.get():
            return dict(sst_tu_percent=None, sst_viscosity_ratio=None, sst_sustaining=True)
        try:
            tu = float(self.sst_tu_text.get().replace(",", "."))
            ratio = float(self.sst_ratio_text.get().replace(",", "."))
            from .sst_inlet import sst_inlet_coefficients
            sst_inlet_coefficients(tu, ratio, 1.0)
        except ValueError:
            raise ValueError("Поток SST: Tu, % и μt/μ должны быть конечными числами больше нуля") from None
        return dict(sst_tu_percent=tu, sst_viscosity_ratio=ratio,
                    sst_sustaining=bool(self.sst_sustaining.get()))

    def edit_sst_inlet(self):
        win = tk.Toplevel(self)
        win.title("Входная турбулентность SST")
        win.transient(self)
        frame = ttk.Frame(win, padding=16)
        frame.pack(fill="both", expand=True)
        enabled = tk.BooleanVar(value=self.sst_custom_inlet.get())
        tu = tk.StringVar(value=self.sst_tu_text.get())
        ratio = tk.StringVar(value=self.sst_ratio_text.get())
        sustaining = tk.BooleanVar(value=self.sst_sustaining.get())
        ttk.Checkbutton(frame, text="Задать входную турбулентность", variable=enabled).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))
        ttk.Label(frame, text="Tu, %").grid(row=1, column=0, sticky="w")
        et = ttk.Entry(frame, textvariable=tu, width=14)
        et.grid(row=1, column=1, sticky="w", padx=12)
        ttk.Label(frame, text="Отношение μt/μ").grid(row=2, column=0, sticky="w")
        er = ttk.Entry(frame, textvariable=ratio, width=14)
        er.grid(row=2, column=1, sticky="w", padx=12)
        ttk.Label(frame, text="Для выбранного сравнения: Tu = 5; μt/μ = 0,05.\n"
                  "μt/μ — число: 0,05 означает 5%, число 5 означает 500%.").grid(
            row=3, column=0, columnspan=2, sticky="w", pady=10)
        cb = ttk.Checkbutton(frame, text="Поддерживать фоновую турбулентность (SST-sust)", variable=sustaining)
        cb.grid(row=4, column=0, columnspan=2, sticky="w")
        ttk.Label(frame, text="Включено — прежняя модель Aero2d. Выключено — свободное\n"
                  "затухание турбулентности от внешней границы до профиля.\n"
                  "При сравнении согласуйте эту настройку и вариант SST во Fluent.\n\n"
                  "Без галочки «Задать…» действуют прежние параметры программы.").grid(
            row=5, column=0, columnspan=2, sticky="w", pady=10)

        def update(*_):
            for widget in (et, er, cb):
                widget.configure(state="normal" if enabled.get() else "disabled")

        def apply():
            if enabled.get():
                try:
                    from .sst_inlet import sst_inlet_coefficients
                    values = float(tu.get().replace(",", ".")), float(ratio.get().replace(",", "."))
                    sst_inlet_coefficients(*values, 1.0)
                except ValueError:
                    messagebox.showerror("Проверьте данные", "Tu и μt/μ должны быть конечными числами больше нуля", parent=win)
                    return
                self.sst_tu_text.set(f"{values[0]:g}")
                self.sst_ratio_text.set(f"{values[1]:g}")
                self.sst_inlet_label.set(f"Tu = {values[0]:g}%; μt/μ = {values[1]:g}…")
            else:
                self.sst_inlet_label.set("Tu, μt/μ: по умолчанию…")
            self.sst_custom_inlet.set(enabled.get())
            self.sst_sustaining.set(sustaining.get())
            win.destroy()

        enabled.trace_add("write", update)
        update()
        buttons = ttk.Frame(frame)
        buttons.grid(row=6, column=0, columnspan=2, sticky="e")
        ttk.Button(buttons, text="Отмена", command=win.destroy).pack(side="right", padx=4)
        ttk.Button(buttons, text="Применить", command=apply).pack(side="right")
        win.grab_set()

    @staticmethod
    def _cfl_step_options(variables):
        keys = ("cfl_start", "cfl_limit", "cfl_growth")
        try:
            options = {key: float(variables[key].get().replace(",", ".")) for key in keys}
        except ValueError:
            raise ValueError("Невязки: параметры шага — проверьте числа") from None
        if (not all(np.isfinite(value) for value in options.values())
                or not (0 < options["cfl_start"] <= options["cfl_limit"] and options["cfl_growth"] >= 1)):
            raise ValueError("Невязки: CFL нач. > 0 и ≤ наибольшего, рост ≥ 1")
        return options

    def solver_settings(self, include_sst_inlet=True):
        """Параметры решателя RANS из окна (для RansSolver через solver_opts)."""
        num = lambda v: float(v.get().replace(",", "."))
        o = App._cfl_step_options(self.cfl_vars)
        try:
            o["first_order"] = int(num(self.cfl_vars["first_order"]))
            o["rollback_factor"] = num(self.cfl_vars["rollback_factor"])
        except (ValueError, OverflowError):
            raise ValueError("Невязки: проверьте число итераций 1-го порядка и порог отката") from None
        if not np.isfinite(o["rollback_factor"]) or o["rollback_factor"] <= 1:
            raise ValueError("Невязки: порог отката должен быть больше 1")
        initial = getattr(self, "rans_initialization", None)
        if initial is not None:
            o["initialization"] = App.INITIALIZATIONS[initial.get()]
        o["cfl_mode"] = getattr(self, "cfl_mode_v", "grow")
        o["rollback_auto"] = bool(self.rb_auto.get())
        if o["cfl_mode"] == "formula":
            from .rans import cfl_formula
            cfl_formula(self.cfl_formula.get(), n=0, orders=0.0, res=1.0, dres=1.0, cfl=o["cfl_start"])   # ValueError
            o["cfl_formula"] = self.cfl_formula.get()
        ct = self.cfl_turb.get().strip().replace(",", ".")
        if ct not in ("", "авто"):
            try:
                o["cfl_turb"] = float(ct)
            except ValueError:
                raise ValueError("Невязки: «CFL k, ω = CFL ×» — число от 0.001 до 1 или «авто»") from None
            if not 1e-3 <= o["cfl_turb"] <= 1.0:
                raise ValueError("Невязки: «CFL k, ω = CFL ×» — число от 0.001 до 1 или «авто»")
        o["prec_fill"] = int(self.prec_fill.get())
        native_ilu = self.__dict__.get("native_ilu")
        o["native_ilu"] = bool(native_ilu is not None and native_ilu.get())
        native_threads = self.__dict__.get("native_ilu_threads")
        o["native_ilu_threads"] = int(native_threads.get()) if o["native_ilu"] and native_threads is not None else 1
        local_ilu = self.__dict__.get("local_ilu")
        o["local_ilu"] = bool(o["native_ilu"] and local_ilu is not None and local_ilu.get())
        if o["local_ilu"] and o["native_ilu_threads"] < 2:
            raise ValueError("Для локального ILU выберите минимум 2 потока ILU.")
        block_kernel = self.__dict__.get("structured_kernel")
        o["structured_kernel"] = bool(block_kernel is not None and block_kernel.get())
        o["limiter_zone"] = self.LIMITER_ZONES.get(self.lim_zone.get(), "te")
        o["turb_model"] = self.TURB_MODELS[self.turb_model.get()]
        vtr = o["turb_model"].endswith("-vtr")
        if vtr:
            o["turb_model"], o["xtr_source"] = o["turb_model"][:-4], "viscous"
        if o["turb_model"] in ("sst-s", "sst-kl"):           # форма порождения k в SST
            o["sst_prod"] = o["turb_model"][4:].upper()
            o["turb_model"] = "sst"
        elif o["turb_model"] == "sst":
            o["sst_prod"] = "V"
        if o["turb_model"] == "sst" and include_sst_inlet:
            o.update(self._sst_inlet_values())
        if vtr or o["turb_model"].endswith("aft"):
            try:
                if self.tu.get().strip():
                    from .rans import ncrit_from_tu
                    o["tu"] = num(self.tu)
                    if not 0.01 <= o["tu"] <= 2.5:
                        raise ValueError("Tu для модели перехода: от 0,01 до 2,5 %")
                    o["ncrit"] = ncrit_from_tu(o["tu"])
                else:
                    o["ncrit"] = num(self.ncrit)
                o["xtr_u"], o["xtr_l"] = num(self.xtru), num(self.xtrl)
            except ValueError as ex:
                raise ValueError(str(ex) if "Tu" in str(ex) else "Ñкрит, Tu или переход x/c — проверьте число") from None
            if not 1.0 <= o["ncrit"] <= 14.0:
                raise ValueError("Ñкрит для модели перехода: от 1 до 14 (Tu от ~0,01 до ~2 %)")
            if not (0.0 <= o["xtr_u"] <= 1.0 and 0.0 <= o["xtr_l"] <= 1.0):
                raise ValueError("Переход не дальше x/c: от 0 до 1")
            if vtr:                              # принудительный переход — ограничение точек вязкого метода
                o["xtr_forced"] = (o.pop("xtr_u"), o.pop("xtr_l"))
        return o

    def halve_cfl(self):
        ctl = self._ctl_running()
        if ctl is not None:
            ctl.cfl_factor = 0.5
            self.status.set("CFL уменьшен вдвое (со следующей итерации)")

    def rollback_now(self):
        ctl = self._ctl_running()
        if ctl is not None:
            ctl.rollback = True
            self.status.set("Откат к состоянию с наименьшей невязкой (со следующей итерации)…")

    def conv_settings(self):
        from .rans import Convergence
        num = lambda v: float(v.get().replace(",", "."))
        try:
            c = Convergence(orders=num(self.cv_orders), hold=int(num(self.cv_hold)),
                            cl_tol=num(self.cv_cl) / 100.0, cd_tol=num(self.cv_cd), stall_ok=self.cv_stall.get())
        except ValueError:
            raise ValueError("Невязки: критерий сходимости — проверьте числа") from None
        if c.orders <= 0 or c.hold < 1:
            raise ValueError("Невязки: порядков > 0, итераций ≥ 1")
        return c

    def _ctl_running(self):
        if self.__dict__.get("_comparison_active"):
            return None
        ctl = getattr(self, "_rans_ctl", None)
        return ctl if (ctl is not None and self.worker and self.worker.is_alive()) else None

    def toggle_pause(self):
        ctl = self._ctl_running()
        if ctl is None:
            self.status.set("Пауза — только во время расчёта RANS.")
            return
        ctl.pause = not ctl.pause
        self.btn_pause.configure(text="▶ Продолжить" if ctl.pause else "⏸ Пауза")
        self.status.set("Пауза: расчёт остановится после текущей итерации. Можно задать CFL и нажать "
                        "«Продолжить»." if ctl.pause else "Расчёт продолжается.")

    def _reset_pause(self):
        if hasattr(self, "btn_pause"):
            self.btn_pause.configure(text="⏸ Пауза")

    def apply_cfl(self):
        try:
            v = float(self.cfl_manual.get().replace(",", ".").strip())
            if not v > 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("CFL", "CFL — положительное число, например 50 или 1e3.")
            return
        ctl = self._ctl_running()
        if ctl is None:
            self.status.set("CFL задаётся во время расчёта (на паузе или на ходу). До расчёта — «CFL нач.» "
                            "в настройках шага.")
            return
        ctl.cfl_hold = bool(self.cfl_manual_hold.get())
        ctl.cfl_set = v
        self.status.set(f"CFL = {v:g} со следующей итерации" + (" и дальше постоянный" if ctl.cfl_hold else
                        ", дальше — по режиму шага") + (" (расчёт на паузе — нажмите «Продолжить»)"
                                                        if ctl.pause else ""))

    def skip_angle(self):
        ctl = self._ctl_running()
        if ctl is not None:
            ctl.skip = True
            self.status.set("Текущий угол будет принят после этой итерации…")

    @staticmethod
    def _new_res():
        return dict(angles={}, rref=1.0, last=None, events=[], timing=dict(stages=[]))

    def _begin_live_res(self):
        self._live = self._new_res()
        self._live["run_started"] = time.monotonic()
        self.res_src.set("текущий расчёт")
        self.plot_res()

    @staticmethod
    def _res_add(D, a, it, res, rn, cl, cd, cfl=None):
        A = D["angles"].setdefault(float(a), dict(it=[], res=[], rn=[], cl=[], cd=[], cfl=[]))
        if A["it"] and it <= A["it"][-1]:          # угол пересчитывается заново (новый этап)
            for v in A.values():
                v.clear()
            # отметки откатов прошлого этапа на новой кривой только сбивают с толку
            D["events"] = [e for e in D["events"] if abs(e[0] - float(a)) > 1e-9]
        A["it"].append(it); A["res"].append(res); A["rn"].append(rn); A["cl"].append(cl); A["cd"].append(cd)
        A["cfl"].append(np.nan if cfl is None else float(cfl))
        D["last"] = (float(a), it, cl, cd)

    def _on_iter(self, d):
        L = self._live
        if L is None:
            return
        if "timing_summary" in d:
            timing = d["timing_summary"]
            L["timing"]["stages"].append(timing)
            L["last_timing"] = timing
            if self.res_src.get() == "текущий расчёт" and self.t_res_frame.winfo_viewable():
                self._show_res_timing(L)
            return
        if "event" in d:                                   # откат и т. п.
            if d["event"] in ("пауза", "продолжение"):
                return
            if d["event"].startswith("этап:"):           # смена этапа — в строку состояния, без отметки
                L["stage"] = f"α = {d['alpha']:g}°, {d['event']}"
                self.status.set(L["stage"])
                return
            L["events"].append((float(d["alpha"]), int(d["it"]), d["event"]))
            self.status.set(f"α = {d['alpha']:g}°, итерация {d['it']}: {d['event']}")
            return
        self._res_add(L, d["alpha"], d["it"], d["res"], d["rn"], d["cl"], d["cd"], d.get("cfl"))
        if "timing" in d:
            L["last_timing"] = d["timing"]
        L["rref"] = max(L["rref"], d["rref"])
        if d.get("r_fs"):
            L.setdefault("r_fs", {})[float(d["alpha"])] = float(d["r_fs"])
        self._update_live_res()

    def _refresh_live_res(self, _event=None):
        if self.worker and self.worker.is_alive():
            self._update_live_res(force=True)

    def _update_live_res(self, force=False):
        live = self._live
        if (live is None or live["last"] is None or self.res_src.get() != "текущий расчёт"
                or not self.t_res_frame.winfo_viewable()):
            return
        if self.res_live_plots.get() and (force or time.monotonic() - self._res_drawn > 1.5):
            self.plot_res()
        else:
            event = live["events"][-1] if live["events"] else None
            self._show_res_state(live, self._res_orders(), event)
            if live.get("last_timing"):
                self._show_res_timing(live)

    @staticmethod
    def _timing_stage_name(timing):
        grid = "грубая" if timing["coarse"] else "рабочая"
        count = f"{timing['cells']:,}".replace(",", " ")
        return f"{timing['model'].upper()}, {grid} сетка ({count} ячеек), α={timing['alpha']:g}°"

    @staticmethod
    def _timing_ilu_name(timing):
        backend = timing.get("ilu_backend", "")
        if backend == "experimental-domain-ILU":
            return f"Локальный ILU (тест), подобластей: {timing.get('native_ilu_threads', '?')}"
        if backend and timing.get("native_requested") and backend != "native-float64":
            return f"{backend} (резерв)"
        threads = timing.get("native_ilu_threads", 1)
        wanted = timing.get("native_ilu_threads_requested", threads)
        if backend == "native-float64" and wanted > 1:
            actual = str(threads) if wanted == threads else f"{threads} из {wanted}"
            return f"{backend}, потоки ILU: {actual}"
        return backend

    @staticmethod
    def _timing_attempt_line(attempt, detailed=False):
        parts = [f"Попытка {attempt['attempt']} — {attempt['iteration_seconds']:.2f} с",
                 f"CFL {attempt['cfl']:.3g}", f"GMRES {attempt['steps']} шаг.",
                 f"линейное решение {attempt['linear_seconds']:.2f} с"]
        if detailed:
            parts.append(f"порядок {attempt['order']}")
            if attempt['retried']:
                parts.append(f"из них повтор GMRES {attempt['retry_steps']} шаг.")
            if attempt['residual'] is not None:
                parts.append(f"истинная линейная невязка {attempt['residual']:.2g}")
            if attempt.get("cfl_note"):
                parts.append(f"CFL · {attempt['cfl_note']}")
        return ", ".join(parts)

    def _show_res_timing(self, data):
        summary = (data or {}).get("timing", {})
        stages = summary.get("stages", [])
        latest = (data or {}).get("last_timing") or (stages[-1] if stages else None)
        parts = []
        if latest:
            attempt = latest.get("linear_last")
            parts.append(self._timing_stage_name(latest))
            backend = self._timing_ilu_name(latest)
            if backend:
                parts.append(backend)
            if latest.get("median_seconds") is not None:
                parts.append(f"медиана {latest['median_seconds']:.2f} с/итерацию")
            elif (latest.get("iteration_seconds") is not None
                  and (not attempt or attempt["attempt"] != latest["completed"])):
                parts.append(f"итерация {latest['iteration_seconds']:.2f} с")
            if attempt:
                parts.append(self._timing_attempt_line(attempt))
            parts.append(f"этап {latest['seconds']:.1f} с")
        if "run_seconds" in summary:
            parts.append(f"запуск {summary['run_seconds']:.1f} с")
        self.res_timing.set("   ·   ".join(parts))

    def copy_rans_timing(self):
        data = self._res_data() or {}
        summary = data.get("timing", {})
        stages = list(summary.get("stages", []))
        active = data.get("last_timing")
        if active and "status" not in active:
            stages.append(active)
        if not stages:
            messagebox.showinfo("Время расчёта", "Сводка появится во время расчёта RANS.")
            return
        from . import __version__
        lines = [f"Aero2d {__version__} — время RANS"]
        if "run_seconds" in summary:
            lines.append(f"Время запуска {summary['run_seconds']:.2f} с")
        for stage in stages:
            attempt = stage.get("linear_last")
            details = [self._timing_stage_name(stage), f"этап {stage['seconds']:.2f} с",
                       f"попыток {stage['completed']}"]
            if stage.get("accepted_steps") is not None:
                details.append(f"проверено принятых шагов {stage['accepted_steps']}")
            if stage.get("prep_seconds") is not None:
                details.append(f"подготовка {stage['prep_seconds']:.2f} с")
            if stage.get("re") is not None:
                details.append(f"Re={stage['re']:g}")
            if stage.get("ilu_fill") is not None:
                details.append(f"ILU({stage['ilu_fill']})")
            if stage.get("cfl_mode") == "adaptive":
                details.append("адаптивный CFL")
            backend = self._timing_ilu_name(stage)
            if backend:
                details.append(backend)
            if stage.get("median_seconds") is not None:
                details.append(f"медиана без первой {stage['median_seconds']:.3f} с/итерацию")
            elif (stage.get("iteration_seconds") is not None
                  and (not attempt or attempt["attempt"] != stage["completed"])):
                details.append(f"последняя попытка {stage['iteration_seconds']:.2f} с")
            if stage.get("cl") is not None and stage.get("cd") is not None:
                details.append(f"Cl={stage['cl']:.6g}, Cd={stage['cd']:.6g}")
            details.append(stage.get("status", "этап продолжается"))
            lines.append(" · ".join(details))
            costs = stage.get("costs")
            if costs:
                orth = costs["orthogonalization"]
                orth_text = f"{orth:.3f} с" if orth is not None else "нет данных (SciPy)"
                lines.append(f"  Якобиан {costs['assembly']:.3f} с · факторизация ILU {costs['factor']:.3f} с"
                             f" ({costs['factorizations']} раз) · ход предобусловливателя {costs['apply']:.3f} с"
                             f" · Jv с проверками {costs['matvec']:.3f} с · ортогонализация {orth_text}")
                lines.append(f"  Принято шагов {stage['accepted_steps']} · GMRES {costs['gmres_steps']} шагов"
                             f" · повторов {costs['retries']} ({costs['retry_steps']} шагов)"
                             f" · отказов ILU {costs['ilu_failures']}, GMRES {costs['gmres_failures']}"
                             f" · недопустимых поправок {costs['invalid_updates']} · отмен {costs['cancellations']}"
                             f" · откатов {stage['rollbacks']}")
                if stage.get("final_rn") is not None and stage.get("r_fs", 0.) > 0:
                    lines.append(f"  Итоговая R/Rfs = {stage['final_rn'] / stage['r_fs']:.6g}")
            for window in stage.get("linear_windows", ()):
                label = "Начало этапа" if window["position"] == "early" else "Недавний отрезок"
                orders = ", ".join(map(str, window["orders"]))
                lines.append(f"  {label} · попытки {window['first']}–{window['last']} ({window['count']})"
                             f" · медианы {window['iteration_seconds']:.2f} с/попытку, CFL {window['cfl']:.3g},"
                             f" GMRES {window['steps']:g} шаг., линейное решение {window['linear_seconds']:.2f} с"
                             f" · повторов GMRES {window['retries']} · порядок {orders}")
            if attempt:
                lines.append("  " + self._timing_attempt_line(attempt, detailed=True))
        self.clipboard_clear()
        self.clipboard_append("\n".join(lines))
        self.status.set("Сводка времени скопирована.")

    def _res_orders(self):
        try:
            return self.conv_settings().orders
        except ValueError:
            return None

    def _show_res_state(self, data, orders, event):
        msg = ""
        if data["last"]:
            a, it, cl, cd = data["last"]
            trace = data["angles"][a]
            msg = (f"{data['stage']}   ·   " if data.get("stage") else "") + \
                f"α = {a:g}°, итерация {it}:  Cl = {cl:.4f}, Cd = {cd:.5f}"
            rfs = data.get("r_fs", {})
            if trace["rn"]:
                rn = trace["rn"][-1]
                msg += f"   ·   R = {rn:.2e}"
                if a in rfs and orders is not None:
                    drop = np.log10(max(rfs[a], 1e-300) / max(rn, 1e-300))
                    msg += f"   ·   невязка упала на {drop:.1f} из {orders:g} порядков"
            if trace["cfl"] and np.isfinite(trace["cfl"][-1]):
                msg += f"   ·   CFL {trace['cfl'][-1]:.3g}"
            if event:
                alpha, iteration, description = event
                msg += f"   ·   последнее событие: α = {alpha:g}°, итер. {iteration} — {description}"
        self.res_state.set(msg)

    def _res_data(self):
        """Данные для вкладки «Невязки»: текущий расчёт или история законченной поляры RANS."""
        src = self.res_src.get()
        if src == "текущий расчёт":
            return self._live
        for p in self.polars:
            if p.method == "rans" and p.label == src and p.field_ctx:
                D = self._new_res()
                D["timing"] = p.field_ctx.get("run_timing") or D["timing"]
                for a, H in zip(p.field_ctx.get("alpha", p.alpha), p.field_ctx.get("history") or ()):
                    if H is None or not len(H["it"]):
                        continue
                    cf_ = H.get("cfl")
                    for j in range(len(H["it"])):
                        self._res_add(D, a, int(H["it"][j]), H["res"][j], H["rn"][j], H["cl"][j], H["cd"][j],
                                      cf_[j] if cf_ is not None and j < len(cf_) else None)
                    D["rref"] = max(D["rref"], H.get("rref", 1.0))
                    if H.get("r_fs"):
                        D.setdefault("r_fs", {})[float(a)] = float(H["r_fs"])
                    D["events"] += [(float(a), int(e[0]), e[1]) for e in H.get("events", [])]
                return D
        return None

    @staticmethod
    def _relative_residual(values):
        """Display-only normalization per trace (or per column)."""
        valid = np.isfinite(values) & (values > 0)
        first = valid.argmax(axis=0)
        start = np.take_along_axis(values, np.expand_dims(first, axis=0), axis=0)[0]
        start = np.where(valid.any(axis=0), start, np.nan)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            scaled = np.where(valid, values / start, np.nan)
        return np.where(np.isfinite(scaled) & (scaled > 0), scaled, np.nan), start

    def plot_res(self):
        import matplotlib as mpl
        self._res_drawn = time.monotonic()
        fig = self.res_fig
        fig.clear()
        D = self._res_data()
        self._show_res_timing(D)
        if not D or not D["angles"]:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "Ход невязок появится во время расчёта RANS", ha="center", va="center",
                    transform=ax.transAxes, color="#555")
            ax.set_axis_off()
            self.res_state.set("")
            self.cb_res_angle["values"] = ["все углы"]
            self.res_angle.set("все углы")
            self.res_canvas.draw_idle()
            return
        angs = sorted(D["angles"])
        vals = ["все углы"] + [f"{a:g}" for a in angs]
        self.cb_res_angle["values"] = vals
        if self.res_angle.get() not in vals:
            self.res_angle.set("все углы")
        sel = self.res_angle.get()
        orders = self._res_orders()
        rfs = D.get("r_fs", {})
        relative = self.res_relative.get()
        names = ["неразрывность", "импульс x", "импульс y", "энергия", "турбулентность ν̃", "переход ñ", "перемежаемость γ"]
        if any(np.array(D["angles"][a_]["res"]).shape[1] == 6 for a_ in angs):      # k-ω SST
            names = names[:4] + ["турбулентность k", "диссипация ω"]
        show = angs if sel == "все углы" else [float(sel)]
        neq = max(np.array(D["angles"][a]["res"]).shape[1] for a in show)
        cmap = mpl.colormaps["viridis"]
        cols = {a: (cmap(0.05 + 0.85 * k / max(1, len(show) - 1)) if len(show) > 1 else "#1f5fa8")
                for k, a in enumerate(show)}

        def style(ax_, small=False):
            ax_.grid(alpha=0.25, which="major")
            ax_.tick_params(labelsize=7 if small else 8)
            for sp_ in ("top", "right"):
                ax_.spines[sp_].set_visible(False)

        # раскладка: сверху — сумма (главный график) и справа Cl, CFL; снизу — уравнения
        gs = fig.add_gridspec(2, 1, height_ratios=[1.6, 1.0])
        top = gs[0].subgridspec(2, 3, wspace=0.08, hspace=0.12)
        ax1 = fig.add_subplot(top[:, :2])
        ax_cl = fig.add_subplot(top[0, 2])
        ax_cf = fig.add_subplot(top[1, 2], sharex=ax_cl)
        bot = gs[1].subgridspec(1, neq)
        axs = [fig.add_subplot(bot[0, j]) for j in range(neq)]
        for a in show:
            A = D["angles"][a]
            R = np.array(A["res"])
            col = cols[a]
            total = np.asarray(A["rn"], dtype=float)
            start = 1.0
            if relative:
                total, start = self._relative_residual(total)
                R, _ = self._relative_residual(R)
            ax1.semilogy(A["it"], total, "-", color=col, lw=1.6, label=f"α = {a:g}°")
            if orders is not None and a in rfs and np.isfinite(start):
                with np.errstate(over="ignore", under="ignore"):
                    threshold = 10.0 ** (-orders) * rfs[a] / start
                if np.isfinite(threshold) and threshold > 0:
                    ax1.axhline(threshold, color=col, ls="--", lw=0.9, alpha=0.8)
            for j in range(R.shape[1]):
                axs[j].semilogy(A["it"], R[:, j], "-", color=col, lw=0.9)
            ax_cl.plot(A["it"], A["cl"], "-", color=col, lw=1.2)
            cf_ = np.asarray(A.get("cfl", []), float)
            if cf_.size and np.isfinite(cf_).any():
                ax_cf.semilogy(A["it"], cf_, "-", color=col, lw=1.0)
        ax1.set_title(("Общая невязка: R/R₀" if relative else "Общая невязка: R") +
                      (" · пунктир: действующий порог" if orders is not None and rfs else ""),
                      fontsize=9, loc="left")
        ax1.set_xlabel("итерация Ньютона на угле", fontsize=8)
        evs = [e for e in D.get("events", []) if sel == "все углы" or abs(e[0] - float(sel)) < 1e-9]
        for k_, (a_, it_, txt) in enumerate(evs):
            ax1.axvline(it_, color="#d9480f", lw=0.9, ls="-.", alpha=0.8,
                        label="откат / отмена шага / ручное действие" if k_ == 0 else None)
        style(ax1)
        if len(show) <= 12 or evs:
            ax1.legend(fontsize=7, ncol=2 if len(show) > 6 else 1, loc="upper right", framealpha=0.85)
        # Cl (и Cd для одного угла), CFL
        cls = [D["angles"][a]["cl"][len(D["angles"][a]["cl"]) // 3:] for a in show if D["angles"][a]["cl"]]
        allc = np.concatenate([np.asarray(c_, float) for c_ in cls if len(c_)]) if cls else np.array([])
        if allc.size:
            lo, hi = np.nanmin(allc), np.nanmax(allc)
            ax_cl.set_ylim(lo - 0.1 * (hi - lo) - 0.01, hi + 0.1 * (hi - lo) + 0.01)
        ax_cl.set_title("Cl" + (" и Cd" if sel != "все углы" else ""), fontsize=9, loc="left")
        if sel != "все углы":
            A = D["angles"][float(sel)]
            ax3 = ax_cl.twinx()
            ax3.plot(A["it"], A["cd"], "-", color="#c92a2a", lw=1.0)
            ax3.tick_params(labelsize=7, colors="#c92a2a")
            v_ = A["cd"][len(A["cd"]) // 3:]
            if len(v_):
                lo, hi = float(np.nanmin(v_)), float(np.nanmax(v_))
                ax3.set_ylim(lo - 0.1 * (hi - lo) - 1e-4, hi + 0.1 * (hi - lo) + 1e-4)
        style(ax_cl, True)
        ax_cl.tick_params(labelbottom=False)
        ax_cf.set_title("CFL", fontsize=9, loc="left")
        style(ax_cf, True)
        ax_cf.set_xlabel("итерация", fontsize=8)
        for j in range(neq):
            axs[j].set_title(names[j] if j < len(names) else f"уравнение {j + 1}", fontsize=8, loc="left")
            style(axs[j], True)
            if relative and j == 0:
                axs[j].set_ylabel("R/R₀", fontsize=8)
        self._show_res_state(D, orders, evs[-1] if evs else None)
        self.res_canvas.draw_idle()

    def _rans_polar_for_continue(self):
        src = self.res_src.get()
        cand = [p for p in self.polars if p.method == "rans" and p.field_ctx]
        sel = [p for p in cand if p.label == src]
        return sel[-1] if sel else (cand[-1] if cand else None)

    def _init_rans_controls(self):
        from .rans import RansControl

        self._begin_live_res()
        self._rans_ctl = RansControl(monitor=lambda d: self.q.put(("iter", d)), timing=True)
        self._rans_snapshots = {}
        self._rans_ctl.snapshot = lambda alpha, point: self.q.put(("rans_snapshot", alpha, point))
        self._reset_pause()
        self._last_rans_checkpoint = None
        self._rans_job_active = True

    def _run_saved_rans_job(self, source, operation, *, comparison=False):
        self._init_rans_controls()
        self.stop_flag.clear()
        self.btn_run.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.btn_skip.configure(state="disabled" if comparison else "normal")
        self.progress["value"] = 0
        if comparison:
            self._rans_ctl.snapshot = None
            self._comparison_active = True
            for widget in self._manual_rans_widgets:
                widget.state(["disabled"])
            self.nb.select(self.t_res_frame)
            self.status.set("Сравниваю расчёты с локальным сгущением и без него…")
        else:
            self.status.set("Добавляю углы к сохранённой поляре…" if source is not None
                            else "Досчитываю несошедшиеся углы…")
        control = self._rans_ctl

        def job():
            try:
                def cb(text, frac):
                    self.q.put(("progress", text, frac))
                    return self.stop_flag.is_set()

                def checkpoint(polar):
                    self.q.put(("checkpoint", source, tuple(polar) if comparison else (polar,)))

                result = operation(cb, control, checkpoint)
                if comparison:
                    self.q.put(("comparison_done", *result))
                elif source is not None:
                    self.q.put(("run_cancelled",) if result is source else ("replace", source, result))
                else:
                    self.q.put(("resumed", result))
            except Exception as e:  # noqa: BLE001
                self.q.put(("error", str(e) or type(e).__name__, traceback.format_exc()))

        self.worker = threading.Thread(target=job, daemon=True)
        self.worker.start()

    def _refinement_selection(self):
        """Only use the selection in the active tab. Never fall back to the last run."""
        tab = self.nb.select()
        if tab == str(self.t_table_frame):
            p = self._result_for_edit()
            rows = self.table.selection()
            if p is not None and len(rows) == 1 and rows[0] in self._point_rows:
                return self._point_rows[rows[0]]
            return p, None
        if tab == str(self.t_res_frame):
            label, angle = self.res_src.get(), self.res_angle.get()
        elif tab == str(self.t_fl.frame):
            label, angle = self.fl_polar.get(), self.cp_alpha.get()
        else:
            return None, None
        p = next((p for p in self.polars if p.label == label), None)
        if p is None:
            return None, None
        indices = [i for i, a in enumerate(p.alpha) if f"{a:g}" == angle]
        return p, indices[0] if len(indices) == 1 else None

    def refinement_dialog(self):
        from .residual_window import WINDOW_SIZE

        if not self._edit_results_allowed():
            return
        title = "Локальное сгущение RANS (эксперимент)"
        p, index = self._refinement_selection()
        if p is None or not self._has_saved_rans_field(p):
            messagebox.showinfo(title, "Выберите расчёт RANS с сохранённой сеткой и полем на вкладке "
                                "«Таблица», «Невязки» или «Поле течения».", parent=self)
            return
        ctx = p.field_ctx
        mesh = ctx["mesh"]
        if (not str(getattr(mesh, "generator", "")).startswith("С-блок")
                or getattr(mesh, "local_refinement", None) is not None):
            messagebox.showinfo(title, "Выберите исходную сетку гибридного С-блока до сгущения.", parent=self)
            return
        indices = [i for i, state in enumerate(ctx["states"]) if state is not None]
        win = tk.Toplevel(self)
        win.title(title)
        win.transient(self)
        frame = ttk.Frame(win, padding=12)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(1, weight=1)
        count = f"{mesh.n_cells:,}".replace(",", " ")
        model = ctx.get("turb_model", (ctx.get("solver_opts") or {}).get("turb_model", "sa")).upper()
        description = (f"{p.label}\nЯчеек {count} · Re {p.re:g} · M {p.mach:g} · {model}\n\n"
                       "Сравним два продолжения от одного поля с сохранёнными настройками CFL, "
                       "турбулентности и сходимости. Исходная поляра и сетка сохранятся.\n\n"
                       f"Если за {WINDOW_SIZE} принятых итераций высокая невязка в ячейках устойчиво колеблется, "
                       "один раз сгустим внешние треугольники С-блока у профиля. Пристеночные ряды "
                       "сохраним. Второй результат появится после проверок сетки и переноса поля.")
        ttk.Label(frame, text=description, wraplength=500).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))
        ttk.Label(frame, text="Один угол атаки").grid(row=1, column=0, sticky="w")
        angle = ttk.Combobox(frame, state="readonly", width=28, values=[
            f"{p.alpha[i]:.10g}° · " + ("принят" if p.ok[i] else "не принят") for i in indices])
        angle.grid(row=1, column=1, sticky="e", pady=3)
        if index is None:
            index = next((i for i in indices if not p.ok[i]), indices[0])
        if index in indices:
            angle.current(indices.index(index))
        else:
            angle.set("Нет поля · выберите угол")
        elements = ctx["elements"]
        flap = None
        if len(elements) > 1:
            ttk.Label(frame, text="Закрылок для оценки отрыва").grid(row=2, column=0, sticky="w")
            flap = ttk.Combobox(frame, state="readonly", width=28, values=[
                f"№ {i} · {e.name}" for i, e in enumerate(elements[1:], start=2)])
            flap.current(len(elements) - 2)
            flap.grid(row=2, column=1, sticky="e", pady=3)
        else:
            ttk.Label(frame, text="Отдельного закрылка нет. Оценка отрыва недоступна.").grid(
                row=2, column=0, columnspan=2, sticky="w", pady=3)
        label = "Лимит попыток на каждый вариант"
        ttk.Label(frame, text=label).grid(row=3, column=0, sticky="w")
        limit = tk.StringVar(win, value=self.rans_iter.get())
        ttk.Entry(frame, textvariable=limit, width=9).grid(row=3, column=1, sticky="e", pady=3)

        def apply():
            if angle.current() < 0:
                messagebox.showinfo(title, "Выберите угол с сохранённым полем.", parent=win)
                return
            try:
                budget = self._num(limit, label, WINDOW_SIZE + 2, integer=True)
            except ValueError as exc:
                messagebox.showerror(title, str(exc), parent=win)
                return
            selected = indices[angle.current()]
            body = None if flap is None else flap.current() + 1
            win.destroy()
            self._start_comparison(p, selected, budget, body)

        ttk.Button(frame, text="Запустить сравнение", command=apply).grid(row=4, column=0, sticky="w", pady=(9, 0))
        ttk.Button(frame, text="Отмена", command=win.destroy).grid(row=4, column=1, sticky="e", pady=(9, 0))
        win.bind("<Escape>", lambda _: win.destroy())
        self._center(win)
        win.grab_set()

    def _start_comparison(self, polar, index, budget, body):
        def operation(callback, control, checkpoint):
            from .adaptive_rans import run_comparison

            return run_comparison(polar, index, max_iter=budget, body=body, callback=callback,
                                  control=control, checkpoint=checkpoint)

        # A None replacement source makes every checkpoint append-only.
        self._run_saved_rans_job(None, operation, comparison=True)

    def _finish_comparison(self, results, report):
        self._last_rans_checkpoint = None
        self._finish()
        # The live monitor covers both runs. Keep their individual timings.
        for polar in results:
            self.add_polar(polar)
        if results:
            self._autosave()
            self.nb.select(self.t_table_frame)
            self._focus_result(results[-1])
            self.res_src.set(results[-1].label)
            self.res_angle.set("все углы")
            self.plot_res()
        self.status.set(f"Локальное сгущение RANS · новых результатов — {len(results)}.")
        if not self.__dict__.get("_closing"):
            self._show_comparison_report(report)

    def saved_comparison_report(self):
        p, _ = self._refinement_selection()
        report = (p.field_ctx or {}).get("refinement_experiment") if p is not None else None
        if not report:
            messagebox.showinfo("Отчёт о сгущении RANS", "В таблице выберите один из результатов "
                                "сравнения с локальным сгущением.", parent=self)
            return
        self._show_comparison_report(report)

    def _show_comparison_report(self, report):
        from .adaptive_rans import format_report

        text = format_report(report)
        win = tk.Toplevel(self)
        win.title("Сравнение RANS · локальное сгущение")
        win.transient(self)
        frame = ttk.Frame(win, padding=12)
        frame.pack(fill="both", expand=True)
        buttons = ttk.Frame(frame)
        buttons.pack(side="bottom", fill="x", pady=(8, 0))
        box = tk.Text(frame, width=88, height=20, wrap="word", padx=8, pady=8)
        scroll = ttk.Scrollbar(frame, command=box.yview)
        scroll.pack(side="right", fill="y")
        box.configure(yscrollcommand=scroll.set)
        box.pack(fill="both", expand=True)
        box.insert("end", text)
        box.configure(state="disabled")

        def copy_report():
            self.clipboard_clear()
            self.clipboard_append(text)
            self.status.set("Сравнение RANS скопировано.")

        ttk.Button(buttons, text="Копировать отчёт", command=copy_report).pack(side="left")
        ttk.Button(buttons, text="Закрыть", command=win.destroy).pack(side="right")
        win.bind("<Escape>", lambda _: win.destroy())
        self._center(win)

    def _current_cfl_options(self):
        options = App._cfl_step_options(self.cfl_vars)
        mode = self.cfl_mode_v
        options["cfl_mode"] = mode
        if mode == "formula":
            from .rans import cfl_formula

            expr = self.cfl_formula.get()
            cfl_formula(expr, n=0, orders=0.0, res=1.0, dres=1.0, cfl=options["cfl_start"])
            options["cfl_formula"] = expr
        return options

    def _extend_saved_rans(self, polar, angles, limit, options=None, *, include_incomplete=False):
        def operation(callback, control, checkpoint):
            return core.extend_rans(polar, angles, callback, limit, control,
                                    cfl_options=options, checkpoint=checkpoint,
                                    include_incomplete=include_incomplete)

        self._run_saved_rans_job(polar, operation)

    def add_rans_angles(self):
        """Добавить новые углы к явно выбранной поляре без повторного ввода профиля."""
        if not self._edit_results_allowed():
            return
        if self.nb.select() == str(self.t_res_frame):
            p = next((q for q in self.polars if q.method == "rans" and q.label == self.res_src.get()), None)
        else:
            p = self._result_for_edit()
        title = "Добавить углы к расчёту RANS"
        if p is None or p.method != "rans":
            messagebox.showinfo(title, "Выберите расчёт RANS в таблице или в списке на вкладке «Невязки».",
                                parent=self)
            return
        ctx = p.field_ctx or {}
        mesh = ctx.get("mesh")
        if mesh is None or not ctx.get("elements"):
            messagebox.showinfo(title, "Для добавления углов нужна сохранённая геометрия и рабочая сетка.",
                                parent=self)
            return
        win = tk.Toplevel(self)
        win.title(title)
        win.transient(self)
        frame = ttk.Frame(win, padding=12)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(1, weight=1)
        model = ctx.get("turb_model", "sa").upper()
        chord = ctx.get("chord", p.chord_ref)
        count = f"{mesh.n_cells:,}".replace(",", " ")
        conditions = f"{p.label}\n{count} ячеек · Re {p.re:g} · M {p.mach:g} · c {chord:g} · {model}"
        ttk.Label(frame, text=conditions, wraplength=500).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 7))
        notes = ("Старт от ближайшей принятой точки." if core.rans_seeds(p)
                 else "Старт с поля набегающего потока.")
        opts = ctx.get("solver_opts") or {}
        if opts.get("lam_xtr_table") and not ctx.get("transition_recipe"):
            notes += " Переход берётся из сохранённой таблицы."
        ttk.Label(frame, text=notes, wraplength=500).grid(row=1, column=0, columnspan=2, sticky="w")
        start = min(90., max(map(float, p.alpha)) + .5)
        values = [tk.StringVar(win, value=v) for v in (f"{start:g}", f"{start:g}", "0,5", self.rans_iter.get())]
        labels = ("Угол от, °", "Угол до, °", "Шаг, °", "Итераций на угол")
        for row, (label, var) in enumerate(zip(labels, values), start=2):
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=2)
            ttk.Entry(frame, textvariable=var, width=9).grid(row=row, column=1, sticky="e", pady=2)
        use_current_cfl = tk.BooleanVar(win, value=False)
        ttk.Checkbutton(frame, text="Взять текущий CFL со вкладки «Невязки»",
                        variable=use_current_cfl).grid(row=6, column=0, columnspan=2, sticky="w", pady=5)

        def apply():
            try:
                a0 = self._num(values[0], labels[0], -90, 90)
                a1 = self._num(values[1], labels[1], -90, 90)
                step = self._num(values[2], labels[2], 1e-3, 90)
                limit = self._num(values[3], labels[3], 1, integer=True)
                angles = core.rans_extension_angles(p, core.alpha_range(a0, a1, step))
                if not len(angles):
                    raise ValueError("Все заданные углы уже есть в поляре.")
                cfl = self._current_cfl_options() if use_current_cfl.get() else None
            except ValueError as exc:
                messagebox.showerror(title, str(exc), parent=win)
                return
            win.destroy()
            self._extend_saved_rans(p, angles, limit, cfl)

        ttk.Button(frame, text="Добавить и рассчитать", command=apply).grid(row=7, column=0, sticky="w", pady=(5, 0))
        ttk.Button(frame, text="Отмена", command=win.destroy).grid(row=7, column=1, sticky="e", pady=(5, 0))
        win.bind("<Return>", lambda _: apply())
        win.bind("<Escape>", lambda _: win.destroy())
        win.grab_set()

    def continue_rans(self):
        """Досчитать несошедшиеся углы выбранной (или последней) поляры RANS."""
        if (self.__dict__.get("_closing") or self.__dict__.get("_rans_job_active")
                or (self.worker and self.worker.is_alive())):
            return
        p = self._rans_polar_for_continue()
        if p is None:
            messagebox.showinfo("Досчитать", "Выберите расчёт RANS на вкладке «Невязки».")
            return
        ctx = p.field_ctx
        mesh = ctx.get("mesh")
        if mesh is None:
            messagebox.showinfo("Досчитать", "Сетка этого расчёта недоступна.")
            return
        bad = [f"{a:g}" for a, ok in zip(p.alpha, p.ok) if not ok]
        if not bad:
            messagebox.showinfo("Досчитать", f"В поляре «{p.label}» все углы уже сошлись.")
            return
        try:
            rit = int(self.rans_iter.get())
            if rit < 1:
                raise ValueError("Число дополнительных итераций должно быть положительным.")
            conv = None if ctx.get("conv") is not None else self.conv_settings()
            from .parallel import resolve_workers
            nw = resolve_workers(self.cores.get()) if self.rans_parallel.get() else 1
            overrides = {}
            mode = self.__dict__.get("cfl_mode_v", "grow")
            stored_mode = (ctx.get("solver_opts") or {}).get("cfl_mode")
            if mode == "adaptive" or (mode == "grow" and stored_mode == "adaptive"
                                      and self.__dict__.get("_cfl_preset_selected")):
                overrides["solver_opts"] = dict(App._cfl_step_options(self.cfl_vars), cfl_mode=mode)
        except ValueError as e:
            messagebox.showerror("Ошибка", str(e))
            return
        states = ctx.get("states")
        has_state = states is not None and any(state is not None for state in states)
        starting_point = ("Начальное поле берётся из сохранённых решений."
                          if has_state else "Начальное поле будет построено из условий набегающего потока.")
        if overrides:
            cfl_label = "адаптивный" if mode == "adaptive" else "обычный"
            starting_point += f"\nБудет применён {cfl_label} CFL."
        if not messagebox.askyesno("Досчитать",
                                   f"Продолжить «{p.label}» на сохранённой сетке ({mesh.n_cells} ячеек)?\n\n"
                                   f"Углы α = {', '.join(bad)}°. До {rit} дополнительных итераций на угол.\n"
                                   f"{starting_point}"):
            return
        def operation(callback, control, checkpoint):
            return core.continue_rans(p, callback, rit, conv=conv, control=control, workers=nw,
                                      checkpoint=checkpoint, **overrides)

        self._run_saved_rans_job(None, operation)

    def save_res_csv(self):
        D = self._res_data()
        if not D or not D["angles"]:
            messagebox.showinfo("Нет данных", "Нет хода невязок: выберите расчёт RANS на вкладке «Невязки».")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV (Excel)", "*.csv")],
                                            initialfile="residuals.csv")
        if not path:
            return
        import csv
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh, delimiter=";")
            w.writerow(["alpha", "итерация", "невязка: неразрывность", "импульс x", "импульс y", "энергия",
                        "турбулентность", "сумма", "Cl", "Cd"])
            for a in sorted(D["angles"]):
                A = D["angles"][a]
                for j in range(len(A["it"])):
                    w.writerow([f"{a:g}", A["it"][j]] + [f"{v:.6e}" for v in A["res"][j]] +
                               [f"{A['rn'][j]:.6e}", f"{A['cl'][j]:.6f}", f"{A['cd'][j]:.6f}"])
        self.status.set(f"Ход невязок сохранён: {path}")

    def _unique_result_name(self, name, exclude=None):
        name = " ".join(str(name).split()) or "Расчёт"
        used = {p.label.casefold() for p in self.polars if p is not exclude}
        used.add("текущий расчёт")
        if name.casefold() not in used:
            return name
        number = 2
        while f"[{number}] {name}".casefold() in used:
            number += 1
        return f"[{number}] {name}"

    def _refresh_result_selectors(self, field_choice=None, residual_choice=None):
        previous_field = self.fl_polar.get()
        fields = [p for p in self.polars if p.field_ctx is not None]
        names = [p.label for p in fields]
        self.cb_fl_polar["values"] = names
        choice = field_choice if field_choice is not None else self.fl_polar.get()
        self.fl_polar.set(choice if choice in names else (names[-1] if names else ""))
        residuals = ["текущий расчёт"] + [p.label for p in self.polars if p.method == "rans"]
        self.cb_res_src["values"] = residuals
        choice = residual_choice if residual_choice is not None else self.res_src.get()
        self.res_src.set(choice if choice in residuals else "текущий расчёт")
        if self.res_src.get() == "текущий расчёт" and getattr(self, "_live", None) is None and len(residuals) > 1:
            self.res_src.set(residuals[-1])
        angles = sorted({f"{a:g}" for p in self.polars for a in p.alpha}, key=float)
        self.cb_alpha["values"] = angles
        self.cb_alpha_bl["values"] = angles
        p = next((p for p in fields if p.label == self.fl_polar.get()), None)
        if hasattr(self, "_field_qty_box"):
            from .openfoam_field import quantities_for
            external = p is not None and p.method == "openfoam"
            quantities = quantities_for((p.field_ctx or {}).get("turbulence_model")) if external else self._native_field_quantities
            self._field_qty_box["values"] = quantities
            self._field_lines_box.state(["disabled"] if external else ["!disabled"])
            if self.fl_qty.get() not in quantities:
                self.fl_qty.set(quantities[0])
        field_angles = [f"{a:g}" for a in p.alpha] if p is not None else []
        self.cb_alpha_fl["values"] = field_angles
        available = field_angles or angles
        if self.cp_alpha.get() not in available:
            self.cp_alpha.set(min(available, key=lambda a: abs(float(a) - 4)) if available else "")
        if previous_field != self.fl_polar.get():
            self._clear_field_display()

    def _clear_field_display(self):
        self._field_last = None
        self.t_fl.fig.clear()
        ax = self.t_fl.fig.add_subplot(111)
        ax.text(.5, .5, "Выберите расчёт и угол, затем нажмите «Построить»", ha="center", va="center",
                transform=ax.transAxes, color="#555")
        ax.set_axis_off()
        self.t_fl.draw()

    def _invalidate_field(self):
        self._field_generation = getattr(self, "_field_generation", 0) + 1
        self._field_cache.clear()
        self._clear_field_display()

    def _field_key_polar(self, key):
        if len(key) != 4 or key[3] != getattr(self, "_field_generation", 0):
            return None
        return next((p for p in self.polars if id(p) == key[0] and p.field_ctx is not None
                     and 0 <= key[1] < len(p.alpha)), None)

    def _refresh_openfoam_field(self):
        live = getattr(self, "of_live", None)
        if live is not None and live.showing():
            live.redraw()
            return
        if any(p.label == self.fl_polar.get() and p.method == "openfoam" and p.field_ctx
               for p in self.polars):
            self.plot_field()

    def _field_selection_changed(self, _event=None):
        self._refresh_result_selectors()
        self._clear_field_display()
        self._refresh_openfoam_field()

    def _rebuild_results(self, field_choice=None, residual_choice=None, focus=None, keep_field=False):
        tab = self.nb.select()
        last = getattr(self, "_field_last", None)
        if not keep_field:
            self._invalidate_field()
        polars = list(self.polars)
        self.polars = []
        self._grp_polar, self._point_rows = {}, {}
        self.table.delete(*self.table.get_children())
        self.notes.delete("1.0", "end")
        self._rebuilding_results = True
        try:
            for p in polars:
                self.add_polar(p)
        finally:
            self._rebuilding_results = False
        self._refresh_result_selectors(field_choice, residual_choice)
        self.replot()
        self.plot_res()
        if focus is not None:
            self._focus_result(focus)
        if keep_field and last:
            self._clear_field_display()
            self._draw_field(*last)
        self.nb.select(tab)

    def _focus_result(self, polar):
        group = next((g for g, p in self._grp_polar.items() if p is polar), None)
        if group:
            self.table.selection_set(group)
            self.table.see(group)

    def replace_polar(self, old, new, preserve_undo=False):
        """Replace in place, retaining result order and consistent selectors."""
        if not preserve_undo:
            self._discard_result_undo()
        field, residual = self.fl_polar.get(), self.res_src.get()
        new.label = self._unique_result_name(new.label, exclude=old)
        for i, p in enumerate(self.polars):
            if p is old:
                self.polars[i] = new
                break
        else:
            self.add_polar(new)
            return
        self._rebuild_results(new.label if field == old.label else field,
                              new.label if residual == old.label else residual, focus=new)

    def _result_context_menu(self, event):
        row = self.table.identify_row(event.y)
        if not row:
            return
        if row not in self.table.selection():
            self.table.selection_set(row)
        try:
            self.result_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self.result_menu.grab_release()

    def _edit_results_allowed(self):
        if ((self.worker and self.worker.is_alive()) or self.btn_run.instate(["disabled"])
                or self.__dict__.get("_closing") or getattr(self, "_anim_running", False)):
            messagebox.showinfo("Расчёты", "Редактирование доступно после завершения или остановки текущего расчёта.",
                                parent=self)
            return False
        return True

    def _selected_results(self):
        selected = set()
        for row in self.table.selection():
            group = self.table.parent(row) or row
            p = self.__dict__.get("_grp_polar", {}).get(group)
            if p is not None:
                selected.add(id(p))
        return [p for p in self.polars if id(p) in selected]

    def _result_for_edit(self, from_field=False):
        if from_field or self.nb.select() == str(self.t_fl.frame):
            return next((p for p in self.polars if p.label == self.fl_polar.get()), None)
        selected = self._selected_results()
        return selected[0] if len(selected) == 1 else None

    def show_wall_yplus(self):
        """Статистика по сохранённым полям на всех углах одной поляры."""
        from .wall_yplus import yplus_summary

        title = "y⁺ по полю RANS"
        if self.nb.select() == str(self.t_res_frame):
            p = next((q for q in self.polars if q.method == "rans" and q.label == self.res_src.get()), None)
        else:
            p = self._result_for_edit()
        if p is None or p.method != "rans":
            messagebox.showinfo(title, "Выберите расчёт RANS в таблице, на вкладке «Невязки» "
                                "или «Поле течения».", parent=self)
            return
        headers = ("α, °", "Элемент", "Граней", "Медиана", "P95", "Макс. y⁺", "x макс.", "y макс.", "Статус")
        rows = []
        errors = []
        for i, angle in enumerate(p.alpha):
            status = core.rans_point_status(p, i) or ("Принято" if p.ok[i] else "Не принято")
            try:
                values = yplus_summary(p, i)
            except ValueError as exc:
                values = []
                errors.append(f"α = {angle:g}°. {exc}")
            for v in values:
                rows.append((f"{angle:g}", str(v["body"] + 1), str(v["count"]), f"{v['median']:.4g}",
                             f"{v['p95']:.4g}", f"{v['max']:.4g}", f"{v['x']:.7g}", f"{v['y']:.7g}", status))
            if not values:
                rows.append((f"{angle:g}", "—", "—", "—", "—", "—", "—", "—", "Нет данных"))
        if not any(row[1] != "—" for row in rows):
            messagebox.showinfo(title, errors[0] if errors else "В поляре нет сохранённых полей.", parent=self)
            return
        win = tk.Toplevel(self)
        win.title(title)
        win.transient(self)
        frame = ttk.Frame(win, padding=10)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(2, weight=1)
        ttk.Label(frame, text=p.label, wraplength=800).grid(row=0, column=0, sticky="w")
        info = ("y⁺ рассчитан по трению на стенке и расстоянию до центра первой ячейки. "
                "У 95 % граней y⁺ не превышает P95. Координаты максимума даны в единицах геометрии.")
        if errors:
            info += f"\nНе обработано углов — {len(errors)}. {errors[0]}"
        ttk.Label(frame, text=info, wraplength=800).grid(row=1, column=0, sticky="w", pady=6)
        table = ttk.Treeview(frame, columns=headers, show="headings", height=min(18, len(rows)))
        for key, width in zip(headers, (62, 76, 72, 90, 75, 86, 100, 100, 160)):
            table.heading(key, text=key)
            table.column(key, width=width, anchor="center")
        for row in rows:
            table.insert("", "end", values=row)
        table.grid(row=2, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=table.yview)
        scroll.grid(row=2, column=1, sticky="ns")
        table.configure(yscrollcommand=scroll.set)

        def copy_table():
            self.clipboard_clear()
            self.clipboard_append("\n".join("\t".join(row) for row in (headers, *rows)))

        ttk.Button(frame, text="Копировать таблицу", command=copy_table).grid(row=3, column=0, sticky="w", pady=(8, 0))
        ttk.Button(frame, text="Закрыть", command=win.destroy).grid(row=3, column=0, sticky="e", pady=(8, 0))
        win.bind("<Escape>", lambda _: win.destroy())

    def open_openfoam_dialog(self, *, prefer_current=False):
        if not self._fluent_mesh_change_allowed():
            return
        from .gui_openfoam import open_dialog
        open_dialog(self, prefer_current=prefer_current)

    def show_openfoam_result(self, path, result=None, *, keep_tab=False):
        from .openfoam_table import as_polar
        p = as_polar(path, result)
        return_tab = self.nb.select() if keep_tab else self.t_table_frame
        origin = p.notes[-1]
        found = next((q for q in self.polars if q.method=="openfoam" and origin in q.notes), None)
        if found is None:
            self.add_polar(p)
            self._autosave_snapshot(self._session_polars())
        elif p.field_ctx is not None and found.field_ctx != p.field_ctx:
            found.field_ctx = p.field_ctx
            self._invalidate_field()
            self._autosave_snapshot(self._session_polars())
        selected = found if found is not None else p
        self._focus_result(selected)
        if selected.field_ctx:
            self._refresh_result_selectors(field_choice=selected.label)
            self.nb.select(self.t_fl.frame)
            self.plot_field()
            return True
        if return_tab:
            self.nb.select(return_tab)
        return False

    def openfoam_wall_drag_dialog(self):
        from .openfoam_wall_drag import read_wall_drag, view_drag
        p=self._result_for_edit()
        if p is None or p.method!="openfoam":
            messagebox.showinfo("Cd по элементам", "Выберите результат OpenFOAM на вкладке «Таблица».",parent=self)
            return
        ctx=p.field_ctx or {}
        case=ctx.get("case_dir") or next((x.removeprefix("Проект OpenFOAM: ") for x in p.notes
                                         if x.startswith("Проект OpenFOAM: ")),None)
        step=ctx.get("result_step")
        if not case:
            messagebox.showinfo("Cd по элементам", "Не найдена папка расчёта.",parent=self)
            return
        try:
            if step is None:
                from .openfoam_bridge import read_coefficients
                step=read_coefficients(case)[-1]["Time"]
            value=read_wall_drag(case,step,float(p.cd[-1]))
        except (OSError,ValueError,IndexError) as exc:
            messagebox.showinfo("Cd по элементам",
                f"{exc}\nДля старого результата продолжите расчёт из сохранённого поля хотя бы на одну итерацию.",parent=self)
            return
        view_drag(self,p.label,value)

    def open_openfoam_result(self):
        title = "Открыть результат OpenFOAM"
        if not self._edit_results_allowed():
            return
        path = filedialog.askdirectory(parent=self,title="Выберите папку результата Aero2D_OF_…")
        if path:
            try:
                self.show_openfoam_result(path)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                messagebox.showerror(title,str(exc),parent=self)

    def import_fluent_preview(self):
        from .fluent_import import read_fluent_mesh

        if not self._fluent_mesh_change_allowed():
            return
        title = "Импорт сетки Fluent"
        path = filedialog.askopenfilename(parent=self, title=title,
                                           filetypes=[("Fluent 2D Legacy ASCII", "*.msh")])
        if not path:
            return
        raw = simpledialog.askstring(
            title, "Опорная хорда в единицах файла (например, 0,3 для хорды 0,3 м).\n"
                   "Оставьте пустым, чтобы взять длину крупнейшего элемента по X.\n"
                   "Оси не поворачиваются: направление набегающего потока при α=0° — +X.",
            initialvalue="", parent=self)
        if raw is None:
            return
        self.status.set("Читаю и проверяю сетку Fluent…")
        self.update_idletasks()
        try:
            chord = float(raw.strip().replace(",", ".")) if raw.strip() else None
            mesh, elements, chord = read_fluent_mesh(path, chord_in_file=chord)
        except (OSError, ValueError, RuntimeError) as exc:
            self.status.set("Сетка Fluent не импортирована.")
            messagebox.showerror(title, str(exc), parent=self)
            return
        self._mesh_preview_request = None
        if editor := self.__dict__.get("profile_points"):
            editor.invalidate()
        self._fluent_import = (mesh, elements, chord, os.path.basename(path))
        if self.method.get() != "openfoam":
            self.method_name.set(next(name for name, key in self.METHODS_UI if key == "rans"))
            self._on_method()
        self.fluent_mesh_status.set(f"Источник: Fluent · {os.path.basename(path)} · {mesh.n_cells:,} ячеек")
        self.mesh_reset_import_button.state(["!disabled"])
        self._show_fluent_preview()
        messagebox.showinfo(title, f"Импортировано {mesh.n_cells:,} ячеек, элементов: {len(elements)}.\n"
                            "Стенки — стенки Aero2D, внешние входы и выходы — дальняя граница Aero2D. "
                            "Настройки Fluent и поля течения не импортируются.", parent=self)

    def _fluent_mesh_change_allowed(self):
        brush = self.__dict__.get("mesh_brush")
        return not (self.__dict__.get("_rans_job_active") or self.__dict__.get("_closing")
                    or (brush and brush.busy) or (self.worker and self.worker.is_alive()))

    def _show_fluent_preview(self):
        mesh, elements, chord, name = self._fluent_import
        try:
            re = self._openfoam_conditions()[2] if self.method.get() == "openfoam" else self._params()[3][0]
        except (ValueError, IndexError):
            re = 1e6
        self._set_mesh(self._current_mesh_signature(), mesh, re, chord)
        self.status.set(f"Сетка Fluent: {name}. Ячеек: {mesh.n_cells:,}. Готова к RANS.")

    def clear_fluent_preview(self):
        if self.__dict__.get("_fluent_import") and self._fluent_mesh_change_allowed():
            self._fluent_import = None
            self.fluent_mesh_status.set("Источник: генератор Aero2D")
            self.mesh_reset_import_button.state(["disabled"])
            self._clear_mesh_preview("Используется генератор Aero2D. Постройте свою сетку.")

    def export_preview_fluent_mesh(self):
        current = self.__dict__.get("_mesh")
        saved = self.__dict__.get("_preview_diagnostics")
        if (not current or not saved or current[1] is not saved[0]
                or current[0] != self._current_mesh_signature()
                or self.__dict__.get("_mesh_rejection")):
            messagebox.showinfo("Экспорт во Fluent", "Сначала постройте рабочую сетку для текущих параметров.",
                                parent=self)
            return
        self._export_fluent_mesh(saved[0], saved[1], "preview")

    def export_result_fluent_mesh(self):
        if self.nb.select() == str(self.t_res_frame):
            p = next((q for q in self.polars if q.method == "rans" and q.label == self.res_src.get()), None)
        else:
            p = self._result_for_edit()
        ctx = (p.field_ctx or {}) if p is not None and p.method == "rans" else {}
        mesh = ctx.get("mesh")
        if mesh is None:
            messagebox.showinfo("Экспорт во Fluent", "Выберите расчёт RANS с сохранённой рабочей сеткой.",
                                parent=self)
            return
        self._export_fluent_mesh(mesh, ctx.get("chord", p.chord_ref), "rans")

    def _export_fluent_mesh(self, mesh, chord_ref, kind):
        from .fluent_mesh import export_fluent_mesh

        title = "Экспорт во Fluent"
        raw = simpledialog.askstring(
            title, f"Опорная хорда в координатах Aero2D: {chord_ref:.8g}.\n"
                   "Введите её физическую длину в метрах. Координаты будут записаны в метрах.",
            initialvalue="1.0", parent=self)
        if raw is None:
            return
        try:
            from math import isfinite
            chord_m = float(raw.strip().replace(",", "."))
            if not isfinite(chord_m) or chord_m <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror(title, "Введите положительную длину хорды в метрах.", parent=self)
            return
        path = filedialog.asksaveasfilename(
            parent=self, title="Сохранить 2D-сетку Fluent", initialfile=f"aero2d-{kind}.msh",
            defaultextension=".msh", filetypes=[("Ansys Fluent mesh", "*.msh")])
        if not path:
            return
        try:
            export_fluent_mesh(mesh, path, chord_ref=chord_ref, chord_m=chord_m)
        except (OSError, ValueError) as exc:
            messagebox.showerror(title, str(exc), parent=self)
            return
        messagebox.showinfo(title, f"Сохранено: {mesh.n_cells:,} ячеек, {len(mesh.nodes):,} узлов.\n"
                                   f"Хорда: {chord_m:.8g} м.\n"
                                   "Откройте файл в Fluent 2D: File → Read → Mesh.", parent=self)

    def show_preview_mesh_diagnostics(self):
        current = self.__dict__.get("_mesh")
        saved = self.__dict__.get("_preview_diagnostics")
        if not current or not saved or current[1] is not saved[0]:
            messagebox.showinfo("Диагностика сетки", "Сначала постройте сетку.", parent=self)
            return
        self._mesh_diagnostics_window(*saved, "Предпросмотр сетки", cq=self._mesh_cq)

    def show_result_mesh_diagnostics(self):
        if self.nb.select() == str(self.t_res_frame):
            p = next((q for q in self.polars if q.method == "rans" and q.label == self.res_src.get()), None)
        else:
            p = self._result_for_edit()
        ctx = (p.field_ctx or {}) if p is not None and p.method == "rans" else {}
        mesh = ctx.get("mesh")
        if mesh is None:
            messagebox.showinfo("Диагностика сетки", "Выберите расчёт RANS с сохранённой рабочей сеткой.",
                                parent=self)
            return
        self._mesh_diagnostics_window(mesh, ctx.get("chord", p.chord_ref), ctx.get("re", p.re),
                                      "Рабочая сетка расчёта: " + p.label)

    def _mesh_diagnostics_window(self, mesh, chord, re, source, cq=None):
        from .mesh_diagnostics import mesh_diagnostics

        body = source + "\n\n" + mesh_diagnostics(mesh, chord, re, cq)
        win = tk.Toplevel(self)
        win.title("Диагностика сетки")
        win.transient(self)
        frame = ttk.Frame(win, padding=8)
        frame.pack(fill="both", expand=True)
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        view = tk.Text(frame, width=88, height=28, wrap="word")
        view.grid(row=0, column=0, sticky="nsew")
        view.insert("1.0", body)
        view.configure(state="disabled")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=view.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        view.configure(yscrollcommand=scroll.set)

        def copy_report():
            self.clipboard_clear()
            self.clipboard_append(body)

        ttk.Button(frame, text="Копировать отчёт", command=copy_report).grid(row=1, column=0, sticky="w")
        win.bind("<Escape>", lambda _: win.destroy())

    def show_result_mesh_options(self):
        if self.nb.select() == str(self.t_res_frame):
            p = self._rans_polar_for_continue()
        else:
            p = self._result_for_edit()
        title = "Параметры сетки расчёта"
        if p is None or p.method != "rans":
            messagebox.showinfo(title, "Выберите расчёт RANS в таблице или на вкладке «Невязки».", parent=self)
            return
        ctx = p.field_ctx or {}
        mesh = ctx.get("mesh")
        if mesh is None:
            messagebox.showinfo(title, "Сетка этого расчёта недоступна.", parent=self)
            return
        generator = getattr(mesh, "generator", None) or "сохранённая сетка"
        count = f"{mesh.n_cells:,}".replace(",", " ")
        lines = [p.label, f"Генератор — {generator}", f"Число ячеек — {count}"]
        if ctx.get("chord") is not None:
            lines.append(f"Опорная хорда — {ctx['chord']:.12g}")
        layers = self._wall_layer_info(mesh, ctx.get("chord"), show_requested=False)
        if layers:
            lines.append(layers)
        opts = ctx.get("mesh_opts")
        if opts:
            lines.append("")
            for key, label, _, _ in self.MESH_FIELDS:
                if key == "bl_thickness" and opts.get("layer_count", 0):
                    continue
                if key in opts:
                    if key == "layer_count":
                        value = f"{opts[key]:.12g}" if opts[key] else "авто"
                        lines.append(f"Заданное число рядов у стенки — {value}")
                    else:
                        lines.append(f"{label} — {opts[key]:.12g}")
            for key, label in (("wake_refine", "Сгущение по линиям следа"),
                               ("transition_refine", "Сгущение у точки перехода")):
                if key in opts:
                    value = "авто" if opts[key] is None else ("включено" if opts[key] else "выключено")
                    lines.append(f"{label} — {value}")
            if opts.get("corner_fan"):
                lines.append("Веер у выпуклых углов — включён")
            if opts.get("structured") and "structured_subdivisions" in opts:
                lines.append(f"Делений внешнего блока — {opts['structured_subdivisions']}")
        else:
            lines.extend(("", "Параметры построения в этом файле отсутствуют."))
        messagebox.showinfo(title, "\n".join(lines), parent=self)

    def _remember_result_edit(self):
        self._result_undo = ([copy.copy(p) for p in self.polars], self.fl_polar.get(), self.res_src.get())
        self.btn_undo_results.configure(state="normal")

    def _discard_result_undo(self):
        self._result_undo = None
        self.btn_undo_results.configure(state="disabled")

    def rename_result(self, from_field=False):
        if not self._edit_results_allowed():
            return
        p = self._result_for_edit(from_field)
        if p is None:
            messagebox.showinfo("Переименовать расчёт", "Выберите один расчёт в таблице или в списке поля течения.", parent=self)
            return
        name = simpledialog.askstring("Переименовать расчёт", "Новое название:", initialvalue=p.label, parent=self)
        if name is None:
            return
        if not name.strip():
            messagebox.showinfo("Название расчёта", "Название не должно быть пустым.", parent=self)
            return
        name = self._unique_result_name(name, exclude=p)
        if name == p.label:
            return
        self._remember_result_edit()
        old, field, residual = p.label, self.fl_polar.get(), self.res_src.get()
        p.label = name
        self._rebuild_results(name if field == old else field, name if residual == old else residual,
                              focus=p, keep_field=True)
        self.status.set(f"Расчёт переименован: {name}")
        self._autosave(allow_empty=True)

    def delete_selected_points(self):
        if not self._edit_results_allowed():
            return
        if self.nb.select() != str(self.t_table_frame):
            self.nb.select(self.t_table_frame)
            messagebox.showinfo("Удаление точек", "В таблице выделите строки с углами. Ctrl и Shift — несколько точек.", parent=self)
            return
        rows = self.__dict__.get("_point_rows", {})
        selected = {}
        for row in self.table.selection():
            if row in rows:
                p, k = rows[row]
                selected.setdefault(id(p), set()).add(k)
        if not selected:
            messagebox.showinfo("Удаление точек", "Выделите строки с углами, а не только название расчёта.\n"
                                "Ctrl и Shift — несколько точек.", parent=self)
            return
        summary = [f"{p.label}: α = {', '.join(f'{p.alpha[k]:g}°' for k in sorted(selected[id(p)]))}"
                   for p in self.polars if id(p) in selected]
        if not messagebox.askyesno("Удалить выбранные точки?", "\n".join(summary)
                                   + "\n\nТочки будут убраны вместе с их полями и невязками. Изменение можно отменить.", parent=self):
            return
        field, residual = self.fl_polar.get(), self.res_src.get()
        self._remember_result_edit()
        result = []
        for p in self.polars:
            indices = selected.get(id(p))
            if not indices:
                result.append(p)
                continue
            keep = [k for k in range(len(p.alpha)) if k not in indices]
            if keep:
                q = core.take_angles(p, keep)
                q.notes.append("Удалены вручную точки: α = " + ", ".join(f"{p.alpha[k]:g}°" for k in sorted(indices)) + ".")
                result.append(q)
        self.polars = result
        self._live = None
        self._rebuild_results(field, residual)
        self.status.set(f"Удалено точек: {sum(map(len, selected.values()))}. Изменение можно отменить.")
        self._autosave(allow_empty=True)

    def delete_selected_results(self):
        if not self._edit_results_allowed():
            return
        selected = self._selected_results() if self.nb.select() == str(self.t_table_frame) else []
        if not selected:
            p = self._result_for_edit()
            selected = [p] if p is not None else []
        if not selected:
            messagebox.showinfo("Удаление расчёта", "Выберите расчёт в таблице или в списке поля течения.", parent=self)
            return
        if not messagebox.askyesno("Удалить расчёт?", "\n".join(p.label for p in selected)
                                   + "\n\nБудут удалены все его точки и поля. Изменение можно отменить.", parent=self):
            return
        self._remember_result_edit()
        removed = {id(p) for p in selected}
        self.polars = [p for p in self.polars if id(p) not in removed]
        self._live = None
        self._rebuild_results(self.fl_polar.get(), self.res_src.get())
        self.status.set(f"Удалено расчётов: {len(selected)}. Изменение можно отменить.")
        self._autosave(allow_empty=True)

    def undo_result_edit(self):
        if not self._edit_results_allowed():
            return
        previous = getattr(self, "_result_undo", None)
        if previous is None:
            return
        self.polars, field, residual = previous
        self._result_undo = None
        self._live = None
        self.btn_undo_results.configure(state="disabled")
        self._rebuild_results(field, residual)
        self.status.set("Последнее изменение расчётов отменено.")
        self._autosave(allow_empty=True)

    def _table_polar(self):
        """Поляра, выбранная в таблице (строка-заголовок или любая её точка), иначе None."""
        sel = self.table.selection()
        if not sel:
            return None
        g = self.table.parent(sel[0]) or sel[0]
        return self.__dict__.get("_grp_polar", {}).get(g)

    def drop_bad_points(self):
        """Удалить из поляры несошедшиеся точки (в таблице — красные)."""
        if not self._edit_results_allowed():
            return
        p = self._table_polar()
        if p is None:
            cand = [q for q in self.polars if not np.all(q.ok)]
            if not cand:
                messagebox.showinfo("Несошедшиеся точки", "Несошедшихся точек нет.")
                return
            if len(cand) > 1:
                messagebox.showinfo("Несошедшиеся точки", "Выберите в таблице расчёт — строку с его названием "
                                    "или любую его точку.")
                return
            p = cand[0]
        bad = [f"{a:g}" for a, ok in zip(p.alpha, p.ok) if not ok]
        if not bad:
            messagebox.showinfo("Несошедшиеся точки", f"В расчёте «{p.label}» все точки сошлись.")
            return
        if not messagebox.askyesno("Удалить несошедшиеся точки",
                                   f"Расчёт «{p.label}»: удалить α = {', '.join(bad)}°?\n\n"
                                   "Они исчезнут из таблицы и графиков (их можно посчитать снова)."):
            return
        try:
            replacement = core.drop_unconverged(p)
        except ValueError as e:
            messagebox.showinfo("Несошедшиеся точки", str(e))
            return
        self._remember_result_edit()
        self._live = None
        self.replace_polar(p, replacement, preserve_undo=True)
        self._autosave()

    # ------------------------------------------------- сохранение расчётов (.a2d)
    AUTOSAVE = os.path.join(os.path.expanduser("~"), "aero2d_local_ilu_autosave.a2d")

    def _write_session(self, path, polars, done_msg):
        """Передать снимок в очередь одного фонового писателя."""
        snapshot = core._session_snapshot(polars, pack_states=False)
        lock = self.__dict__.setdefault("_save_queue_lock", threading.Lock())
        pending = self.__dict__.setdefault("_save_pending", {})
        key = os.path.abspath(path)

        def job():
            while True:
                with lock:
                    if not pending:
                        self.__dict__.pop("_save_writer")
                        return
                    target, data, message = pending.pop(next(iter(pending)))
                try:
                    core.save_session(None, target, snapshot=core._session_snapshot(data))
                    if message is not None:
                        self.q.put(("saved", message))
                except Exception as e:  # noqa: BLE001
                    self.q.put(("save_error", f"Не удалось сохранить расчёты в {target}: {e}"))

        with lock:
            # По каждому пути нужен только самый свежий ожидающий снимок.
            pending[key] = (key, snapshot, done_msg)
            if "_save_writer" not in self.__dict__:
                # Обычный выход дожидается уже заказанных записей.
                self._save_writer = threading.Thread(target=job, daemon=False)
                self._save_writer.start()

    def _autosave_snapshot(self, polars):
        """Сохранить текущий снимок без правки таблицы и строки прогресса."""
        self._write_session(self.AUTOSAVE, polars, None)

    def _autosave(self, allow_empty=False):
        """После каждого законченного расчёта — все расчёты сеанса в aero2d_autosave.a2d
        (в папке пользователя): если окно закрыть или программа упадёт, их можно открыть снова."""
        if self.polars or allow_empty:
            self._write_session(self.AUTOSAVE, list(self.polars),
                                f"Расчёты автоматически сохранены: {self.AUTOSAVE}")

    def save_session(self):
        if not self._session_polars():
            messagebox.showinfo("Нет данных", "Сначала выполните расчёт.")
            return
        path = filedialog.asksaveasfilename(defaultextension=core.SESSION_EXT, initialfile="расчёты.a2d",
                                            filetypes=[("Расчёты aero2d", "*.a2d")])
        if path:
            self.status.set("Сохраняю расчёты…")
            self._write_session(path, self._session_polars(), f"Расчёты сохранены: {path}")

    def open_session(self, path=None):
        if path is None:
            path = filedialog.askopenfilename(filetypes=[("Расчёты aero2d", "*.a2d"), ("Все файлы", "*.*")])
        if not path:
            return
        self.status.set(f"Открываю {path}…")

        def job():
            try:
                self.q.put(("loaded", core.load_session(path), path))
            except Exception as e:  # noqa: BLE001
                self.q.put(("load_error", f"Не удалось открыть {path}: {e}", traceback.format_exc()))
        threading.Thread(target=job, daemon=True).start()

    def open_autosave(self):
        if not os.path.exists(self.AUTOSAVE):
            messagebox.showinfo("Автосохранение", f"Автосохранения пока нет ({self.AUTOSAVE}). Оно появляется "
                                "после готового угла RANS или завершённого расчёта.")
            return
        self.open_session(self.AUTOSAVE)

    def clear(self):
        if self.__dict__.get("_rans_job_active") and not self._edit_results_allowed():
            return
        self.__dict__["_grp_polar"] = {}
        self._point_rows = {}
        self._result_undo = None
        self._live = None
        self.btn_undo_results.configure(state="disabled")
        self.polars.clear()
        self.table.delete(*self.table.get_children())
        self.notes.delete("1.0", "end")
        self._invalidate_field()
        self._refresh_result_selectors()
        self.replot()
        self.plot_res()

    # ------------------------------------------------------------- экспорт
    def save_csv(self):
        if not self.polars:
            messagebox.showinfo("Нет данных", "Сначала выполните расчёт.")
            return
        p = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV (Excel)", "*.csv")],
                                         initialfile="polar.csv")
        if p:
            core.save_csv(self.polars, p)
            self.status.set(f"Таблица сохранена: {p}")

    def save_field_png(self):
        if getattr(self, "_field_last", None) is None:
            messagebox.showinfo("Поле течения", "Сначала постройте поле течения.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", initialfile="поле_течения.png",
                                            filetypes=[("PNG", "*.png"), ("SVG (вектор)", "*.svg"),
                                                       ("PDF", "*.pdf")])
        if path:
            self.t_fl.fig.savefig(path, dpi=300, bbox_inches="tight")
            self.status.set(f"Картинка поля течения сохранена: {path}")

    def save_png(self):
        if not self.polars:
            messagebox.showinfo("Нет данных", "Сначала выполните расчёт.")
            return
        d = filedialog.askdirectory(title="Папка для графиков")
        if d:
            for name, t in [("profile", self.t_geo), ("cl_alpha", self.t_cl), ("cd", self.t_cd),
                            ("cm_alpha", self.t_cm), ("cp", self.t_cp), ("boundary_layer", self.t_bl),
                            ("flow_field", self.t_fl)]:
                t.fig.savefig(os.path.join(d, f"{name}.png"), dpi=150)
            self.status.set(f"Графики сохранены в {d}")


def main():
    from .wing_start import launch
    launch(App)


if __name__ == "__main__":
    main()

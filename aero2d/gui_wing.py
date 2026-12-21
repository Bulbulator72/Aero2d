"""Interactive half-wing workspace. Only the Tk thread touches widgets."""
import json
import shutil
from .gui_wing_quality import QualityPanel, LIMITS
from .wing_view import SYM,DOMAIN,TIP,cut_plane
import os
from pathlib import Path
from queue import Queue, Empty
import re
from threading import Thread, Event
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from . import wing_cases, wing_run
from .wing_history import Charts, draw_polar
from tkinter.scrolledtext import ScrolledText

import numpy as np
from . import wing_foam as foam
from .wing_layers import levels
from .wing_refine import matched_size
from .wing_view import View, Volume, MODEL, WALL, SLICE, TEXT, MUTED

LOCAL_KEYS = ("leading","trailing","tip","wake","length","width","match")
BASE, PANEL, FIELD, ACCENT = "#0b1725","#18293b","#23394e","#63d9c6"


def label(parent,text="",color=TEXT,size=10,bold=False,**kw):
    return tk.Label(parent,text=text,fg=color,bg=parent["bg"],anchor="w",justify="left",
                    font=("Segoe UI",size,"bold" if bold else "normal"),**kw)


def action(parent,text,command,primary=False):
    return tk.Button(parent,text=text,command=command,bg=ACCENT if primary else FIELD,
                     fg=BASE if primary else TEXT,activebackground="#84e6da",activeforeground=BASE,
                     disabledforeground="#708798",cursor="hand2", relief="flat",bd=0,padx=10,pady=6,
                     font=("Segoe UI",10,"bold" if primary else "normal"))


class WingWindow(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app)
        self.title("Aero2D   ·   3D — OpenFOAM (эксперимент)")
        self.geometry(f"{min(1400,self.winfo_screenwidth()-30)}x{min(870,self.winfo_screenheight()-90)}+10+15")
        self.minsize(920,620)
        self.configure(bg=BASE)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.on_close = None
        self.events = Queue()
        self.busy = False
        self.doc = self.shape = self.case = self.folder = None
        self.case_settings = Path(app.SETTINGS).with_name(".aero2d_wing_cases.json")
        self.case_root = wing_cases.load(self.case_settings)
        self.paired = False
        self.grid_kind = None
        self.grid_revision = 0
        self.stale = False
        self.ready = False
        self.values = {}
        self.conditions_error = ""
        self.buttons = []
        self.inputs = []
        self.progress = ttk.Progressbar(self,mode="indeterminate")
        self.progress.pack(side="bottom",fill="x")
        top = tk.Frame(self,bg=BASE,padx=15,pady=10)
        top.pack(fill="x")
        label(top,"Aero2D",ACCENT,15,True).pack(side="left")
        label(top,"   /   3D   Полукрыло",TEXT,13,True).pack(side="left")
        label(top,"    OpenFOAM v2312   ·   Эксперимент",MUTED).pack(side="left")
        action(top,"Закрыть 3D",self.close).pack(side="right")
        btn = action(top,"Открыть поле .foam…",self.choose_results)
        btn.pack(side="right",padx=8)
        self.buttons.append((btn,lambda:True,False))
        sidebar = tk.Frame(self,bg=PANEL,width=353)
        sidebar.pack(side="left",fill="y",padx=(12,0),pady=(0,10))
        sidebar.pack_propagate(False)
        tabs = tk.Frame(sidebar,bg=PANEL)
        tabs.pack(fill="x")
        self.solve_footer = tk.Frame(sidebar,bg=PANEL,padx=13,pady=6)
        viewport = tk.Frame(sidebar,bg=PANEL)
        viewport.pack(fill="both",expand=True)
        self.solve_viewport = viewport
        scroll = ttk.Scrollbar(viewport,orient="vertical")
        self.scroller = tk.Canvas(viewport,highlightthickness=0,bg=PANEL,width=320,
                                  yscrollcommand=scroll.set)
        scroll.configure(command=self.scroller.yview)
        scroll.pack(side="right",fill="y")
        self.scroller.pack(side="left",expand=True,fill="both")
        inside = tk.Frame(self.scroller,bg=PANEL)
        page = self.scroller.create_window((0,0),window=inside,anchor="nw")
        self.scroller.bind("<Configure>",lambda e:self.scroller.itemconfigure(page,width=e.width))
        inside.bind("<Configure>",lambda e:self.scroller.configure(scrollregion=(0,0,e.width,e.height)))
        def wheel(e):
            if str(e.widget).startswith(str(inside)) and not isinstance(e.widget,ttk.Combobox):
                self.scroller.yview_scroll(-1 if e.delta>0 or e.num==4 else 1,"units")
        for event in ("<MouseWheel>","<Button-4>","<Button-5>"):
            self.bind(event,wheel)
        self.tabs = []
        self.panels = []
        for i,name in enumerate(("Геометрия","Сетка","Расчёт","Невязки")):
            btn = action(tabs,name,lambda i=i:self.tab(i))
            btn.configure(padx=3)
            btn.pack(side="left",expand=True,fill="x")
            self.tabs.append(btn)
            self.panels.append(tk.Frame(inside,bg=PANEL,padx=13,pady=9))
        geo,grid,solver,history = self.panels

        def row(parent):
            line = tk.Frame(parent,bg=PANEL)
            line.pack(fill="x",pady=3)
            return line

        def button(line, text, callback, enabled=lambda: True, primary=False):
            widget = action(line,text,callback,primary)
            widget.pack(side="left",fill="x",expand=True,padx=1)
            self.buttons.append((widget,enabled,primary))

        def entry(parent, text, key, initial):
            line = row(parent)
            label(line,text).pack(side="left")
            var = self.values[key] = tk.StringVar(self, value=initial)
            field = tk.Entry(line,textvariable=var,width=9 if text else 25,bg=FIELD,fg=TEXT,
                             insertbackground=TEXT,relief="flat",font=("Segoe UI",11))
            field.pack(side="right",fill="x",expand=not text,ipady=3)
            self.inputs.append(field)
            return line

        def heading(parent,text):
            label(parent,text,ACCENT,11,True).pack(fill="x",pady=(9,4))

        def note(parent,text):
            item = label(parent,text,MUTED,9,wraplength=310)
            item.pack(fill="x",pady=3)
            return item

        heading(geo,"Геометрия полукрыла")
        button(row(geo),"Открыть STEP…",self.open_file,primary=True)
        example = Path(__file__).resolve().parents[1]/"benchmarks/openfoam_halfwing/wing_mm.step"
        if not example.exists():
            example = Path(__file__).resolve().parents[2]/"source/benchmarks/openfoam_halfwing/wing_mm.step"
        if example.exists():
            button(row(geo),"Загрузить пример полукрыла",lambda:self.load(example))
            taper = example.with_name("wing_swept.step")
            if taper.is_file():
                button(row(geo),"Пример · стреловидная трапеция",lambda:self.load(taper))
            twisted = example.with_name("wing_twisted.step")
            if twisted.is_file():
                button(row(geo),"Пример · трапеция с круткой",lambda:self.load(twisted))
            flap = example.with_name("wing_flap.step")
            if flap.is_file():
                button(row(geo),"Пример · крыло с закрылком",lambda:self.load(flap,paired=True))
            self.demo_file = example.parent/"result/fields40.zip"
            if self.demo_file.is_file():
                button(row(geo),"Посмотреть готовый расчёт 3D",lambda:self.show_results(self.demo_file))
        self.filename = note(geo,"X по хорде  ·  Y вверх  ·  Z по размаху\nКорень на Z = 0, крыло в +Z")
        line = row(geo)
        label(line,"Тело / оболочка").pack(side="left")
        self.body = ttk.Combobox(line,width=15,state="readonly")
        self.body.pack(side="right")
        self.body.bind("<<ComboboxSelected>>", lambda _: self.select())
        self.info = note(geo,"")
        heading(geo,"Проверка и ремонт")
        entry(geo,"Допуск сшивки, мм  (≤ 0,1)", "tol", ".01")
        line = row(geo)
        button(line,"Проверить",self.inspect,lambda:self.shape is not None)
        button(line,"Сшить",self.sew,lambda:self.shape is not None and not self.ready and not self.paired)
        line = row(geo)
        self.loop = ttk.Combobox(line,width=4,state="readonly")
        self.loop.pack(side="left",padx=(0,6))
        button(line,"Закрыть отверстие…",self.preview,lambda:self.loop.current()>=0)
        button(row(geo),"Экспорт копии STEP…",self.export,lambda:self.shape is not None and not self.paired)
        button(row(geo),"Перейти к сетке  →",lambda:self.tab(1),lambda:self.ready,True)
        button(row(grid),"Папка кейсов…",self.choose_root)
        self.root_label = note(grid,str(self.case_root or "Выберите папку при первом построении"))
        heading(grid,"Файлы сетки · Gmsh 2.2")
        line = row(grid)
        button(line,"Импорт…",self.import_grid)
        button(line,"Экспорт…",self.export_grid,lambda:self.folder is not None)
        button(line,"К генератору",self.invalidate,lambda:self.imported)
        self.imported = False
        self.source = note(grid,"Генератор Aero2D · 3D")
        self.generator = tk.Frame(grid,bg=PANEL)
        self.generator.pack(fill="x")
        heading(self.generator,"Сеткопостроитель")
        self.builder = ttk.Combobox(self.generator,state="readonly",
            values=("C-блок 3D","Gmsh · тетраэдры и призмы"))
        self.builder.pack(fill="x",pady=4)
        self.builder.current(0)
        self.builder.bind("<<ComboboxSelected>>",self.choose_builder)
        self.cb_panel = grid = tk.Frame(self.generator,bg=PANEL)
        grid.pack(fill="x")
        heading(grid,"C-блок 3D · эксперимент")
        entry(grid,"Интервалов по полуразмаху","span_count","24")
        entry(grid,"Рядов у крыла и торца","cb_rows","8")
        entry(grid,"Первый ряд, % хорды","cb_first","0.2")
        entry(grid,"Рост высоты ряда, раз","cb_growth","1.3")
        self.cb_info = note(grid,"")
        self.single_options = grid = tk.Frame(self.cb_panel,bg=PANEL)
        grid.pack(fill="x")
        self.cb_modes = ("Обычный шаг","Уменьшить вытянутость по Z","Укрупнять за законцовкой","Согласовать шаг по размаху","Разредить за торцом у задней кромки","Согласовать стык в сечении (E30)","E30 + согласовать торец")
        self.cb_choice = ttk.Combobox(grid,state="readonly",values=("Авто · по качеству сетки",*self.cb_modes))
        self.cb_choice.pack(fill="x",pady=4)
        self.cb_choice.current(0)
        entry(grid,"Шаг в следе, % корневой хорды (0 — выкл.)","cb_wake_size","0")
        entry(grid,"Полуширина следа, % хорды","cb_wake_width","6")
        entry(grid,"Длина следа, корневых хорд","cb_wake_length","1.25")
        note(grid,"Для одиночного C-блока: сгущает внешнюю сетку по +X. Для первого прогона попробуйте «Обычный шаг», 2,5%, полуширину 6% и длину 1,25 хорды.")
        self.cb_choice.bind("<<ComboboxSelected>>",self.mode_changed)
        self.applied_mode = "Авто"
        note(grid,"Авто проверяет зоны и при необходимости сравнивает две сетки. Ручной режим можно выбрать из списка. 12–40 интервалов. Первый шаг у профиля в % местной хорды, на торце — корневой.")
        for key in ("cb_rows","cb_first","cb_growth"):
            self.values[key].trace_add("write",self.update_cb)
        self.update_cb()
        button(row(grid),"C-блок из STEP…",lambda:self.demo_cblock(True),lambda:self.ready,True)
        note(grid,"Подобные профили с прямыми образующими. Корневая хорда вдоль X, размах вдоль +Z.")
        button(row(grid),"Пример NACA 0012 без STEP…",self.demo_cblock)
        note(grid,"Пример имеет хорду 1 м и полуразмах 2 м.")
        self.pair_options = grid = tk.Frame(self.cb_panel,bg=PANEL)
        entry(grid,"Шаг в щели, мм","gap_mm","3")
        note(grid,"Только wing_flap.step · 15°. Шаг в щели 1–12 мм. Первый ряд задан от хорды 1 м для обоих тел. Боковой слой ограничен 21 мм. Для сравнения задайте 32 интервала.")
        button(row(grid),"Построить крыло + закрылок",lambda:self.demo_cblock(True),lambda:self.ready and self.paired,True)
        self.grid_inputs = len(self.inputs)
        self.gmsh_panel = grid = tk.Frame(self.generator,bg=PANEL)
        heading(grid,"Gmsh из STEP · размеры ячеек")
        entry(grid,"У поверхности, м","near","0.06")
        entry(grid,"Вдали от крыла, м","far","1")
        entry(grid,"Переход, × дальний шаг","transition","3")
        heading(grid,"Призматический слой")
        entry(grid,"Число рядов  (0 — отключить)","layers","10")
        entry(grid,"Первый ряд, мм","first","0.8")
        entry(grid,"Рост ряда, раз","growth","1.2")
        self.thickness = note(grid,"")
        self.local_panel = grid = row(self.gmsh_panel)
        heading(grid,"Локальное сгущение")
        line = row(grid)
        button(line,"Сгустить",lambda:self.refinement(True),lambda:not self.imported)
        button(line,"Сбросить",lambda:self.refinement(False),lambda:not self.imported)
        note(grid,"Делители без единиц. При 2 шаг вдвое меньше, при 1 без сгущения.")
        entry(grid,"Передняя кромка, раз","leading","1")
        entry(grid,"Задняя кромка, раз","trailing","1")
        entry(grid,"Законцовка, раз","tip","1")
        entry(grid,"Шаг в следе, м  (0 — выкл.)","wake","0")
        entry(grid,"Длина следа, м","length","1")
        entry(grid,"Полуширина следа, м","width","0.06")
        self.values["match"] = tk.StringVar(self,value="0")
        check = tk.Checkbutton(grid,text="Согласовать шаг с призмами",variable=self.values["match"],
                              anchor="w",bg=PANEL,fg=TEXT,selectcolor=FIELD,activebackground=PANEL,
                              activeforeground=ACCENT,highlightthickness=0,font=("Segoe UI",10))
        check.pack(fill="x")
        self.inputs.append(check)
        self.targets = note(grid,"")
        self.update_layer()
        grid = self.gmsh_panel
        self.domain_panel = grid = row(grid)
        heading(grid,"Цилиндр · ось Z")
        entry(grid,"Радиус, м","margin","5")
        entry(grid,"За законцовкой, м","downstream","4")
        note(grid,"Основание — плоскость симметрии Z = 0. Высота равна полуразмаху плюс отступ.")
        self.grid_inputs = self.inputs[self.grid_inputs:]
        self.defaults = {k:v.get() for k,v in self.values.items() if k!="tol"}
        button(row(grid),"Параметры по умолчанию",self.reset_grid,lambda:not self.imported)
        button(row(grid),"Построить сетку…",self.build,lambda:self.ready and not self.imported,True)
        grid = self.generator.master
        heading(grid,"Качество сетки")
        self.map_panel = tk.Frame(grid,bg=PANEL)
        self.map_on = tk.BooleanVar(self)
        self.map_button = tk.Checkbutton(self.map_panel,text="Ячейки с малым определителем OpenFOAM",
            variable=self.map_on,command=self.toggle_map,anchor="w",bg=PANEL,fg=TEXT,
            selectcolor=FIELD,activebackground=PANEL,activeforeground=ACCENT,
            wraplength=286,justify="left",font=("Segoe UI",10))
        self.map_button.pack(fill="x")
        self.map_info = note(self.map_panel,"")
        self.quality = note(grid,"После построения здесь появятся показатели Gmsh и проверки OpenFOAM.")
        line = row(grid)
        button(line,"К слою",self.focus_layer,lambda:self.view.mesh is not None and len(self.view.mesh.heights)>0)
        button(line,"Худшая ячейка",self.worst,lambda:self.view.mesh is not None)
        button(row(grid),"Проверка и расчёт  →",lambda:self.tab(2),lambda:self.folder is not None)
        self.solve_btn = action(self.solve_footer,"Рассчитать",self.solve,True)
        self.solve_btn.pack(fill="x")
        self.solve_hint = label(self.solve_footer,"",MUTED,9,wraplength=310)
        self.choice_fields = []
        self.choice_keys = {
            "algorithm": {"SIMPLE":"SIMPLE","SIMPLEC":"SIMPLEC"},
            "model": {"k–ω SST":"kOmegaSST","Spalart–Allmaras (SA)":"SpalartAllmaras"},
            "initialization": {"Равномерное набегание":"uniform","Потенциальное поле":"potential"}
        }
        def choice(title,key):
            line = row(solver)
            label(line,title).pack(fill="x",pady=(0,3))
            choices = self.choice_keys[key]
            self.values[key] = tk.StringVar(self,value=next(iter(choices)))
            box = ttk.Combobox(line,textvariable=self.values[key],values=tuple(choices),state="readonly")
            box.pack(fill="x")
            self.choice_fields.append(box)

        heading(solver,"Настройки решателя")
        choice("Режим расчёта (без псевдошага)","algorithm")
        choice("Модель турбулентности","model")
        choice("Начальное поле","initialization")
        note(solver,"Начальное поле используется для первого угла и для независимых стартов.")
        heading(solver,"Несжимаемый поток · simpleFoam")
        entry(solver,"Число Рейнольдса Re","re","1e6")
        entry(solver,"Число Маха M (0–0,3)","mach","0")
        entry(solver,"Скорость звука, м/с","sound","340")
        entry(solver,"Опорная хорда, м","chord","1")
        entry(solver,"Площадь полукрыла, м²","area","2")
        self.flow_hint = note(solver,"")
        note(solver,"M задаёт скорость, сжимаемость не учитывается. При M = 0 используется 1 м/с. Вязкость ν = U∞·c/Re.")
        heading(solver,"Турбулентность на входе")
        self.inlet_settings = tk.Frame(solver,bg=PANEL)
        self.inlet_settings.pack(fill="x")
        self.sst_inlet = tk.Frame(self.inlet_settings,bg=PANEL)
        self.sa_inlet = tk.Frame(self.inlet_settings,bg=PANEL)
        entry(self.sst_inlet,"Интенсивность Tu, %","tu","0.1")
        entry(self.sst_inlet,"Отношение μt/μ","ratio","0.1")
        entry(self.sa_inlet,"Отношение ν̃/ν","sa_ratio","3")
        heading(solver,"Углы атаки")
        def option(key,text):
            self.values[key] = tk.StringVar(self,value="0")
            box = tk.Checkbutton(solver,text=text,variable=self.values[key],anchor="w",
                                 bg=PANEL,fg=TEXT,selectcolor=FIELD,activebackground=PANEL,
                                 activeforeground=ACCENT,highlightthickness=0,font=("Segoe UI",10))
            box.pack(fill="x")
            self.inputs.append(box)
        option("warm","Старт от предыдущего угла")
        entry(solver,"Начальный угол, °","angle","4")
        entry(solver,"Конечный, ° (пусто — один)","end","")
        entry(solver,"Шаг угла, °","step","1")
        entry(solver,"Итераций на угол","steps","40")
        entry(solver,"Запись поля каждые N шагов","interval","10")
        note(solver,"N делит число итераций. 0 — только в конце. Хранятся три последние записи.")
        entry(solver,"Процессы MPI (1, 2, 4, 8, 16)","processes","1")
        note(solver,"При MPI общее поле собирается при остановке и в конце угла. Для Windows нужен Microsoft MPI.")
        heading(solver,"Сходимость")
        option("auto","Автостоп по невязкам и силам")
        entry(solver,"Порог невязок модели","threshold","1e-4")
        entry(solver,"Итераций подряд","hold","20")
        entry(solver,"Размах Cl, абсолютный","cl_range","0.001")
        entry(solver,"Размах Cd, абсолютный","cd_range","0.0001")
        note(solver,"Всё окно должно удовлетворять порогу. Размах — максимум минус минимум за это окно.")
        self.controls = wing_run.Controls()
        self.polar_rows = []
        self.showing_polar = False
        line = row(history)
        action(line,"Невязки",lambda:self.plot(False)).pack(side="left",expand=True,fill="x")
        action(line,"Поляры",lambda:self.plot(True)).pack(side="left",expand=True,fill="x")
        heading(history,"Ход расчёта · simpleFoam")
        self.monitor = note(history,"Сначала запустите расчёт.")
        note(history,"Для давления показана первая коррекция на каждой итерации. По оси X — номер итерации.")
        self.stop_series = Event()
        self.live_window = None
        self.latest = None
        self.open_live = action(row(history),"Показать обновляемое поле",self.open_snapshot)
        self.open_live.pack(fill="x")
        self.open_live.configure(state="disabled")
        line = row(history)
        self.pause_btn = action(line,"Пауза",self.pause)
        self.stop_btn = action(line,"Остановить",self.stop_now)
        for control in (self.pause_btn,self.stop_btn):
            control.pack(side="left",expand=True,fill="x")
            control.configure(state="disabled")
        self.end_series = action(row(history),"Завершить после угла",self.stop_series.set)
        self.end_series.pack(fill="x")
        self.end_series.configure(state="disabled")
        heading(history,"Итоги по углам")
        self.summary = ScrolledText(history,height=14,width=26,state="disabled",bg=BASE,fg=TEXT,
                                    font=("Consolas",10),relief="flat")
        self.summary.pack(fill="x")
        note(history,"Результаты записываются в polar.csv. Выполнение заданного числа итераций не гарантирует сходимости.")
        heading(solver,"OpenFOAM v2312")
        path = os.getenv("WING_FOAM","")
        if os.name == "nt" and not path:
            try:
                path = json.loads(Path(app.SETTINGS).with_name("openfoam_windows.json").read_text(encoding="utf-8"))["mingw"]
            except (OSError,ValueError,KeyError):
                pass
        note(solver,"OpenFOAM-MSYS2.bat" if os.name=="nt" else "Путь к etc/bashrc или поиск в системе")
        entry(solver,"","profile",path)
        line = row(solver)
        button(line,"Обзор…",self.profile)
        button(line,"Проверить сетку",self.check_mesh,lambda:self.folder is not None and not (self.folder/"log.simpleFoam").exists())
        self.check_text = note(solver,"Сначала постройте сетку.")
        button(row(solver),"Досчитать из wing.foam…",self.restart)
        self.result = label(solver,"",ACCENT,12,True,wraplength=310)
        self.result.pack(fill="x",pady=8)
        self.tab(0)
        main = tk.Frame(self,bg=BASE)
        main.pack(fill="both",expand=True,padx=12,pady=(0,10))
        bar = tk.Frame(main,bg=PANEL,padx=6,pady=6)
        bar.pack(fill="x")
        self.modes = {}
        for mode in (MODEL,WALL,SYM,SLICE,TIP,DOMAIN):
            btn = action(bar,"Торец · 50 % X" if mode==TIP else mode,lambda mode=mode:self.switch(mode))
            btn.pack(side="left",padx=2)
            self.modes[mode]=btn
        action(bar,"Вписать",lambda:self.view.fit()).pack(side="right",padx=2)
        self.domain = action(bar,"Вся область",lambda:self.view.fit(True))
        self.domain.pack(side="right",padx=2)
        self.table = QualityPanel(main,self.metric_changed,self.worst)
        self.strip = tk.Frame(main,bg=PANEL,padx=10)
        label(self.strip,"Z, % полуразмаха").pack(side="left")
        # Scale commands may arrive after an idle callback on Windows. A variable
        # trace is synchronous so a rounded slider value cannot replace an exact cut.
        self.station = tk.DoubleVar(self,50)
        self.slider = tk.Scale(self.strip,orient="horizontal",variable=self.station,bg=PANEL,fg=TEXT,
                               troughcolor=FIELD,highlightthickness=0,from_=.1,to=99.9,resolution=.1)
        action(self.strip,"К следу",self.focus_wake).pack(side="right",padx=4)
        self.slider.pack(side="left",fill="x",expand=True)
        self.station.trace_add("write",lambda *_: self.slide(self.station.get()))
        self.log = ScrolledText(main,width=50,height=9,wrap="word",state="disabled",
                                bg="#0f1b28",fg=TEXT,relief="flat",font=("Consolas",10))
        bottom = tk.Frame(main,bg=PANEL,padx=8,pady=5)
        bottom.pack(side="bottom",fill="x")
        action(bottom,"Журнал",self.toggle_log).pack(side="right")
        self.status = label(bottom,"Готово к открытию STEP",ACCENT)
        self.status.pack(fill="x",expand=True,side="left")
        self.tip = label(main,"",MUTED,9)
        self.tip.pack(side="bottom",fill="x",pady=5)
        self.view = View(main)
        self.view.pack(fill="both",expand=True)
        self.polar_plot = tk.Canvas(main,highlightthickness=0,bg="#101e2d")
        self.polar_plot.bind("<Configure>",lambda _:draw_polar(self.polar_plot,self.polar_rows))
        self.charts = Charts(main)
        self.mesh_bar = bar
        for key in ("span_count","cb_rows","cb_first","cb_growth","gap_mm","cb_wake_size","cb_wake_width","cb_wake_length"):
            self.values[key].trace_add("write",self.cb_changed)
        self.last_cb_mode = self.cb_choice.current()
        for key in ("far","margin","downstream","transition","layers","first","growth","near",*LOCAL_KEYS):
            self.values[key].trace_add("write",self.gmsh_changed)
        for key in ("layers","first","growth","near",*LOCAL_KEYS):
            self.values[key].trace_add("write",self.update_layer)
        self.values["profile"].trace_add("write",self.reset_check)
        for key in ("angle","end","step","chord","area",*wing_run.Conditions.__annotations__):
            self.values[key].trace_add("write",self.conditions_changed)
        self.conditions_changed()
        self.switch(MODEL)
        self.refresh()
        self.poll_id = self.after(80,self.poll)

    def close(self):
        if self.busy:
            self.write("Дождитесь окончания операции")
            return
        self.destroy()
        if self.on_close:
            self.on_close()

    def tab(self,i):
        if hasattr(self,"table"):
            if i==3:
                self.mesh_bar.pack_forget()
                self.strip.pack_forget()
                self.tip.configure(text="Итерации simpleFoam   ·   Cl и Cd для текущего угла   ·   логарифмическая шкала невязок")
                self.plot(self.showing_polar)
            else:
                self.polar_plot.place_forget()
                self.charts.place_forget()
                if not self.mesh_bar.winfo_manager():
                    self.mesh_bar.pack(before=self.view,fill="x")
                    self.switch(self.view.mode)
            if i==1 and self.view.mesh is not None:
                self.table.pack(before=self.view,fill="x",pady=3)
            else:
                self.table.pack_forget()
        if i==2:
            self.solve_footer.pack(side="bottom",fill="x",before=self.solve_viewport)
        else:
            self.solve_footer.pack_forget()
        self.scroller.yview_moveto(0)
        for j,(btn,panel) in enumerate(zip(self.tabs,self.panels)):
            btn.configure(bg=ACCENT if i==j else FIELD,fg=BASE if i==j else TEXT)
            if i==j:
                panel.pack(fill="both",expand=True)
            else:
                panel.pack_forget()

    def destroy(self):
        if hasattr(self,"poll_id"):
            self.after_cancel(self.poll_id)
        super().destroy()

    def toggle_log(self):
        if self.log.winfo_manager():
            self.log.pack_forget()
        else:
            self.log.pack(side="bottom",fill="x",before=self.tip)
            self.log.see("end")

    def reset_check(self,*_):
        self.case = None
        self.result.configure(text="")
        if self.folder:
            self.quality.configure(text=self.metrics+"\nТребуется проверка OpenFOAM")
        self.check_text.configure(text="Проверьте сетку в OpenFOAM." if self.folder else
                                  "Параметры изменились, перестройте сетку" if self.stale else "Сначала постройте сетку.")
        self.refresh()

    def layer_args(self):
        count = self.number("layers")
        if not count:
            return dict(layers=0)
        return dict(layers=count, first=self.number("first")/1000, growth=self.number("growth"))

    def refinement(self,on):
        try:
            near = self.number("near")
        except ValueError:
            self.write("Введите шаг у поверхности")
            return
        preset = (1.8,1.5,1.3,near,1,.06,1) if on else (1,1,1,0,1,.06,0)
        for key,value in zip(LOCAL_KEYS,preset):
            self.values[key].set(str(value))

    def update_layer(self,*_):
        try:
            args = self.layer_args()
            if not args["layers"]:
                self.thickness.configure(text="Только тетраэдры",fg=MUTED)
            else:
                h = levels(args["layers"],args["first"],args["growth"])
                self.thickness.configure(text=f"Толщина {1000*h[-1]:.4g} мм  ·  последний ряд {1000*np.diff(h,prepend=0)[-1]:.4g} мм",fg=ACCENT)
        except ValueError:
            self.thickness.configure(text="Рядов 0–80, высота > 0, рост 1–1,5",fg="#ffb28e")
            self.targets.configure(text="")
            return
        try:
            near = self.number("near")
            if args["layers"] and self.number("match"):
                near = matched_size(near,h)
            steps = [near*1000/self.number(key) for key in LOCAL_KEYS[:3]]
            self.targets.configure(text=f"Базовый шаг {near*1000:.4g} мм\nКромки и законцовка, мм   " +
                                   "  /  ".join(f"{n:.3g}" for n in steps))
        except (ValueError,ZeroDivisionError):
            self.targets.configure(text="Проверьте шаг и коэффициенты")

    def reset_grid(self):
        for key,value in self.defaults.items():
            self.values[key].set(value)

    def choose_root(self):
        self.invalidate()
        return self.case_directory(choose=True)

    def case_directory(self,choose=False):
        root = None if choose else self.case_root
        while True:
            if not root:
                root = filedialog.askdirectory(parent=self,mustexist=True,
                    title="Папка кейсов OpenFOAM · латиница без пробелов")
                if not root:
                    self.write("Папка не выбрана. Для расчёта постройте сетку.")
                    return None
            try:
                root = wing_cases.validate(root)
                if root!=self.case_root:
                    wing_cases.save(self.case_settings,root)
            except (OSError,ValueError,RuntimeError) as exc:
                reason = "Папка не найдена" if isinstance(exc,FileNotFoundError) else (
                    "Нет доступа для записи" if isinstance(exc,PermissionError) else str(exc))
                if not messagebox.askretrycancel("Папка кейсов",
                        f"{root}\n{reason}\nВыбрать другую папку?",parent=self):
                    return None
                root = None
                continue
            self.case_root = root
            self.root_label.configure(text=str(root))
            return root

    def import_grid(self):
        source = filedialog.askopenfilename(parent=self,title="Aero2D 3D · Gmsh ASCII 2.2 · метры",filetypes=[("Gmsh","*.msh")])
        if source:
            self.mesh(source=Path(source))

    def export_grid(self):
        path = filedialog.asksaveasfilename(parent=self,defaultextension=".msh",filetypes=[("Gmsh ASCII 2.2","*.msh")])
        if path:
            source = self.folder/"air.msh"
            self.run(lambda:shutil.copyfile(source,path),lambda p:self.write("Сетка сохранена · "+str(p)))

    def metric_changed(self,key):
        mesh = self.view.mesh
        if mesh is None or key==mesh.metric:
            return
        mesh.select_metric(key)
        if self.view.mode!=SYM:
            self.view.fit()
        else:
            self.view.schedule()
        self.view.cut = []
        if self.view.mode==SLICE:
            self.view.slice_at(self.view.z)
        elif self.view.mode==TIP:
            self.switch(TIP)
        elif self.view.mode==MODEL:
            self.switch(WALL)

    def choose_builder(self,*_):
        panel, other = ((self.cb_panel,self.gmsh_panel) if self.builder.current()==0
                        else (self.gmsh_panel,self.cb_panel))
        if not panel.winfo_manager():
            other.pack_forget()
            panel.pack(fill="x")
            self.invalidate(changed=self.grid_kind is not None)

    def mode_changed(self,*_):
        mode = self.cb_choice.current()
        if mode!=self.last_cb_mode:
            self.last_cb_mode = mode
            self.cb_changed()

    def cb_changed(self,*_):
        if self.grid_kind=="cblock":
            self.invalidate(changed=True)

    def gmsh_changed(self,*_):
        if self.grid_kind=="gmsh":
            self.invalidate(changed=True)

    def invalidate(self,*,changed=False):
        self.clear_map()
        self.map_panel.pack_forget()
        self.grid_revision += 1
        self.stale = changed
        if self.imported or (self.grid_kind=="cblock" and self.folder is not None):
            self.view.set_model(self.previous_model)
        self.grid_kind = None
        if self.imported:
            self.generator.pack(after=self.source,fill="x")
            self.imported = False
        self.source.configure(text="Генератор Aero2D · 3D")
        self.table.load(None)
        self.folder = None
        self.view.mesh = None
        self.view.marker = None
        self.view.cut = []
        self.quality.configure(text="Сетка не построена или параметры изменились.")
        self.switch(MODEL)
        self.reset_check()
        if changed:
            text = "Параметры изменились, перестройте сетку"
            self.quality.configure(text=text)
            self.source.configure(text=text)
            self.write(text)

    def switch(self,mode):
        if self.view.mode==TIP and mode!=TIP:
            self.view.cut = []
        if mode==SLICE:
            self.strip.pack(before=self.view,fill="x")
            if not self.view.cut:
                self.station.set(50)
            self.tip.configure(text="Перетаскивание — сдвиг   ·   Колесо — масштаб   ·   Цвет по выбранной строке таблицы")
        else:
            self.strip.pack_forget()
            self.tip.configure(text="ЛКМ — вращение   ·   ПКМ — сдвиг   ·   Колесо — масштаб   ·   Двойной щелчок — вписать")
        if mode==SYM:
            self.tip.configure(text="Плоскость симметрии Z = 0 м   ·   Сдвиг мышью   ·   Колесо — масштаб")
        if mode==DOMAIN:
            self.tip.configure(text="Внешняя сетка   ·   Бирюзовый — симметрия   ·   Жёлтый — крыло")
        self.view.show(mode)
        if mode==TIP:
            mesh = self.view.mesh
            self.view.cut = cut_plane(mesh.grid,mesh.mid_x,along_x=True)
            self.view.anchor = np.array([mesh.mid_x,mesh.mid_y,mesh.span])
            self.view.zoom = 5.
            self.tip.configure(text=f"Разрез Y–Z при X = {mesh.mid_x:.4g} м · 50 % проекции концевой хорды · по горизонтали Z")
        self.domain.configure(state="normal" if mode in (SLICE,SYM,TIP) else "disabled")
        for key,btn in self.modes.items():
            btn.configure(bg=FIELD if key!=mode else "#265366",fg=TEXT if key!=mode else ACCENT,
                          state="normal" if key==MODEL or (self.view.mesh is not None and (key!=TIP or self.view.mesh.swept)) else "disabled")

    def slide(self,value):
        if self.view.mesh is not None and self.strip.winfo_manager():
            if self.view.marker is not None or self.view.anchor is not None:
                self.view.fit()
            self.view.slice_at(float(value)*self.view.mesh.span/100)

    def focus_wake(self):
        mesh = self.view.mesh
        if not 0 < self.view.z < mesh.span:
            self.station.set(50)
        xy = mesh.wall_cut(self.view.z)
        if xy is None:
            self.write("Нет крыла в сечении. Измените Z.")
            return
        x = xy[:,0].max()
        chord = np.ptp(xy[:,0])
        y = xy[xy[:,0]>=x-.002*chord,1]
        length = self.number("length")/chord if self.grid_kind=="gmsh" and self.number("wake") else 1.
        cb_wake = (self.grid_kind=="cblock" and not self.paired and self.number("cb_wake_size")>0)
        if cb_wake:
            root = mesh.wall_cut(1.e-6*mesh.span)
            length = self.number("cb_wake_length")*(np.ptp(root[:,0]) if root is not None else chord)/chord
        self.view.fit()
        self.view.anchor = np.array([x+(.5*length-.1)*chord,(y.min()+y.max())/2,self.view.z])
        self.view.zoom = 1/(length+.4)
        if self.grid_kind!="gmsh":
            self.write("Сечение следа за крылом" if cb_wake else "Сечение за крылом")
            return
        self.write("След вдоль +X   ·   "+("заданный шаг "+self.values["wake"].get()+" м" if self.number("wake") else "сгущение отключено"))

    def focus_layer(self):
        self.switch(SLICE)
        mesh = self.view.mesh
        if not 0 < self.view.z < mesh.span:
            self.station.set(50)
        focus = mesh.layer_focus(self.view.z)
        if focus is None:
            self.write("В этом сечении нет верхней поверхности. Измените Z.")
            return
        self.view.fit()
        self.view.anchor = focus
        self.view.zoom = np.clip(np.ptp(mesh.wall[:,:,0])/(5*mesh.heights[-1]),1,2000)
        self.write(f"Рядов призм   {len(mesh.heights)}   ·   SICN у вытянутых ячеек ниже")

    def worst(self):
        self.switch(SLICE)
        mesh = self.view.mesh
        values = mesh.metrics[mesh.metric]
        i = values.argmin() if LIMITS[mesh.metric][0]>=0 else values.argmax()
        mesh.worst,mesh.worst_prism = mesh.centers[i],i>=len(mesh.cells) and not mesh.swept
        p = mesh.worst
        self.slider.configure(to=max(float(self.slider["to"]),100*p[2]/mesh.span+.1))
        self.slider.set(100*p[2]/mesh.span)
        self.focus_worst(mesh)

    def focus_worst(self,mesh):
        if self.view.mesh is mesh and self.view.mode==SLICE:
            self.view.slice_at(mesh.worst[2])
            self.view.fit()
            self.view.marker = mesh.worst
            self.view.zoom = 25. if mesh.worst_prism else 5.
            self.write(f"Худшая   ·   {mesh.metric} {mesh.metrics[mesh.metric].min() if LIMITS[mesh.metric][0]>=0 else mesh.metrics[mesh.metric].max():.4g}   ·   XYZ " +
                       "  ".join(f"{n:.5g}" for n in mesh.worst))

    def clear_map(self):
        self.map_on.set(False)
        self.map_info.configure(text="")
        self.view.set_foam_mask(None)

    def toggle_map(self):
        if not self.map_on.get():
            self.clear_map()
            return
        from . import wing_determinants as det
        folder,mesh = self.folder,self.view.mesh
        profile = self.values["profile"].get()
        self.map_info.configure(text="Сопоставление ячеек OpenFOAM…")
        def read():
            try:
                return det.load(folder,mesh,profile,self.report)
            except Exception as exc:
                return str(exc) or type(exc).__name__

        def show(result):
            if self.folder!=folder or self.view.mesh is not mesh:
                return
            if isinstance(result,str):
                self.clear_map()
                self.map_info.configure(text="Карта недоступна · "+result,fg="#ffb28e")
                self.write("Карта OpenFOAM · "+result)
                return
            mask,marked,total = result
            def fraction(n,d):
                return f"{n:,} / {d:,}  ({100*n/d:.2f} %)".replace(","," ") if d else "нет ячеек"
            lines = [self.applied_mode,"Всего   "+fraction(marked.sum(),total.sum())]
            for zone,m,t in zip(det.ZONES,marked,total):
                lines.append(zone+"   "+fraction(m.sum(),t.sum()))
                for name,n,d in zip(("Гекс.","Призмы"),m,t):
                    lines.append("    "+name+"   "+fraction(n,d))
            self.map_info.configure(text="\n".join(lines),fg=TEXT)
            self.view.set_foam_mask(mask)
            if self.view.mode==MODEL:
                self.switch(DOMAIN)
            self.write("OpenFOAM · "+lines[1]+" · красным отмечены ячейки underdeterminedCells")
            self.after_idle(lambda:self.scroller.yview_moveto(
                self.map_panel.winfo_y()/max(1,self.map_panel.master.winfo_height())))
        self.run(read,show)

    def refresh(self):
        self.map_button.configure(state="disabled" if self.busy else "normal")
        for widget, enabled, primary in self.buttons:
            on = not self.busy and enabled()
            widget.configure(state="normal" if on else "disabled",bg=ACCENT if primary and on else FIELD)
        for field in self.inputs:
            field.configure(state="disabled" if self.busy or (self.imported and field in self.grid_inputs) else "normal")
        self.builder.configure(state="disabled" if self.busy else "readonly")
        self.cb_choice.configure(state="disabled" if self.busy else "readonly")
        for combo in (self.body,self.loop,*self.choice_fields):
            combo.configure(state="disabled" if self.busy else "readonly")
        self.update_solve_footer()

    def update_solve_footer(self):
        if self.busy:
            why = "Дождитесь завершения текущей операции."
        elif self.folder is None:
            why = ("Параметры сетки изменились. Перестройте её." if self.stale else
                   "Сначала постройте или импортируйте сетку.")
        elif self.case != self.folder:
            why = "В разделе OpenFOAM нажмите «Проверить сетку»."
        else:
            why = self.conditions_error
        self.solve_btn.configure(state="disabled" if why else "normal",bg=FIELD if why else ACCENT)
        if why:
            self.solve_hint.configure(text=why)
            self.solve_hint.pack(fill="x",pady=(4,0))
        else:
            self.solve_hint.pack_forget()

    def write(self,text):
        self.status.configure(text=str(text).split("\n")[0][:85],
                              fg="#ff9d8e" if str(text).startswith("Ошибка") else ACCENT)
        if str(text).startswith("Ошибка") and not self.log.winfo_manager():
            self.toggle_log()
        self.log.configure(state="normal")
        self.log.insert("end",str(text)+"\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def run(self,work,done):
        if self.busy:
            return
        self.busy = True
        self.progress.start()
        self.refresh()

        def worker():
            try:
                value = work()
            except Exception as exc:
                self.events.put((self.write, f"Ошибка · {exc}"))
            else:
                self.events.put((done,value))
        Thread(target=worker,daemon=True).start()

    def report(self,text):
        self.events.put((None,text))

    def poll(self):
        try:
            while True:
                callback,value = self.events.get_nowait()
                if callback=="iteration":
                    angle,row = value
                    if row["Time"]==1:
                        self.charts.rows.clear()
                    self.charts.rows.append(row)
                    self.charts.schedule()
                    self.monitor.configure(text=f"α = {angle:g}°   ·   {row['Time']} / {self.active_steps} итераций")
                    continue
                if callback=="snapshot":
                    angle,row,data = value
                    if row:
                        self.polar_rows.append(dict(row,α=angle))
                        if self.showing_polar:
                            draw_polar(self.polar_plot,self.polar_rows)
                        mark = {"stopped":"×","converged":"●","limit":"○"}[row["status"]]
                        self.summary.configure(state="normal")
                        self.summary.insert("end",f"{mark}{angle:5g} {row['Cl']:10.5f} {row['Cd']:10.6f}\n")
                        for part,forces in row.get("components",{}).items():
                            self.summary.insert("end",f" {part:5} {forces['Cl']:10.5f} {forces['Cd']:10.6f}\n")
                        self.summary.see("end")
                        self.summary.configure(state="disabled")
                    if data is not None:
                        self.latest = data
                        self.open_live.configure(state="normal")
                        if self.live_window is not None and self.live_window.winfo_exists():
                            self.live_window.update_fields(data)
                    continue
                if callback is None:
                    self.write(value)
                    continue
                self.busy = False
                if callback==self.write and self.end_series["state"]=="normal":
                    self.monitor.configure(text="Расчёт прерван. См. журнал.")
                for control in (self.end_series,self.stop_btn,self.pause_btn):
                    control.configure(state="disabled")
                self.progress.stop()
                try:
                    callback(value)
                finally:
                    self.refresh()
        except Empty:
            pass
        finally:
            self.poll_id = self.after(100,self.poll)

    def profile(self):
        name = filedialog.askopenfilename(parent=self)
        if name:
            self.values["profile"].set(name)

    def open_file(self):
        path = filedialog.askopenfilename(parent=self,filetypes=[("STEP","*.step *.stp *.STEP *.STP")])
        if path:
            self.load(path)

    def load(self,path,paired=False):
        self.paired = False
        self.invalidate()
        self.view.set_model(None)
        self.info.configure(text="")
        self.filename.configure(text=Path(path).name)
        self.doc = self.shape = None
        self.ready = False
        self.invalidate()
        for combo in (self.body,self.loop):
            combo.set("")
            combo.configure(values=())

        def read():
            try:
                from . import wing_cad
            except ImportError as exc:
                raise ValueError(f"{exc} · Установите cadquery-ocp через pip install .[wing3d]") from exc
            return wing_cad, wing_cad.load(path)

        def show(result):
            self.cad,self.doc = result
            count = len(self.doc.bodies)
            self.write(f"{path} · {self.doc.unit} · тел и оболочек {count}")
            self.filename.configure(text=f"{self.doc.source.name} · {self.doc.unit} · тел / оболочек {count}")
            self.body.configure(values=[*range(1,count+1)]+(["1 + 2 · вместе"] if count==2 else []))
            if paired and count==2:
                self.refinement(False)
                for key,value in dict(near=".02",far="1",transition="3",layers="6",first="0.6",
                                      growth="1.2",margin="5",downstream="4",chord="1",area="2").items():
                    self.values[key].set(value)
            self.body.current(2 if paired and count==2 else 0)
            self.select()
        self.run(read,show)

    def select(self):
        self.paired = self.body.current()==len(self.doc.bodies)
        if self.paired:
            self.local_panel.pack_forget()
        elif not self.local_panel.winfo_manager():
            self.local_panel.pack(fill="x",pady=3,before=self.domain_panel)
        mode = self.builder.current()
        label = "C-блок: крыло + закрылок" if self.paired else "C-блок 3D"
        self.builder.configure(values=(label,"Gmsh · тетраэдры и призмы"))
        self.builder.current(1 if self.paired else mode)
        self.single_options.pack_forget()
        self.pair_options.pack_forget()
        (self.pair_options if self.paired else self.single_options).pack(fill="x")
        self.choose_builder()
        if self.paired:
            self.shape = tuple(self.doc.bodies)
        else:
            self.shape = self.doc.bodies[self.body.current()]
        self.inspect()

    def inspect(self):
        self.invalidate()
        self.ready = False
        self.view.set_model(None)
        self.loop.set("")
        self.loop.configure(values=())
        self.invalidate()
        if self.paired:
            def inspect_pair():
                data = [self.cad.diagnose(body) for body in self.shape]
                text = "Два тела · Gmsh или опытный C-блок с раздельными силами. Проверьте площадь и хорду.\n"
                text += "\n".join(f"{i+1} · {d[0]}" for i,d in enumerate(data))
                return text,0,all(d[2] for d in data),np.vstack([self.cad.surface(b) for b in self.shape])
            self.run(inspect_pair,self.inspected)
        else:
            self.run(lambda: (*self.cad.diagnose(self.shape), self.cad.surface(self.shape)), self.inspected)

    def inspected(self,result):
        text,count,self.ready,triangles = result
        self.view.set_model(triangles)
        self.view.closed = self.ready
        self.info.configure(text=text)
        self.write(f"Элемент {self.body.get()} · {text}")
        self.loop.configure(values=list(range(1,count+1)))
        if count:
            self.loop.current(0)

    def number(self,key):
        return float(self.values[key].get().replace(",","."))

    def sew(self,hole=None):
        try:
            tol = self.number("tol")/1000
        except ValueError:
            self.write("Введите допуск в мм")
            return

        def done(shape):
            self.shape = shape
            self.write(f"После сшивки с допуском {1000*tol:g} мм" +
                       ("" if hole is None else f" и заплатки №{hole+1}"))
            self.inspect()
        self.run(lambda: self.cad.sew(self.shape,tol,hole),done)

    def preview(self):
        index = self.loop.current()

        def show(result):
            pts,area,box = result
            win = tk.Toplevel(self)
            win.title(f"Заплатка №{index+1} · проекция в плоскости отверстия")
            win.transient(self)
            win.grab_set()
            canvas = tk.Canvas(win,width=410,height=270,bg="#172436")
            canvas.pack()
            x,y = zip(*pts)
            scale = min(380/max(1e-12,max(x)-min(x)),240/max(1e-12,max(y)-min(y)))
            canvas.create_polygon([(15+(u-min(x))*scale,255-(v-min(y))*scale) for u,v in pts],
                                  fill="#278c85",outline="white")
            ttk.Label(win,text=f"S = {area:.6g} м² · XYZ от {box[:3]} до {box[3:]} м",wraplength=390).pack()
            ttk.Button(win,text="Применить",command=lambda: (win.destroy(),self.sew(index))).pack(side="left")
            ttk.Button(win,text="Отмена",command=win.destroy).pack(side="right")
        self.run(lambda: self.cad.preview(self.shape,index),show)

    def export(self):
        name = filedialog.asksaveasfilename(parent=self,defaultextension=".step",confirmoverwrite=False)
        if name:
            self.run(lambda: self.cad.export(self.shape,name,self.doc.source),lambda _: self.write(name))

    def cb_settings(self):
        from .wing_cblock import wall_levels
        rows = int(self.values["cb_rows"].get())
        first = self.number("cb_first")/100
        growth = self.number("cb_growth")
        h = wall_levels(rows,first,growth)
        return dict(rows=rows,first=first,growth=growth),h

    def update_cb(self,*_):
        try:
            settings,h = self.cb_settings()
            self.cb_info.configure(text=f"На торце в % хорды · слой {100*h[-1]:.3g} · последний ряд {100*(h[-1]-h[-2]):.3g}",fg=ACCENT)
        except ValueError as exc:
            self.cb_info.configure(text=str(exc) if str(exc).startswith("C-блок") else "Введите числа, количество рядов — целое",fg="#ffb28e")

    def demo_cblock(self,from_step=False):
        if self.paired and (not from_step or self.builder.current()!=0):
            self.write("Выберите C-блок для двух тел")
            return
        self.invalidate()
        try:
            count = int(self.values["span_count"].get())
            if not 12<=count<=40:
                raise ValueError
        except ValueError:
            self.write("Ошибка · введите целое число интервалов по полуразмаху от 12 до 40")
            return
        try:
            settings,h = self.cb_settings()
        except ValueError:
            self.write("Ошибка · "+self.cb_info.cget("text"))
            return
        pair_source = self.doc.source if self.paired else None
        if pair_source:
            try:
                gap = self.number("gap_mm")/1000
                if not .001<=gap<=.012:
                    raise ValueError
            except ValueError:
                self.write("Ошибка · введите шаг в щели от 1 до 12 мм")
                return
        else:
            from .wing_cblock import wake_options
            try:
                size,width,length=wake_options(self.number("cb_wake_size")/100,
                    self.number("cb_wake_width")/100,self.number("cb_wake_length"))
            except ValueError as exc:
                self.write("Ошибка · "+str(exc))
                return
            settings.update(wake_size=size,wake_width=width,wake_length=length)
        root = self.case_directory()
        if not root:
            return
        shape = self.shape if from_step else None
        name = self.doc.source.name if from_step else "NACA 0012"
        self.grid_kind = "cblock"
        revision = self.grid_revision
        mode = self.cb_choice.current()-1
        def build_demo():
            if pair_source:
                from . import wing_flap
                case = wing_flap.demo(root,pair_source,count,gap,**settings)
                info = f"Крыло + закрылок 15° · шаг в щели {1000*gap:g} мм"
                return case,Volume(case/"preview.npz"),(None,None,1.,2.,1.,0.),info
            from .wing_cblock import demo
            geometry = self.cad.planform_section(shape) if from_step else None
            from . import wing_auto
            if mode<0:
                case,mesh,chosen,info = wing_auto.build(root,count,geometry,settings,self.report)
                return case,mesh,geometry,"Авто · "+self.cb_modes[chosen]+"\n"+info
            case = demo(root,count,geometry,**settings,**wing_auto.settings(mode))
            return case, Volume(case/"preview.npz"), geometry, self.cb_modes[mode]

        def ready(result):
            if revision!=self.grid_revision:
                return
            from .wing_cblock import reference_lengths
            case,mesh,geometry,mode_name = result
            self.applied_mode = mode_name.splitlines()[0]
            chord,span,ratio,shift = geometry[2:6] if from_step else (1.,2.,1.,0.)
            angle = geometry[6] if from_step and len(geometry)>6 else 0.
            mac,area = reference_lengths(chord,span,ratio,angle)
            self.values["chord"].set(f"{mac:.9g}")
            self.values["area"].set(f"{area:.9g}")
            self.grid_ready((case,mesh),Path(name))
            wake_text = (f"След · шаг {100*settings['wake_size']:g}% · длина {settings['wake_length']:g}c\n"
                         if settings.get("wake_size") else "")
            self.source.configure(text=f"C-блок · {name} · {count} интервалов\n"
                                  f"{mode_name}\n{wake_text}"
                                  f"Хорды {chord:.4g} / {chord*ratio:.4g} м · сдвиг {shift:.4g} м\n"
                                  f"Поворот торца от X к Y {np.degrees(angle):+.2f}°\n"
                                  f"Рядов {len(h)} · первый у корня {1000*h[0]*chord:.4g} мм\n"
                                  f"Слой на торце {1000*h[-1]*chord:.4g} мм · рост {settings['growth']:g}\n"
                                  f"САХ {mac:.4g} м · площадь {area:.4g} м²")
            self.switch(SYM)
            edge = mesh.wall.reshape(-1,3)
            edge = edge[edge[:,2]==0]
            edge = edge[edge[:,0]>=edge[:,0].max()-chord*1e-6]
            self.view.anchor = np.array([edge[:,0].max(),edge[:,1].mean(),0.])
            self.view.zoom = 3.
        self.run(build_demo,ready)

    def build(self):
        self.mesh()

    def mesh(self,root=None,source=None):
        self.invalidate()
        if root is None:
            root = self.case_directory()
            if not root:
                return
        revision = self.grid_revision
        if source is not None:
            def read():
                case = foam.import_mesh(source,root,self.report)
                return case, Volume(case/"preview.npz")
            self.run(read,lambda result:self.grid_ready(result,source) if revision==self.grid_revision else None)
            return
        self.grid_kind = "gmsh"
        if self.paired:
            self.source.configure(text="Крыло + закрылок · общий патч wing. Силы по обоим телам.")
        try:
            layers = self.layer_args()
            if not self.paired:
                layers.update({key:self.number(key) for key in LOCAL_KEYS})
            sizes = [self.number(k) for k in ("near","far","margin","downstream","transition")]
        except ValueError:
            self.write("Ошибка · введите числовые параметры сетки")
            return

        def generate():
            case = foam.generate(self.shape,root,*sizes,report=self.report,cylinder=True,**layers)
            return case, Volume(case/"preview.npz")

        self.run(generate,lambda result:self.grid_ready(result) if revision==self.grid_revision else None)

    def grid_ready(self,result,source=None):
        if source is not None:
            self.previous_model = self.view.model
            if self.grid_kind!="cblock":
                self.grid_kind = "import"
                self.imported = True
                self.generator.pack_forget()
                self.source.configure(text="Импорт · "+source.name)
            self.view.set_model(result[1].wall)
        self.table.load(result[1])
        self.folder, self.view.mesh = result
        if self.grid_kind=="cblock":
            self.map_panel.pack(before=self.quality,fill="x")
        mesh = self.view.mesh
        self.slider.configure(to=round(100*mesh.points[:,2].max()/mesh.span,1)-.1)
        n = len(mesh.cells)
        lines = [f"Ячеек {len(mesh.q):,}   ·   узлов {len(mesh.points):,}",
                 f"Тетраэдров {n:,}   ·   SICN мин. {mesh.q[:n].min():.3g}"]
        if mesh.swept:
            lines[1] = f"Гексаэдров {n:,}   ·   призм {len(mesh.prisms):,}"
            lines.append("Слои следуют за сечениями крыла. Экспорт для Gmsh, без обратного импорта в Aero2D.")
        elif len(mesh.prisms):
            lines += [f"Стык Vmax/Vmin   медиана {np.median(mesh.jump):.3g}   макс. {mesh.jump.max():.3g}",
                      f"Призм {len(mesh.prisms):,}   ·   SICN мин. {mesh.q[n:].min():.3g}",
                      f"Первый ряд по нормали, мм\nмин. {mesh.first.min()*1000:.3g}   ·   медиана {np.median(mesh.first)*1000:.3g}   ·   макс. {mesh.first.max()*1000:.3g}"]
        lines += [f"Мин. объём   {mesh.volumes.min():.4g} м³"]
        self.metrics = "\n".join(lines).replace(",", " ")
        self.quality.configure(text=self.metrics)
        self.write("Кейс · "+str(self.folder))
        self.write(self.metrics)
        self.switch(WALL)
        self.tab(1)
        self.check_mesh()


    def check_mesh(self):
        if self.folder is None or self.busy:
            return
        revision = self.grid_revision
        profile = self.values["profile"].get()
        folder = self.folder
        self.reset_check()
        self.clear_map()
        self.check_text.configure(text="Проверка OpenFOAM…")
        self.quality.configure(text=self.metrics+"\nПроверка OpenFOAM…")
        def verify():
            try:
                foam.convert(folder,profile,self.report)
                return True, (folder/"log.checkMesh").read_text(errors="replace")
            except Exception as exc:
                return False,str(exc)

        def finish(result):
            if revision!=self.grid_revision or folder!=self.folder or profile!=self.values["profile"].get():
                return
            passed,log = result
            if passed:
                def metric(pattern):
                    m = re.search(pattern,log)
                    return f"{float(m[1]):.3g}" if m else "—"
                summary = ("checkMesh   ✓   1 область воздуха\nНеортогональность, макс.   "
                           +metric(r"non-orthogonality Max:\s+([0-9.eE+-]+)")+"°\nПерекос, макс.   "
                           +metric(r"Max skewness = ([0-9.eE+-]+)"))
                details = folder/"log.checkMesh.full"
                if details.exists():
                    extra = details.read_text(errors="replace")
                    summary += f"\nМин. вес интерполяции   {foam.interpolation_weight(extra):.4g}"
                    bad = foam.small_determinants(extra)
                    if bad:
                        summary += f"\n⚠ Малый детерминант   {bad} ячеек"
                        self.write(f"Расширенная проверка · {bad} ячеек с детерминантом ниже 0,001. См. {details}")
                self.case = folder
                self.write(log[-950:])
                self.write("Базовый checkMesh пройден   ·   "+("Есть замечания" if "⚠" in summary else "Расчёт доступен"))
            else:
                summary = "Нет допуска checkMesh. См. журнал.\n"+log.splitlines()[0][:130]
                self.write("Ошибка · "+log)
            self.quality.configure(text=self.metrics+"\n"+summary)
            self.check_text.configure(text=summary)
            if self.panels[1].winfo_manager():
                self.after_idle(lambda:self.scroller.yview_moveto(1))
        self.run(verify,finish)

    def choose_results(self):
        path = filedialog.askopenfilename(parent=self,title="Открыть результат Aero2D",
                                           filetypes=[("OpenFOAM","*.foam")])
        if path:
            self.show_results(Path(path))

    def show_results(self,path):
        self.write(f"Чтение полей · {path.name}")
        def read():
            from .wing_results import Results
            if path==getattr(self,"demo_file",None):
                from tempfile import TemporaryDirectory
                from zipfile import ZipFile
                with TemporaryDirectory() as work, ZipFile(path) as archive:
                    archive.extractall(work)
                    return Results(Path(work)/"halfwing/wing.foam")
            return Results(path)
        def display(data):
            from .gui_wing_results import ResultsWindow
            ResultsWindow(self,data)
            self.write(f"Поле течения · {data.name} · шаг {data.step:g}" +
                       (" · нет поля yPlus" if data.yplus is None else ""))
        self.run(read,display)

    def conditions(self):
        choices = {k:choices[self.values[k].get()] for k,choices in self.choice_keys.items()}
        options = {}
        for key in wing_run.Conditions.__annotations__:
            if key in choices:
                options[key] = choices[key]
            elif choices["model"]=="SpalartAllmaras" and key in ("tu","ratio"):
                options[key] = getattr(wing_run.Conditions,key)
            elif choices["model"]!="SpalartAllmaras" and key=="sa_ratio":
                options[key] = wing_run.Conditions.sa_ratio
            else:
                options[key] = self.number(key)
        for key in ("processes","hold"):
            if not options[key].is_integer():
                raise ValueError("Количество процессов и длина окна должны быть целыми")
            options[key] = int(options[key])
        for key in ("auto","warm"):
            options[key] = bool(options[key])
        settings = wing_run.Conditions(**options)
        chord,area = self.number("chord"),self.number("area")
        settings.flow(chord)
        if not 0 < area < np.inf:
            raise ValueError("Площадь полукрыла должна быть положительной")
        start = self.number("angle")
        points = wing_run.angles(start,self.number("end"),self.number("step")) if self.values["end"].get().strip() else wing_run.angles(start,start,1)
        return settings,chord,area,points

    def conditions_changed(self,*_):
        self.result.configure(text="")
        sa = self.choice_keys["model"][self.values["model"].get()]=="SpalartAllmaras"
        shown,hidden = (self.sa_inlet,self.sst_inlet) if sa else (self.sst_inlet,self.sa_inlet)
        hidden.pack_forget()
        shown.pack(fill="x")
        self.conditions_error = ""
        try:
            settings,chord,area,points = self.conditions()
            u,nu,*_ = settings.flow(chord)
            self.flow_hint.configure(text=f"U∞ = {u:.5g} м/с   ·   ν = {nu:.5g} м²/с   ·   углов {len(points)}",fg=ACCENT)
        except (ValueError,OverflowError) as exc:
            self.conditions_error = str(exc)
            self.flow_hint.configure(text=self.conditions_error,fg="#ffb28e")
        self.update_solve_footer()

    def open_snapshot(self):
        if self.latest is None:
            self.monitor.configure(text="Ожидание первой записи полей U и p.")
            return
        if self.live_window is not None and self.live_window.winfo_exists():
            self.live_window.lift()
            return
        from .gui_wing_results import ResultsWindow
        self.live_window = ResultsWindow(self,self.latest)

    def plot(self,polar):
        self.showing_polar = polar
        self.charts.place_forget()
        self.polar_plot.place_forget()
        chart = self.polar_plot if polar else self.charts
        chart.place(in_=self.view,relwidth=1,relheight=1)
        chart.tk.call("raise",chart._w)
        if polar:
            self.tip.configure(text="Поляры текущей серии   ·   α в градусах")
            draw_polar(chart,self.polar_rows)
        else:
            self.tip.configure(text="Итерации simpleFoam   ·   Cl и Cd для текущего угла   ·   логарифмическая шкала невязок")
            chart.schedule()

    def pause(self):
        if self.controls.pause.is_set():
            self.controls.pause.clear()
            self.pause_btn.configure(text="Пауза")
        else:
            self.controls.pause.set()
            self.pause_btn.configure(text="Продолжить")
            self.write("Пауза запрошена. Дождитесь записи полей.")

    def stop_now(self):
        self.controls.stop.set()
        self.pause_btn.configure(state="disabled")
        self.stop_btn.configure(state="disabled")
        self.write("Остановка запрошена. Дождитесь записи полей.")

    def restart(self):
        from dataclasses import replace
        from tkinter import simpledialog
        path = filedialog.askopenfilename(parent=self,title="Точка серии Aero2D",filetypes=[("OpenFOAM","wing.foam")])
        if not path:
            return
        try:
            seed,angle,chord,area,settings = wing_run.saved_point(Path(path))
            n = simpledialog.askinteger("Продолжение",f"α = {angle:g}° · Re = {settings.re:g} · шаг {seed.name}\n"
                    f"{settings.algorithm} · {settings.model}\n"
                    "Новая серия с полями и условиями этой точки.\nСколько ещё итераций?",parent=self,minvalue=1,maxvalue=1000000)
            if not n:
                return
            ranks = self.number("processes")
            if not ranks.is_integer():
                raise ValueError("Укажите целое число процессов")
            settings = replace(settings,steps=n,processes=int(ranks),
                               interval=settings.interval if n%(settings.interval or n)==0 else 0)
            settings.flow(chord)
            self.start_series(seed.parent,settings,chord,area,[angle],seed)
        except ValueError as exc:
            self.write("Ошибка · "+str(exc))

    def solve(self):
        if self.busy or self.case is None or self.case!=self.folder:
            return
        try:
            settings,chord,area,points = self.conditions()
        except (ValueError,OverflowError) as exc:
            self.write(f"Ошибка · {exc}")
            return
        self.start_series(self.case,settings,chord,area,points)

    def start_series(self,case,settings,chord,area,points,initial=None):
        profile = self.values["profile"].get()
        self.active_steps = int(settings.steps)
        self.polar_rows.clear()
        self.showing_polar = False
        self.controls = wing_run.Controls()
        self.pause_btn.configure(state="normal",text="Пауза")
        self.stop_btn.configure(state="normal")
        self.latest = self.live_window = None
        self.open_live.configure(state="disabled")
        self.stop_series.clear()
        self.end_series.configure(state="normal")
        self.charts.rows.clear()
        self.monitor.configure(text="Подготовка расчёта…")
        self.result.configure(text="")
        self.summary.configure(state="normal")
        self.summary.delete("1.0","end")
        self.summary.insert("end","  α, °         Cl         Cd\n")
        self.summary.configure(state="disabled")
        self.tab(3)

        def snapshot(case,t,angle,row):
            try:
                from .wing_results import Results
                data = Results(case/"wing.foam",at=None if row else t)
            except Exception as exc:
                self.report(f"Поле шага {t} недоступно · {exc}")
                data = None
            self.events.put(("snapshot",(angle,row,data)))

        def done(rows):
            angle,row,last = rows[-1]
            self.result.configure(text=f"α = {angle:g}° · Cl = {row['Cl']:.6g}   Cd = {row['Cd']:.6g}" +
                                       ("\n"+row["yPlus"] if "yPlus" in row else ""))
            state = {"converged":"Критерий выполнен","limit":"Лимит итераций","stopped":"Остановлено"}[row["status"]]
            self.monitor.configure(text=f"Точек {len(rows)} из {len(points)} · α = {angle:g}° · {row['Time']:g} итераций. {state}")
            self.write(f"Результаты · {last.parent/'polar.csv'}")
            if self.latest is not None and self.latest.name==last.name and self.latest.step==row["Time"]:
                self.open_snapshot()
        def update(angle,row):
            self.events.put(("iteration",(angle,row)))
        self.run(lambda: wing_run.polar(case,profile,points,chord,area,settings,self.report,
                                        update,snapshot,self.stop_series,self.controls,initial),done)

"""One-angle OpenFOAM job dialog. Does not modify the saved Aero2D result."""
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from uuid import uuid4
import os
import json
import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog

from .openfoam_bridge import copy_prepared_case, make_case, mingw_bash, run_case, validate_cfl, validate_max_delta_t, automatic_cfl_plan, MPI_LAYOUTS, validate_processes
from .openfoam_monitor import LogResiduals, ResidualPlot
from .openfoam_stop import validate_stop
from .openfoam_turbulence import MODELS, SA_MODELS, DEFAULT_MODEL, read_model, fields_for, validate_inlet
from .openfoam_resume import copy_resume_case, inspect_resume


def sources(app):
    return [p for p in app.polars if p.method == "rans" and (p.field_ctx or {}).get("mesh") is not None]


def available_meshes(app, include_current=False):
    choices = []
    if include_current:
        imported = app.__dict__.get("_fluent_import")
        current = app.__dict__.get("_mesh")
        diag = app.__dict__.get("_preview_diagnostics")
        if imported:
            mesh, _, chord, name = imported
            label = "Импорт Fluent: " + name
        elif (current and diag and current[1] is diag[0]
              and not app.__dict__.get("_mesh_preview_request")
              and not app.__dict__.get("_mesh_rejection")
              and current[0] == app._current_mesh_signature()):
            mesh, chord, _ = diag
            label = "Текущая сетка (вкладка «Сетка»)"
        else:
            mesh = None
        if mesh is not None:
            try:
                mach, alpha, re = app._openfoam_conditions()
            except ValueError as exc:
                app._input_error(exc)
                return None
            choices.append((None, label, mesh, chord, re, mach, alpha, {}))
    for p in sources(app):
        ctx = p.field_ctx
        alpha = min(p.alpha, key=abs) if len(p.alpha) else 0.
        choices.append((p, p.label, ctx["mesh"], ctx.get("chord", p.chord_ref),
                        ctx.get("re", p.re), ctx.get("mach", p.mach),
                        alpha, ctx.get("sst_inlet") or {}))
    return choices


def open_dialog(app, *, prefer_current=False):
    if getattr(app,"_foam_window",None) is not None and app._foam_window.winfo_exists():
        app._foam_window.deiconify()
        app._foam_window.lift()
        return
    choices = available_meshes(app, include_current=prefer_current or app.method.get() == "openfoam")
    title = "OpenFOAM: один угол"
    if choices is None:
        return
    win = app._foam_window = tk.Toplevel(app)
    win.title(title)
    win.transient(app)
    fr = ttk.Frame(win,padding=10); fr.pack(fill="both", expand=True); fr.columnconfigure(1,weight=1)
    ttk.Label(fr,text="Несжимаемый RANS (M ≤ 0,3): SIMPLE, SIMPLEC или псевдошаг.\n"
              "Параметры старого решателя и его поле не используются.",
              justify="left").grid(row=0,column=0,columnspan=2,sticky="w",pady=(0,8))
    ttk.Label(fr,text="Источник сетки").grid(row=1,column=0,sticky="w")
    psel=ttk.Combobox(fr,state="readonly",width=53,values=[f"{i+1}. {x[1]}" for i,x in enumerate(choices)])
    psel.grid(row=1,column=1,sticky="ew")
    if choices:
        psel.current(len(choices)-1)
    else:
        psel.set("Нет сетки. Можно открыть готовую папку или тест.")
        psel.state(["disabled"])
    initial=app._result_for_edit()
    if choices and choices[0][0] is None:
        psel.current(0)
    else:
        for i,choice in enumerate(choices):
            if choice[0] is initial:
                psel.current(i)
                break
    def entry(r,label,value):
        ttk.Label(fr,text=label).grid(row=r,column=0,sticky="w",padx=(0,5),pady=3)
        var=tk.StringVar(win,value=str(value))
        ttk.Entry(fr,textvariable=var).grid(row=r,column=1,sticky="ew")
        return var
    alpha=entry(2,"Угол атаки, °",0)
    it=entry(3,"Лимит итераций",600)
    saved_label="SST по умолчанию / как в готовом проекте"
    model_names={saved_label:None,**{v[0]:k for k,v in MODELS.items()}}
    model_choice=tk.StringVar(win,value=saved_label)
    ttk.Label(fr,text="Модель турбулентности").grid(row=4,column=0,sticky="w")
    ttk.Combobox(fr,textvariable=model_choice,values=tuple(model_names),state="readonly",width=40).grid(row=4,column=1,sticky="ew")
    tu=entry(5,"Tu, %",0.1)
    tu_entry=fr.grid_slaves(row=5,column=1)[0]
    ratio=tk.StringVar(win,value="0.1")
    sa_ratio=tk.StringVar(win,value="3")
    ratio_label=tk.StringVar(win,value="μt/μ набегающего потока")
    ttk.Label(fr,textvariable=ratio_label).grid(row=6,column=0,sticky="w")
    ratio_entry=ttk.Entry(fr,textvariable=ratio)
    ratio_entry.grid(row=6,column=1,sticky="ew")
    def update_model(*_):
        sa=model_names[model_choice.get()] in SA_MODELS
        tu_entry.state(["disabled"] if sa else ["!disabled"])
        ratio_entry.configure(textvariable=sa_ratio if sa else ratio)
        ratio_label.set("ν̃/ν набегающего потока (SA)" if sa else "μt/μ набегающего потока")
    model_choice.trace_add("write",update_model)
    update_model()

    def inlet_for(model):
        def n(var):
            return float(var.get().strip().replace(",","."))
        try:
            values=(.1,.1,n(sa_ratio)) if model in SA_MODELS else (n(tu),n(ratio),3.)
        except ValueError:
            raise ValueError("Проверьте входные параметры выбранной модели.") from None
        validate_inlet(model,*values)
        return dict(zip(("tu","ratio","sa_ratio"),values))
    presets = {
        "Обычный": "standard",
        "Устойчивый старт": "stable_start",
        "2-й порядок + устойчивая релаксация": "second_order_stable_relax",
        "Как в готовом проекте": None,
    }
    numerics = tk.StringVar(win, value="Обычный")
    ttk.Label(fr, text="Схема и релаксация").grid(row=7, column=0, sticky="w", pady=(6, 2))
    ttk.Combobox(fr, textvariable=numerics, values=list(presets), state="readonly",
                 width=39).grid(row=7, column=1, sticky="ew", pady=(6, 2))
    ttk.Label(fr, text="Устойчивый старт — 1-й порядок для скорости до конца прогона. "
              "Режим «2-й порядок» оставляет ту же релаксацию. "
              "Готовый проект меняется только в копии.", wraplength=620,
              justify="left").grid(row=8, column=0, columnspan=2, sticky="w", pady=(0, 5))
    initial_modes = {
        "По умолчанию / как в проекте": None,
        "Равномерное поле": "uniform",
        "Плавное гашение у стенок": "wall_taper",
    }
    init = tk.StringVar(win, value=next(iter(initial_modes)))
    ttk.Label(fr, text="Начальное поле скорости").grid(row=9, column=0, sticky="w", pady=(2, 5))
    ttk.Combobox(fr, textvariable=init, values=list(initial_modes), state="readonly",
                 width=39).grid(row=9, column=1, sticky="ew", pady=(2, 5))
    simple_mode, simplec_mode, cfl_mode, fixed_mode = (
        "SIMPLE (без псевдошага)", "SIMPLEC (без псевдошага)", "Локальный шаг по CFL", "Фиксированный Δτ")
    mode = tk.StringVar(win, value=simple_mode)
    mode_box = ttk.Combobox(fr, textvariable=mode, values=(simple_mode,simplec_mode,cfl_mode,fixed_mode),
                            state="readonly", width=28)
    mode_box.grid(row=10,column=0,sticky="w",pady=(4,2))
    cfl_input = tk.StringVar(win, value="1")
    cfl_box = ttk.Frame(fr)
    cfl_box.grid(row=10,column=1,sticky="w")
    ttk.Label(cfl_box,text="CFL макс.").pack(side="left",padx=(0,6))
    cfl_entry = ttk.Entry(cfl_box, textvariable=cfl_input, width=12)
    cfl_entry.pack(side="left")
    delta_cap = tk.StringVar(win, value="0.1")
    fixed_value = tk.StringVar(win, value="1e-5")
    delta_label = tk.StringVar(win,value="Δτ макс. (предел локального шага)")
    ttk.Label(fr,textvariable=delta_label).grid(row=11,column=0,sticky="w")
    delta_entry = ttk.Entry(fr,textvariable=delta_cap,width=12)
    delta_entry.grid(row=11,column=1,sticky="w")
    def selected_cfl():
        if mode.get()!=cfl_mode:
            return None
        try:
            value = float(cfl_input.get().strip().replace(",", "."))
        except ValueError:
            raise ValueError("Введите число CFL, например 1.") from None
        return validate_cfl(value)
    def selected_delta_cap(cfl, fixed):
        if cfl is None and not fixed:
            return None
        try:
            value = float((fixed_value if fixed else delta_cap).get().strip().replace(",", "."))
        except ValueError:
            raise ValueError("Введите Δτ, например 1e-5.") from None
        return validate_max_delta_t(value)

    auto = tk.BooleanVar(win,value=False)
    auto_limit = tk.StringVar(win,value="3")
    auto_factor = tk.StringVar(win,value="1.25")
    auto_every = tk.StringVar(win,value="25")
    auto_widgets = []
    auto_params = ttk.Frame(fr)
    auto_params.grid(row=13,column=0,columnspan=2,sticky="w")
    for label,var in (("CFL наиб.",auto_limit),("рост ×",auto_factor),("каждые, итер.",auto_every)):
        ttk.Label(auto_params,text=label).pack(side="left",padx=(0,4))
        ent=ttk.Entry(auto_params,textvariable=var,width=7)
        ent.pack(side="left",padx=(0,10))
        auto_widgets.append(ent)
    def sync_mode(*_):
        fixed = mode.get()==fixed_mode
        if mode.get()!=cfl_mode:
            auto.set(False)
        cfl_entry.state(["!disabled"] if mode.get()==cfl_mode else ["disabled"])
        delta_entry.config(textvariable=fixed_value if fixed else delta_cap)
        delta_entry.state(["disabled"] if mode.get() in (simple_mode,simplec_mode) else ["!disabled"])
        delta_label.set("Δτ (в долях c/U∞)" if fixed else "Δτ макс. (предел локального шага)")
        auto_button.state(["disabled"] if fixed or mode.get()==simplec_mode else ["!disabled"])
        for e in auto_widgets:
            e.state(["!disabled"] if auto.get() and not fixed else ["disabled"])
    def auto_state():
        if auto.get() and mode.get()==simple_mode:
            mode.set(cfl_mode)
        sync_mode()
    auto_button = ttk.Checkbutton(fr,text="Авто-CFL: плавный рост по итерациям",variable=auto,command=auto_state)
    auto_button.grid(row=12,column=0,columnspan=2,sticky="w",pady=(4,0))
    mode.trace_add("write",sync_mode)
    sync_mode()

    def selected_auto(cfl, iterations):
        if not auto.get():
            return None
        if cfl is None:
            raise ValueError("Для авто-CFL включите «Локальный псевдошаг».")
        try:
            settings=dict(initial=cfl,limit=float(auto_limit.get().replace(",",".")),
                          factor=float(auto_factor.get().replace(",",".")),every=int(auto_every.get()))
        except ValueError:
            raise ValueError("Проверьте максимум, рост и интервал авто-CFL.") from None
        automatic_cfl_plan(iterations=iterations,**settings)
        return settings

    stop_enabled=tk.BooleanVar(win,value=False)
    stop_value=tk.StringVar(win,value="1e-4")
    stop_hold=tk.StringVar(win,value="100")
    force_enabled=tk.BooleanVar(win,value=False)
    cl_range=tk.StringVar(win,value="1e-3")
    cd_range=tk.StringVar(win,value="1e-4")
    stop_panel=ttk.Frame(fr)
    stop_panel.grid(row=14,column=0,columnspan=2,sticky="w",pady=(3,2))
    stop_box=ttk.Frame(stop_panel)
    stop_box.pack(anchor="w")
    def stop_state():
        for field in (stop_entry,hold_entry):
            field.state(["!disabled"] if stop_enabled.get() else ["disabled"])
        force_btn.state(["!disabled"] if stop_enabled.get() else ["disabled"])
        for field in (cl_entry,cd_entry):
            field.state(["!disabled"] if stop_enabled.get() and force_enabled.get() else ["disabled"])
    ttk.Checkbutton(stop_box,text="Остановка по невязкам ≤",variable=stop_enabled,
                    command=stop_state).pack(side="left")
    stop_entry=ttk.Entry(stop_box,textvariable=stop_value,width=8)
    stop_entry.pack(side="left",padx=4)
    ttk.Label(stop_box,text="итераций подряд").pack(side="left")
    hold_entry=ttk.Entry(stop_box,textvariable=stop_hold,width=6)
    hold_entry.pack(side="left",padx=4)
    force_box=ttk.Frame(stop_panel)
    force_box.pack(anchor="w",pady=(3,0))
    force_btn=ttk.Checkbutton(force_box,text="И силы установились (размах за то же окно):",
                             variable=force_enabled,command=stop_state)
    force_btn.pack(side="left")
    ttk.Label(force_box,text="ΔCl ≤").pack(side="left",padx=(5,2))
    cl_entry=ttk.Entry(force_box,textvariable=cl_range,width=8)
    cl_entry.pack(side="left")
    ttk.Label(force_box,text="ΔCd ≤").pack(side="left",padx=(5,2))
    cd_entry=ttk.Entry(force_box,textvariable=cd_range,width=8)
    cd_entry.pack(side="left")
    stop_state()

    def selected_stop():
        if not stop_enabled.get():
            return None
        try:
            v=float(stop_value.get().strip().replace(",","."))
            n=int(stop_hold.get())
            forces=tuple(float(x.get().strip().replace(",",".")) for x in (cl_range,cd_range)) if force_enabled.get() else ()
        except ValueError:
            raise ValueError("Проверьте порог невязки, число итераций и допуски Cl/Cd.") from None
        return validate_stop(v,n,*forces)

    windows = os.name == "nt"
    config_file = Path(app.SETTINGS).with_name("openfoam_windows.json")
    saved_installation = ""
    if windows:
        try:
            stored = json.loads(config_file.read_text(encoding="utf-8")).get("mingw", "")
            if isinstance(stored, str) and stored:
                saved_installation = str(mingw_bash(stored).parents[3])
        except (OSError, ValueError, AttributeError):
            pass
    selected = tk.StringVar(win, value=saved_installation)
    def choose_installation():
        name = filedialog.askopenfilename(parent=win, title="Выберите OpenFOAM-MSYS2.bat",
                                           filetypes=[("Терминал OpenFOAM", "OpenFOAM-MSYS2.bat"),
                                                      ("Пакетные файлы", "*.bat")])
        if not name:
            return False
        try:
            root = mingw_bash(name).parents[3]
        except ValueError as exc:
            messagebox.showerror(title, str(exc), parent=win)
            return False
        selected.set(str(root))
        try:
            config_file.parent.mkdir(parents=True, exist_ok=True)
            config_file.write_text(json.dumps({"mingw": str(root)}), encoding="utf-8")
        except OSError:
            pass
        return True
    if windows:
        ttk.Button(fr,text="Найти установленный OpenFOAM…",command=choose_installation).grid(
            row=15,column=0,sticky="w",pady=3)
        ttk.Label(fr,textvariable=selected,wraplength=380).grid(row=15,column=1,sticky="ew")
        rc = None
    else:
        rc=entry(14,"Путь к etc/bashrc OpenFOAM (необяз.)","")
    ranks_value=tk.StringVar(win,value="1")
    ttk.Label(fr,text="Процессов OpenFOAM на один угол").grid(row=16,column=0,sticky="w",pady=3)
    ttk.Combobox(fr,textvariable=ranks_value,values=[str(n) for n in MPI_LAYOUTS],
                 width=8,state="readonly").grid(row=16,column=1,sticky="w")
    meta=tk.StringVar(win)
    ttk.Label(fr,textvariable=meta,justify="left").grid(row=17,column=0,columnspan=2,sticky="w",pady=3)
    def defaults(*args):
        _, _, mesh, _, re, mach, angle, inlet = choices[psel.current()]
        alpha.set(f"{angle:g}")
        tu.set(f"{inlet.get('tu_percent',.1):g}"); ratio.set(f"{inlet.get('viscosity_ratio',.1):g}")
        meta.set(f"Re = {re:.5g}, Mach = {mach:g}, {mesh.n_cells:,} ячеек. Сетка не перестраивается.")
    psel.bind("<<ComboboxSelected>>",defaults)
    if choices:
        defaults()
    status=tk.StringVar(win,value=(
        "Выберите сетку или нажмите «Готовый проект / тест…». На Windows используется установленный "
        "OpenFOAM v2312 MinGW. WSL и терминал не нужны."))
    ttk.Label(fr,textvariable=status,wraplength=620,justify="left").grid(row=18,column=0,columnspan=2,sticky="w",pady=8)
    messages=Queue()
    busy=False
    history = None
    plot = None
    plot_state = ""
    stop_event = None
    run_ranks = 1
    reconstructing = False
    live_requested = None
    live_problem = None
    live = getattr(app,"of_live",None)
    def show_plot():
        nonlocal plot
        if history is None:
            return
        if plot is None or not plot.window.winfo_exists():
            plot = ResidualPlot(win, history)
        plot.update(plot_state)
        plot.window.lift()

    def refresh_plot(force=False):
        if (plot is not None and plot.window.winfo_exists() and plot.window.winfo_viewable()
                and history is not None and force):
            plot.update(plot_state)

    def start(prepare_only):
        nonlocal busy
        if busy or not choices:
            return
        _, _, mesh, chord, re, mach, _, _ = choices[psel.current()]
        def number(var):
            return float(var.get().strip().replace(",","."))
        model=model_names[model_choice.get()] or DEFAULT_MODEL
        try:
            params=dict(alpha=number(alpha), re_number=float(re),
                        mach=float(mach), iterations=int(it.get()),
                        model=model,numerics=presets[numerics.get()] or "standard",**inlet_for(model))
        except (ValueError,TypeError):
            messagebox.showerror(title,"Проверьте угол, Re, Mach, параметры турбулентности и число итераций.",parent=win)
            return
        try:
            cfl = selected_cfl()
            fixed = mode.get()==fixed_mode
            max_delta_t = selected_delta_cap(cfl,fixed)
            auto_settings = selected_auto(cfl, params["iterations"])
            ranks = validate_processes(int(ranks_value.get()),auto_settings) if not prepare_only else 1
            stop=selected_stop()
        except ValueError as exc:
            messagebox.showerror(title,str(exc),parent=win)
            return
        simplec=mode.get()==simplec_mode
        params["simplec"] = simplec
        params["fixed_step"] = fixed
        params["cfl"] = cfl
        params["max_delta_t"] = max_delta_t
        params["initial_velocity"] = initial_modes[init.get()]
        out=filedialog.askdirectory(parent=win,title="Папка, в которой создать отдельный проект")
        if not out:
            return
        case=new_name(Path(out))
        def prepare():
            make_case(case,mesh,chord,**params)
        launch(case, prepare, prepare_only, cfl, auto_settings, stop, ranks, fixed,simplec=simplec)

    def new_name(parent):
        return parent/("Aero2D_OF_"+datetime.now().strftime("%Y%m%d_%H%M%S")+"_"+uuid4().hex[:6])

    def ready():
        if busy:
            return
        source=filedialog.askdirectory(parent=win, title="Выберите Aero2D_OF_… или TEST_NACA0012",
                                       initialdir=Path(__file__).resolve().parents[2])
        if not source:
            return
        source=Path(source)
        case=new_name(source.parent)
        preset = presets[numerics.get()]
        model=model_names[model_choice.get()]
        initial = initial_modes[init.get()]
        try:
            cfl = selected_cfl()
            fixed = mode.get()==fixed_mode
            max_delta_t = selected_delta_cap(cfl,fixed)
            model_args=inlet_for(model) if model is not None else {}
            auto_settings = selected_auto(cfl, 1)  # exact budget is read from the copied project
            ranks = validate_processes(int(ranks_value.get()),auto_settings)
            stop=selected_stop()
        except ValueError as exc:
            messagebox.showerror(title,str(exc),parent=win)
            return
        simplec=mode.get()==simplec_mode
        launch(case, lambda: copy_prepared_case(source,case,numerics=preset,cfl=cfl,initial_velocity=initial,max_delta_t=max_delta_t,fixed_step=fixed,simplec=simplec,model=model,**model_args),
               False, cfl, auto_settings, stop, ranks, fixed,simplec=simplec)

    def resume():
        if busy:
            return
        source=filedialog.askdirectory(parent=win,title="Выберите папку сохранённого расчёта Aero2D_OF_…")
        if not source:
            return
        source=Path(source)
        try:
            point=inspect_resume(source)
            stop=selected_stop()
        except (ValueError,OSError) as exc:
            messagebox.showerror(title,str(exc),parent=win)
            return
        params=ResumeDialog(win,point,it.get()).result
        if not params:
            return
        extra,cfl,cap,simplec,pressure=params
        case=new_name(source.parent)
        launch(case,lambda:copy_resume_case(source,case,point,extra,cfl=cfl,delta_tau=cap,simplec=simplec,pressure_correctors=pressure),
               False,cfl,None,stop,point.processes,point.fixed,resume_from=point.step,simplec=bool(simplec))

    def set_buttons():
        for b in buttons:
            enabled = not busy and (bool(choices) or b in (ready_button,resume_button))
            b.state(["!disabled"] if enabled else ["disabled"])

    def launch(case, prepare, prepare_only, cfl, auto_settings, stop, ranks, fixed, *, resume_from=None,simplec=False):
        nonlocal busy, history, plot, plot_state, stop_event, run_ranks, reconstructing, live_requested, live_problem
        from .openfoam_live import validate_interval
        live_requested, live_problem = None, None
        if live is not None and not prepare_only and live.enabled.get():
            try:
                live_requested = validate_interval(live.interval.get().strip())
            except ValueError as exc:
                messagebox.showerror(title,str(exc),parent=win)
                return
        run_ranks, reconstructing = ranks, False
        solver = "pimpleFoam" if cfl is not None or fixed else "simpleFoam"
        config = {"solver":solver,"auto_cfl":auto_settings,"residual_stop":stop,"processes":ranks,"resume_from":resume_from}
        if live_requested is not None:
            config["live_interval"] = live_requested
        if not prepare_only:
            if windows:
                try:
                    if not selected.get():
                        raise ValueError()
                    mingw_bash(selected.get())
                except ValueError:
                    if not choose_installation():
                        return
                config["mingw"] = selected.get()
            else:
                config["bashrc"] = rc.get().strip()
        busy=True
        if not prepare_only:
            stop_event=Event()
            config["manual_stop"]=stop_event
            if plot is not None and plot.window.winfo_exists():
                plot.window.destroy()
            plot = None
            history = LogResiduals(case / ("log."+solver))
            history.resume_from = resume_from
            history.simplec = simplec
            plot_state = "Подготовка проекта / проверка сетки…"
            plot_button.state(["!disabled"])
        set_buttons()
        status.set("Записываю сетку и настройки…")
        def work():
            try:
                prepare()
                model=read_model(case)
                result=None if prepare_only else run_case(
                    case,**config,report=lambda stage:messages.put(("stage",stage,(cfl,auto_settings is not None,stop,fixed,model))))
                messages.put(("done",case,result))
            except Exception as exc:
                messages.put(("error",str(exc),case))
        Thread(target=work,daemon=False).start()
        win.after(150,poll)
    def poll():
        nonlocal busy, plot_state, reconstructing, live_problem
        while True:
            try: kind,x,y=messages.get_nowait()
            except Empty: break
            if kind=="stage":
                if x.startswith("liveFieldUnavailable:"):
                    live_problem=x.split(":",1)[1]
                    if live is not None:
                        live.status.set(live_problem)
                    continue
                stages={"checkMesh":"проверка сетки","decomposePar":f"разбиение сетки на {run_ranks} частей",
                        "reconstructPar":"сборка полей"}
                status.set("OpenFOAM: "+stages.get(x, f"расчёт {x}, процессов: {run_ranks}")+"…")
                if x=="reconstructPar":
                    reconstructing=True
                    if hasattr(app,"update_openfoam_monitor"):
                        app.update_openfoam_monitor(history,"OpenFOAM: сборка полей…",final=True)
                if x in ("simpleFoam","pimpleFoam"):
                    cfl,automatic,stop,fixed,model = y
                    history.fields=fields_for(model)
                    plot_state = ("Расчёт идёт (локальный шаг, CFL макс. = "+f"{cfl:g}"+")."
                                  if cfl is not None else f"Расчёт идёт: {'SIMPLEC' if history.simplec else 'SIMPLE'}.")
                    if fixed:
                        plot_state = "Расчёт идёт (фиксированный Δτ)."
                    if history.resume_from is not None:
                        plot_state += f" Продолжение с итерации {history.resume_from}."
                    plot_state += f" {MODELS[model][0]}. Процессов: {run_ranks}."
                    if hasattr(app,"show_openfoam_monitor"):
                        app.show_openfoam_monitor(history,cfl,automatic,stop,request_stop=stop_event.set,fixed_step=fixed)
                        win.withdraw()
                        if live is not None and live_requested is not None and live_problem is None:
                            live.start(history.path.parent)
                    else:
                        show_plot()
                continue
            busy=False
            set_buttons()
            # Preserve data even if simpleFoam fails or the graph has been closed.
            is_run = history is not None and history.path.parent == (y if kind=="error" else x)
            if is_run:
                if live is not None:
                    live.end(history.path.parent)
                history.refresh(final=True)
                step = max(history.rows, default=0)
                plot_state = (f"Расчёт остановился на итерации {step:g}." if kind=="error" else
                              f"Расчёт завершён на итерации {step:g}. Проверьте сходимость по графику.")
                stop_info = (y.get("residual_stop") or {}) if isinstance(y,dict) else {}
                met = stop_info.get("met_at")
                if met is not None:
                    what="Невязки и силы в допуске" if stop_info.get("force_limits") else "Порог невязок выполнен"
                    plot_state = f"{what} на итерации {met:g}; результат записан на {step:g}."
                if isinstance(y,dict) and y.get("manual_stop"):
                    plot_state = f"Остановлено вручную. Поля и коэффициенты записаны на итерации {y['iteration']:g}."
                if not history.rows:
                    plot_state = "Невязок в журнале OpenFOAM пока нет."
                try:
                    history.export(history.path.parent / "aero2d-openfoam-residuals.csv")
                except OSError:
                    plot_state += " CSV сохранить не удалось."
                refresh_plot(True)
                if hasattr(app,"update_openfoam_monitor"):
                    app.update_openfoam_monitor(history,plot_state,final=True)
            if kind=="error":
                status.set("Не завершено. Файлы проекта: "+str(y))
                messagebox.showerror(title,x,parent=app if hasattr(app,"show_openfoam_monitor") else win)
            elif y is None:
                status.set("Проект готов, расчёт не запускался.\n"+str(x))
            else:
                try:
                    field_shown = app.show_openfoam_result(x, y, keep_tab=hasattr(app,"show_openfoam_monitor"))
                    where = ("Результат в «Таблице», поле открывается во вкладке «Поле течения»."
                             if field_shown else "Результат в «Таблице». Записанное поле не найдено.")
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    where = f"Не удалось добавить строку: {exc}\nФайлы проекта: {x}"
                solver_time = y.get("stage_seconds", {}).get(y.get("solver"), y["seconds"])
                status.set(f"{y.get('algorithm',y.get('solver','OpenFOAM'))} · итерация {y['iteration']:g}: Cl={y['Cl']:.6g}, Cd={y['Cd']:.6g}. "
                           f"Процессов: {y.get('processes',1)}. Решатель: {solver_time:.1f} с. "
                           f"Всего с подготовкой полей: {y['seconds']:.1f} с.\n"
                           f"Размах за {y['tail_count']} записей: ΔCl={y['delta_Cl']:.3g}, ΔCd={y['delta_Cd']:.3g}. "
                           + ("Остановлено вручную; поля сохранены. " if y.get("manual_stop") else
                              ("Невязки и силы в допуске. " if (y.get("residual_stop") or {}).get("force_limits") else "Порог невязок достигнут. ")
                              if (y.get("residual_stop") or {}).get("met_at") is not None
                              else "Достигнутый лимит не означает сходимость. ") + where)
        if busy:
            if live is not None:
                live.tick()
            if history is not None and history.refresh():
                refresh_plot(True)
                if hasattr(app,"update_openfoam_monitor"):
                    app.update_openfoam_monitor(history,
                        "OpenFOAM: сборка полей…" if reconstructing else
                        "Остановка и сохранение полей…" if stop_event and stop_event.is_set() else
                        f"OpenFOAM: расчёт, процессов: {run_ranks}")
            win.after(750,poll)
    bar=ttk.Frame(fr); bar.grid(row=19,column=0,columnspan=2,sticky="e")
    ready_button=ttk.Button(bar,text="Готовый проект / тест…",command=ready)
    buttons=[ready_button, ttk.Button(bar,text="Только подготовить проект",command=lambda:start(True)),
             ttk.Button(bar,text="Запустить OpenFOAM",command=lambda:start(False))]
    for b in buttons: b.pack(side="left",padx=3)
    resume_button=ttk.Button(fr,text="Продолжить с сохранённого поля…",command=resume)
    resume_button.grid(row=21,column=0,columnspan=2,sticky="w",pady=(4,0))
    buttons.append(resume_button)
    set_buttons()
    plot_button=ttk.Button(fr,text="График невязок…",command=show_plot)
    plot_button.grid(row=20,column=0,columnspan=2,sticky="w",pady=(4,0))
    plot_button.state(["disabled"])
    if live is not None:
        preview=ttk.Frame(fr)
        preview.grid(row=22,column=0,columnspan=2,sticky="w",pady=(5,0))
        ttk.Checkbutton(preview,text="Живое поле (Cp и скорость)",variable=live.enabled).pack(side="left")
        ttk.Label(preview,text=" каждые ").pack(side="left")
        ttk.Entry(preview,textvariable=live.interval,width=5).pack(side="left")
        ttk.Label(preview,text=" итераций · вкладка «Поле течения»").pack(side="left")
    def close():
        if busy:
            messagebox.showinfo(title,"Дождитесь завершения текущей операции.",parent=win)
        else:
            win.destroy()
    win.protocol("WM_DELETE_WINDOW",close)


class ResumeDialog(simpledialog.Dialog):
    def __init__(self, parent, point, extra):
        self.point = point
        self.extra = extra
        super().__init__(parent, title="Продолжить OpenFOAM")

    def body(self, frame):
        p = self.point
        ttk.Label(frame,text=f"Сохранённая итерация: {p.step} · {p.solver} · {MODELS[p.model][0]} · процессов: {p.processes}",
                  wraplength=480).grid(row=0,column=0,columnspan=2,sticky="w",pady=(0,8))
        ttk.Label(frame,text="Дополнительных итераций").grid(row=1,column=0,sticky="w")
        self.extra_var=tk.StringVar(frame,value=self.extra)
        entry=ttk.Entry(frame,textvariable=self.extra_var,width=12)
        entry.grid(row=1,column=1,sticky="w")
        self.variant=None
        self.pressure=None
        if p.solver=="simpleFoam":
            self.variant=tk.StringVar(frame,value="SIMPLEC" if p.simplec else "SIMPLE")
            ttk.Label(frame,text="Связь давления и скорости").grid(row=2,column=0,sticky="w")
            ttk.Combobox(frame,state="readonly",textvariable=self.variant,values=("SIMPLE","SIMPLEC"),width=11).grid(row=2,column=1,sticky="w")
            self.pressure=tk.StringVar(frame,value="Как в проекте")
            ttk.Label(frame,text="Поправки давления на неортогональность").grid(row=3,column=0,sticky="w")
            ttk.Combobox(frame,state="readonly",textvariable=self.pressure,
                         values=("Как в проекте","1","2","3"),width=16).grid(row=3,column=1,sticky="w")
        self.entries={}
        for i,(name,label,val) in enumerate((
                ("cfl","CFL макс.",p.cfl),
                ("delta","Δτ" if p.fixed else "Δτ макс.",p.delta_tau)),2):
            if val is not None:
                v=self.entries[name]=tk.StringVar(frame,value=f"{val:.12g}")
                ttk.Label(frame,text=label).grid(row=i,column=0,sticky="w")
                ttk.Entry(frame,textvariable=v,width=12).grid(row=i,column=1,sticky="w")
        ttk.Label(frame,text="Продолжение пойдёт в новую папку. Решатель и число процессов не меняются.",
                  justify="left",wraplength=390).grid(row=4,column=0,columnspan=2,sticky="w",pady=(6,0))
        return entry

    def buttonbox(self):
        bar=ttk.Frame(self)
        ttk.Button(bar,text="Продолжить",command=self.ok).pack(side="left",padx=5)
        ttk.Button(bar,text="Отмена",command=self.cancel).pack(side="left",padx=5)
        bar.pack(pady=5)
        self.bind("<Return>",self.ok)
        self.bind("<Escape>",self.cancel)

    def validate(self):
        try:
            n=int(self.extra_var.get().strip())
            if not 1<=n<=100000 or n+self.point.step>999999:
                raise ValueError("Дополнительных итераций: от 1 до 100 000.")
            vals={}
            for name,var in self.entries.items():
                try:
                    value=float(var.get().strip().replace(",","."))
                except ValueError:
                    raise ValueError("Проверьте значение CFL или Δτ.") from None
                vals[name]=(validate_cfl if name=="cfl" else validate_max_delta_t)(value)
            simplec=self.variant.get()=="SIMPLEC" if self.variant is not None else None
            pressure=self.pressure.get() if self.pressure is not None else "Как в проекте"
            self.options=(n,vals.get("cfl"),vals.get("delta"),simplec,
                          None if pressure=="Как в проекте" else int(pressure))
        except ValueError as exc:
            messagebox.showerror("Продолжить OpenFOAM",str(exc),parent=self)
            return False
        return True

    def apply(self):
        self.result=self.options

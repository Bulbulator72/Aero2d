"""OpenFOAM live controls and solver-specific traces in the RANS notebook tab."""
import json
import math
import time
import tkinter as tk

import numpy as np
from tkinter import ttk, messagebox

from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter
from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk
from .plot_theme import ThemedCanvas
from .openfoam_monitor import FIELDS, ForceTrace
from .openfoam_bridge import (
    validate_cfl, write_live_cfl, read_max_delta_t, validate_max_delta_t, write_live_max_delta_t,
)


FORCE_WINDOW = 200


class FoamTab:
    def __init__(self, parent, app):
        self.parent, self.app = parent, app
        self.history = None
        self.active = False
        self.current = None
        self.stop_threshold = None
        self.pending = None
        self.cfl_points = []
        self.delta_points = []
        self.delta_limit = None
        self.fixed_step = False
        self.delta_label = tk.StringVar(parent,value="Δτ макс. =")
        self.delta_entry = tk.StringVar(parent,value="")
        self.state = tk.StringVar(parent,value="Запусти OpenFOAM: ход расчёта появится здесь.")
        self.entry = tk.StringVar(parent,value="")
        self.live_plots = tk.BooleanVar(parent,value=True)
        self.force_full = tk.BooleanVar(parent,value=False)
        self._last_draw = -math.inf
        bar = ttk.Frame(parent,padding=(6,3))
        bar.pack(fill="x")
        ttk.Label(bar,text="Во время расчёта:").pack(side="left",padx=(0,8))
        half = ttk.Button(bar,text="CFL ×0,5",command=self.half)
        half.pack(side="left")
        ttk.Label(bar,text="CFL макс. =").pack(side="left",padx=(8,2))
        field = ttk.Entry(bar,textvariable=self.entry,width=8)
        field.pack(side="left")
        field.bind("<Return>",lambda _:self.apply())
        submit = ttk.Button(bar,text="Применить",command=self.apply)
        submit.pack(side="left",padx=(5,8))
        ttk.Button(bar,text="Таблица",command=lambda:app.nb.select(app.t_table_frame)).pack(side="right")
        options = ttk.Frame(parent)
        options.pack(fill="x",padx=6)
        ttk.Checkbutton(options,text="Обновлять графики во время расчёта",
                        variable=self.live_plots,command=self._mapped).pack(side="left")
        ttk.Checkbutton(options,text=f"Cl и Cd: вся история (иначе {FORCE_WINDOW} ит.)",
                        variable=self.force_full,command=self.draw).pack(side="right")
        ttk.Label(bar,textvariable=self.delta_label).pack(side="left",padx=(4,2))
        delta = ttk.Entry(bar,textvariable=self.delta_entry,width=8)
        delta.pack(side="left")
        delta.bind("<Return>",lambda _:self.apply_delta())
        delta_submit = ttk.Button(bar,text="Задать Δτ",command=self.apply_delta)
        delta_submit.pack(side="left",padx=(5,6))
        self.widgets = (half,field,submit,delta,delta_submit)
        self.enable(False)
        ttk.Label(parent,textvariable=self.state,wraplength=850,padding=(6,3),justify="left").pack(anchor="w")
        self.fig = Figure(figsize=(7,5),dpi=100)
        self.canvas = ThemedCanvas(self.fig,master=parent)
        NavigationToolbar2Tk(self.canvas,parent).update()
        self.canvas.get_tk_widget().pack(fill="both",expand=True)
        self.canvas.get_tk_widget().bind("<Map>",self._mapped,add="+")
        self.draw()

    def enable(self, enabled):
        for i,widget in enumerate(self.widgets):
            on = enabled and (not self.fixed_step or i>=3)
            widget.state(["!disabled"] if on else ["disabled"])

    def begin(self,history,cfl,automatic=False,stop=None,*,fixed_step=False):
        before=tuple(self._res_lines) if hasattr(self,"_res_lines") else ()
        self.history = history
        if before!=tuple(history.fields):
            self._make_graphs()
        self.force = ForceTrace(history.path.parent)
        self.active = True
        self.stop_threshold = stop
        self.automatic = automatic
        self.fixed_step = fixed_step
        self.delta_label.set("Δτ =" if fixed_step else "Δτ макс. =")
        self.current = cfl
        self.pending = None
        self._last_draw = -math.inf
        first = (getattr(history,"resume_from",None) or 0)+1
        self.cfl_points = [] if cfl is None else [(first,cfl)]
        try:
            self.delta_limit = read_max_delta_t(history.path.parent) if cfl is not None or fixed_step else None
        except (OSError,ValueError):
            self.delta_limit = None
        self.delta_entry.set("" if self.delta_limit is None else f"{self.delta_limit:g}")
        self.delta_points = [] if self.delta_limit is None else [(first,self.delta_limit)]
        self.entry.set("" if cfl is None else f"{cfl:g}")
        self.enable((cfl is not None or fixed_step) and not automatic)
        self.tick("OpenFOAM запущен")

    def _change(self, val, *, delta=False):
        if (not self.active or self.automatic or self.pending is not None
                or (self.fixed_step and not delta) or (self.current is None and not self.fixed_step)):
            return
        validate = validate_max_delta_t if delta else validate_cfl
        write = write_live_max_delta_t if delta else write_live_cfl
        shown = self.delta_limit if delta else self.current
        parameter = ("Δτ" if self.fixed_step else "Δτ макс.") if delta else "CFL"
        val = validate(val)
        if shown is not None and math.isclose(val,shown,rel_tol=1e-12):
            return
        source = self.history.path.parent/"system/fvSolution"
        change = self.pending = (val, self.history.rereads, delta)
        self.enable(False)
        def submit():
            if not self.active or self.pending is not change:
                return
            try:
                timestamp = source.stat().st_mtime
                if int(time.time())<=int(timestamp):
                    self.parent.after(250,submit)
                    return
                write(self.history.path.parent,val)
            except (OSError,ValueError) as exc:
                self.pending=None
                self.enable(True)
                messagebox.showerror(f"{parameter} OpenFOAM",str(exc),parent=self.app)
        submit()
        self.tick(f"Изменение {parameter}")

    def apply(self):
        try:
            self._change(float(self.entry.get().strip().replace(",",".")))
        except ValueError as exc:
            messagebox.showerror("CFL OpenFOAM",str(exc),parent=self.app)

    def apply_delta(self):
        try:
            self._change(float(self.delta_entry.get().strip().replace(",",".")),delta=True)
        except ValueError as exc:
            messagebox.showerror("Δτ OpenFOAM",str(exc),parent=self.app)

    def half(self):
        if self.current is not None:
            self._change(max(.05,self.current*.5))

    def tick(self,status,final=False):
        if self.history is None:
            return
        if final:
            self.active=False
        if final:
            self.force.read(final=True)
        iteration = next(reversed(self.history.rows),getattr(self.history,"resume_from",None) or 0)
        if self.automatic and self.history.auto_points:
            self.cfl_points = list(self.history.auto_points)
            self.current = self.cfl_points[-1][1]
            self.entry.set(f"{self.current:g}")
        if self.pending is not None and self.history.rereads > self.pending[1]:
            val, _, delta = self.pending
            self.pending = None
            step = self.history.reread_steps[-1]
            if delta:
                self.delta_limit = val
                self.delta_entry.set(f"{val:g}")
                self.delta_points.append((step,val))
            else:
                self.current = val
                self.entry.set(f"{val:g}")
                self.cfl_points.append((step,val))
            self.enable(self.active)
        if final:
            self.enable(False)
        items = [status, f"Итерация {iteration:g}"]
        if self.force.rows:
            cl,cd=self.force.rows[next(reversed(self.force.rows))]
            items.append(f"Cl {cl:.5g} / Cd {cd:.5g}")
        if self.stop_threshold is not None:
            limit,hold,*force=self.stop_threshold
            items.append(f"порог {limit:.2g}, {hold} подряд")
            if force:
                items.append(f"размах ΔCl ≤ {force[0]:g}, ΔCd ≤ {force[1]:g}")
        if self.fixed_step:
            items.append("Фиксированный псевдошаг")
        elif self.current is None:
            items.append(("SIMPLEC" if getattr(self.history,"simplec",False) else "SIMPLE")+": без псевдошага")
        else:
            items.append(("Авто-CFL " if self.automatic else "CFL макс. ")+f"{self.current:g}")
        if self.delta_limit is not None:
            items.append(("Δτ задано " if self.fixed_step else "Δτ макс. ")+f"{self.delta_limit:g}")
        if self.pending is not None:
            name = ("Δτ" if self.fixed_step else "Δτ макс.") if self.pending[2] else "CFL"
            items.append(("ждём подтверждения " if self.active else "не подтверждено изменение ")+
                         f"{name} {self.pending[0]:g}")
        if final and (self.cfl_points or self.fixed_step):
            try:
                target = self.history.path.parent/"aero2d-openfoam-cfl.json"
                target.write_text(json.dumps({
                    "step_mode": "fixed_delta_tau" if self.fixed_step else "local_cfl",
                    "confirmed": [{"iteration": t, "maxCo": v} for t,v in self.cfl_points],
                    "unconfirmed_maxCo": self.pending[0] if self.pending and not self.pending[2] else None,
                    "delta_tau_caps": [{"iteration": t, "maxDeltaT": v} for t,v in self.delta_points],
                    "unconfirmed_maxDeltaT": self.pending[0] if self.pending and self.pending[2] else None,
                },indent=2)+"\n",encoding="utf-8")
            except OSError:
                items.append("историю CFL сохранить не удалось")
        if self.history.step_bounds:
            lo,hi=self.history.step_bounds
            items.append(f"Δτ {lo:.2e}…{hi:.2e}")
        if self.active and hasattr(self,"live_plots") and not self.live_plots.get():
            items.append("графики на паузе, расчёт идёт")
        velocity = getattr(self.history, "velocity_summary", lambda: "")()
        diag_lines=[]
        if self.history.diagnostics:
            n=next(reversed(self.history.diagnostics))
            d=self.history.diagnostics[n]
            data=[]
            p0=self.history.rows.get(n,{}).get("p")
            if p0 is not None and "p_last_final" in d:
                data.append(f"p: до первой поправки {p0:.2e}, после последней {d['p_last_final']:.2e}")
            if "continuity_local" in d and "continuity_global" in d:
                data.append(f"баланс массы: лок. {d['continuity_local']:.2e}, общ. {d['continuity_global']:.2e}")
            if data:
                diag_lines.append(f"Ит. {n:g} · "+" · ".join(data))
        if velocity:
            diag_lines.append(velocity)
        self.state.set("\n".join([" · ".join(items),*diag_lines]))
        self._maybe_draw(force=final)

    def _mapped(self, *_):
        self._maybe_draw(force=True)

    def _maybe_draw(self, force=False):
        if self.history is None:
            return
        if hasattr(self,"live_plots"):
            if not self.parent.winfo_viewable() or (self.active and not self.live_plots.get()):
                return
        now=time.monotonic()
        if not force and now-getattr(self,"_last_draw",-math.inf)<2.0:
            return
        self._last_draw=now
        self.force.read(final=not self.active)
        self.draw()

    @staticmethod
    def _thin(x,y, target=1600):
        """Keep endpoints and extrema for display only; logged data stay intact."""
        if len(x)<=target:
            return x,y
        width=math.ceil(len(x)/(target//2))
        n=len(x)//width
        blocks=np.asarray(y[:n*width]).reshape(n,width)
        off=np.arange(n)*width
        ii=np.unique(np.concatenate(([0,len(x)-1],off+blocks.argmin(axis=1),
                                     off+blocks.argmax(axis=1))))
        return np.asarray(x)[ii],np.asarray(y)[ii]

    def _make_graphs(self):
        fig=self.fig
        fig.clear()
        fig.subplots_adjust(left=.09,right=.89,bottom=.13,top=.93,wspace=.43,hspace=.42)
        outer=fig.add_gridspec(1,2,width_ratios=(1.65,1))
        left=outer[0,0].subgridspec(2,1,height_ratios=(1.65,1),hspace=.45)
        self._force_grid=outer[0,1].subgridspec(2,1,hspace=.43)
        self._step_grid=outer[0,1].subgridspec(3,1,hspace=.74)
        res=fig.add_subplot(left[0])
        mass=fig.add_subplot(left[1],sharex=res)
        cl_ax=fig.add_subplot(self._force_grid[0])
        cd_ax=fig.add_subplot(self._force_grid[1],sharex=cl_ax)
        cfl=fig.add_subplot(self._step_grid[2],sharex=res)
        cfl.set_visible(False)
        self._show_step=False
        res.set_yscale("log")
        mass.set_yscale("log")
        self._coef_axes=(cl_ax,cd_ax)
        self._target=res.axhline(1e-4,color="#aa8260",linestyle="--",linewidth=1,visible=False)
        self._target.set_label("_nolegend_")
        self._res_lines={k:res.plot([],[],label=("p начальная" if k=="p" else k),lw=1.1)[0] for k in (self.history.fields if self.history is not None else FIELDS)}
        self._p_final=res.plot([],[],label="p конечная",c="#078d79",ls="--",lw=1.1)[0]
        self._mass_lines={
            "continuity_local":mass.plot([],[],label="Локальная",c="#7c3aed",lw=1.1)[0],
            "continuity_global":mass.plot([],[],label="Общая (модуль)",c="#be6b23",lw=1.1)[0],
        }
        self._force_lines=[ax.plot([],[],label=k,lw=1.3,color=color)[0]
                           for ax,k,color in zip(self._coef_axes,("Cl","Cd"),("#1f5fa8","#d9480f"))]
        for ax in self._coef_axes:
            ax.ticklabel_format(axis="y",style="plain",useOffset=False)
        cl_ax.tick_params(labelbottom=False)
        self._cfl_line=cfl.step([],[],where="post",lw=1.2)[0]
        for ax,title in ((res,"Начальные невязки и конечная p"),(cl_ax,"Cl · подъёмная сила"),(cd_ax,"Cd · сопротивление"),(cfl,"CFL макс. (уставка)"),(mass,"Ошибка баланса массы (последняя поправка)")):
            ax.set_title(title,fontsize=9,loc="left")
            ax.grid(alpha=.25)
            ax.tick_params(labelsize=8)
        res.legend(fontsize=8,loc="upper right",ncol=2)
        mass.legend(fontsize=8,loc="upper right")
        mass.set_xlabel("Итерация OpenFOAM")
        cfl.set_xlabel("Итерация OpenFOAM")
        cfl.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.3g}"))
        self._axes=(res,cfl,mass)

    def _draw_forces(self):
        full=self.force_full.get()
        t=sorted(self.force.rows)
        if not full and t:
            first=t[-1]-FORCE_WINDOW+1
            t=[iteration for iteration in t if iteration>=first]
        for i,(line,ax,label) in enumerate(zip(
                self._force_lines,self._coef_axes,("Cl","Cd"))):
            values=[self.force.rows[x][i] for x in t]
            line.set_data(*self._thin(t,values))
            if values:
                lo,hi=min(values),max(values)
                pad=max((hi-lo)*.12,max(abs(lo),abs(hi))*.002,1e-5)
                ax.set_ylim(lo-pad,hi+pad)
                ax.set_title(f"{label} = {values[-1]:.6g}",fontsize=9,loc="left")
            else:
                ax.set_ylim(-.05,.05)
                ax.set_title(label,fontsize=9,loc="left")
        if t:
            pad=max((t[-1]-t[0])*.025,.5)
            self._coef_axes[0].set_xlim(t[0]-pad,t[-1]+pad)
        else:
            self._coef_axes[0].set_xlim(0,1)

    def draw(self):
        if not hasattr(self,"_axes"):
            self._make_graphs()
        if self.history is not None:
            source=self.history.rows
            for k,line in self._res_lines.items():
                pairs=[(t,row[k]) for t,row in source.items() if row.get(k,0)>0]
                if pairs:
                    x,y=zip(*pairs)
                    line.set_data(*self._thin(x,y))
                else:
                    line.set_data([],[])
            diagnostics=self.history.diagnostics
            for key,line in {"p_last_final":self._p_final,**self._mass_lines}.items():
                pairs=[(t,abs(row[key])) for t,row in diagnostics.items() if row.get(key,0)!=0]
                if pairs:
                    x,y=zip(*pairs)
                    line.set_data(*self._thin(x,y))
                else:
                    line.set_data([],[])
            self._draw_forces()
            target=getattr(self,"stop_threshold",None)
            self._target.set_visible(target is not None)
            if target is not None:
                self._target.set_ydata([target[0],target[0]])
            points = self.delta_points if self.fixed_step else self.cfl_points
            cfl=self._axes[1]
            show_step=bool(points)
            if show_step!=self._show_step:
                cl_ax,cd_ax=self._coef_axes
                grid=self._step_grid if show_step else self._force_grid
                cl_ax.set_subplotspec(grid[0])
                cd_ax.set_subplotspec(grid[1])
                cfl.set_visible(show_step)
                self._show_step=show_step
            cfl.set_title("Δτ (уставка)" if self.fixed_step else "CFL макс. (уставка)",
                          fontsize=9,loc="left")
            if points:
                t,y=zip(*points)
                last=next(reversed(source),1)
                self._cfl_line.set_data([*t,max(last,t[-1])],[*y,y[-1]])
            else:
                self._cfl_line.set_data([],[])
            for ax in self._axes:
                ax.relim(visible_only=True)
                ax.autoscale_view()
        self.canvas.draw_idle()

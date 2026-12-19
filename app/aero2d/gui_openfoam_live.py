"""Throttle the OpenFOAM preview independently of residual plots and solver."""
from __future__ import annotations

import time
from threading import Thread
from pathlib import Path
import tkinter as tk
from tkinter import ttk
from xml.etree.ElementTree import ParseError

import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from .field import REGIONS
from .openfoam_field import QUANTITIES
from .openfoam_live import LIVE_QUANTITIES, candidates, prune, read_frame, reference
from .openfoam_overlays import cell_grid, draw_streamlines, mesh_style


class LiveField:
    def __init__(self, app, bar):
        self.app = app
        self.enabled = tk.BooleanVar(app,value=False)
        self.interval = tk.StringVar(app,value="20")
        self.quantity = tk.StringVar(app,value=LIVE_QUANTITIES[0])
        self.status = tk.StringVar(app,value="Параметр для следующего запуска OpenFOAM.")
        self.mesh = tk.BooleanVar(app,value=False)
        self.streamlines = tk.BooleanVar(app,value=False)
        self.stream_artists = []
        self.line_key = self.line_map = None
        ttk.Checkbutton(bar,text="Автообновление OpenFOAM",variable=self.enabled,
                        command=self.toggle).pack(side="left",padx=(4,6))
        choice=ttk.Combobox(bar,state="readonly",values=LIVE_QUANTITIES,
                            textvariable=self.quantity,width=21)
        choice.pack(side="left")
        choice.bind("<<ComboboxSelected>>",lambda _: self.redraw())
        ttk.Checkbutton(bar,text="Сетка",variable=self.mesh,
                        command=app._redraw_field).pack(side="left",padx=(8,0))
        ttk.Checkbutton(bar,text="Линии тока",variable=self.streamlines,
                        command=app._redraw_field).pack(side="left",padx=(5,0))
        ttk.Label(bar,textvariable=self.status).pack(side="left",padx=8)
        self.case = None
        self.data = self.layer = self.axes = None
        self.pending = False
        self.token = None
        self.next_scan = 0.
        self.last_file = None
        self.render_key = None

    def visible(self):
        return self.app.nb.select() == str(self.app.t_fl.frame)

    def showing(self):
        return self.case is not None and self.enabled.get() and self.visible()

    def start(self, case):
        self.case = Path(case)
        self.token = object()
        self.pending = False
        self.data = self.last_file = self.layer = self.axes = self.render_key = None
        self.next_scan = 0.
        self.stream_artists=[]
        self.line_key=self.line_map=None
        self.status.set("Ожидаю первый готовый срез…")

    def end(self, case):
        if self.case != Path(case):
            return
        try:
            prune(candidates(self.case))
        except OSError:
            pass
        self.case = self.token = self.last_file = self.render_key = self.data = self.layer = self.axes = None
        self.pending = False
        self.stream_artists=[]
        self.line_key=self.line_map=None
        self.status.set("Живое поле остановлено.")

    def toggle(self):
        if self.case is None:
            self.status.set("Параметр для следующего запуска OpenFOAM.")
        elif not self.enabled.get():
            self.status.set("Просмотр приостановлен. Решатель продолжает расчёт.")
        else:
            self.next_scan = 0.
            self.redraw()
            self.tick()

    def tick(self):
        now=time.monotonic()
        if self.case is None or now<self.next_scan:
            return
        self.next_scan=now+1.5
        case=self.case
        try:
            found=candidates(case)
            prune(found)
            if not self.showing() or self.pending or not found or found[0][1]==self.last_file:
                return
        except OSError:
            return
        step,file=found[0]
        prev=self.data
        token=self.token
        self.pending=True
        def job():
            try:
                data=read_frame(file,step,reference(case),prev)
            except (OSError,ValueError,TypeError,ParseError,OverflowError,IndexError):
                data=None  # writer may still be writing: retry on the next poll
            self.app.q.put(("openfoam_live",token,file,data))
        Thread(target=job,daemon=True).start()

    def accept(self, token, file, data):
        if token is not self.token:
            return
        self.pending=False
        if data is None:
            return
        self.data,self.last_file=data,file
        self.redraw()

    def redraw(self):
        if not self.showing() or self.data is None:
            return
        d=self.data
        region=self.app.fl_reg.get()
        qty=self.quantity.get()
        field,name,cmap=QUANTITIES[qty]
        fig=self.app.t_fl.fig
        key=(d["geometry_tag"], region, qty)
        if self.render_key != key or self.axes not in fig.axes:
            preserve=(self.axes in fig.axes and self.render_key is not None and self.render_key[1]==region)
            x1,x2,y1,y2=REGIONS[region]
            xlim=self.axes.get_xlim() if preserve else (x1,x2)
            ylim=self.axes.get_ylim() if preserve else (y1,y2)
            fig.clear()
            ax=fig.add_subplot(111)
            bounds=d["bounds"]
            indices=np.flatnonzero((bounds[:,2]>=x1)&(bounds[:,0]<=x2)&(bounds[:,3]>=y1)&(bounds[:,1]<=y2))
            if not len(indices):
                ax.text(.5,.5,"В выбранной области нет ячеек.",ha="center",va="center",transform=ax.transAxes)
                self.app.t_fl.draw()
                return
            pts,idx,off=(d[x] for x in ("points","ids","offsets"))
            polys=[pts[idx[off[i]:off[i+1]]] for i in indices]
            lo,hi=(-4.,1.) if field=="p" else (0.,2.5)
            layer=PolyCollection(polys,cmap=cmap,norm=Normalize(lo,hi),rasterized=True)
            self.stream_artists=[]
            self.line_key=self.line_map=None
            self.poly_subset=polys
            ax.add_collection(layer)
            fig.colorbar(layer,ax=ax,label=name,shrink=.85,extend="both")
            ax.set(xlim=xlim,ylim=ylim,aspect="equal",xlabel="x/c",ylabel="y/c")
            self.axes,self.layer,self.indices,self.render_key=ax,layer,indices,key
        self.layer.set_array(d["values"][field][self.indices])
        mesh_style(self.layer,self.mesh.get())
        for artist in self.stream_artists:
            artist.remove()
        self.stream_artists=[]
        if self.streamlines.get():
            box=(*self.axes.get_xlim(),*self.axes.get_ylim())
            if self.line_key != box:
                self.line_key=box
                self.line_map=cell_grid(self.poly_subset,box)
            self.stream_artists=draw_streamlines(self.axes,self.line_map,d["vectors"][self.indices],
                                                dark=cmap in ("viridis","magma"))
        self.axes.set_title(f"OpenFOAM · {name} · итерация {d['step']:g} · промежуточное поле",fontsize=9)
        self.status.set(f"Итерация {d['step']:g} · шкала фиксирована.")
        self.app.t_fl.draw()

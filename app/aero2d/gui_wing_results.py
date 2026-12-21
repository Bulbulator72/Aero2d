"""Interactive field plots using the same camera and CPU canvas as mesh preview."""
import tkinter as tk

import numpy as np

from .gui_wing import action, label, BASE, PANEL, FIELD, ACCENT
from .wing_view import View, WALL, SLICE, BG, TEXT, MUTED

PRESSURE, SPEED, STREAM, YPLUS = "Давление", "Скорость", "Линии тока", "y⁺"
DIVERGING = np.array([[30,60,158],[55,153,220],[223,244,249],[246,135,58],[175,27,64]])
FLOW = np.array([[29,32,95],[47,83,187],[22,166,206],[65,214,178],[248,218,87],[243,108,58],[178,26,61]])


def colorize(values,limits,pressure=False):
    lo,hi = limits
    palette = DIVERGING if pressure else FLOW
    t = (values-lo)/(hi-lo) if hi>lo else np.full_like(values,.5,dtype=float)
    return np.stack([np.interp(t,np.linspace(0,1,len(c)),c) for c in palette.T],axis=-1).astype(np.uint8)


class ResultView(View):
    def __init__(self,parent,data):
        super().__init__(parent)
        self.mesh = data
        self.model = data.wall
        self.field = PRESSURE
        self.edges = False
        self.yaw, self.pitch = 116, 42
        self.z = data.span*.5
        self.groups = []

    def select(self,name):
        mesh = self.mesh
        old = self.field
        self.field = name
        self.model = mesh.lines if name==STREAM else mesh.wall
        if name==SPEED:
            self.slice_at(self.z)
        else:
            self.show(WALL)
            if STREAM in (old,name):
                self.yaw,self.pitch = (28,17) if name==STREAM else (116,42)
                self.fit()
        if name==PRESSURE:
            values = mesh.pressure
            self.units = "p / ρ   ·   м²/с²"
        elif name==YPLUS:
            values = mesh.yplus
            self.units = "y⁺   ·   стенка крыла"
        else:
            values = mesh.speed
            self.units = "|U|   ·   м/с"
        self.range = float(values.min()),float(values.max())
        if name==PRESSURE:
            vmax = max(abs(v) for v in self.range)
            self.limits = (-vmax,vmax)
        elif name==YPLUS:
            self.limits = self.range
        else:
            self.limits = (0.,self.range[1])
        self.schedule()

    def draw_scene(self,pen,R,mid,center,scale,w,h):
        self.groups = []
        if self.field==STREAM:
            self.draw_lines(pen,R,mid,center,scale)
            return
        if self.field==SPEED:
            groups = self.cut
        else:
            data = self.mesh.pressure if self.field==PRESSURE else self.mesh.yplus
            # OpenFOAM wall normals point out of the fluid, into the wing.
            a,b,c = self.mesh.wall.transpose(1,0,2)
            front = np.cross(b-a,c-a)@R[:,2]<0
            groups = [(self.mesh.wall[front],data[front])]
        for faces,values in groups:
            rgb = colorize(values,self.limits,self.field==PRESSURE)
            self.paint(pen,faces,rgb,R,mid,center,scale,w,h,self.edges)
            proj = faces@R
            self.groups.append(((proj[:,:,:2]-mid)*scale+center,proj[:,:,2].mean(1),values))

    def probe(self,x,y):
        # Match the back-to-front order of the preview painter.
        front,value = -np.inf,None
        for xy,depth,val in self.groups:
            u = xy-[x,y]
            v = np.roll(u,-1,axis=1)
            cross = u[:,:,0]*v[:,:,1]-u[:,:,1]*v[:,:,0]
            hit = np.flatnonzero(((cross>=0).all(1)|(cross<=0).all(1)) & (np.abs(cross.sum(1))>1.e-10))
            if len(hit):
                i = hit[depth[hit].argmax()]
                if depth[i]>front:
                    front,value = depth[i],val[i]
        return value

    def draw_lines(self,pen,R,mid,center,scale):
        # Sort short path segments and skin triangles together for occlusion.
        wall = self.mesh.wall@R
        lines = self.mesh.lines@R
        normals = np.cross(wall[:,1]-wall[:,0],wall[:,2]-wall[:,0])
        front = normals[:,2]<0
        wall,normals = wall[front],normals[front]
        n = len(wall)
        light = abs(normals@[-.3,-.6,.7])/np.maximum(np.linalg.norm(normals,axis=1),1.e-20)
        grey = ((.56+.44*light[:,None])*[116,157,191]).astype(np.uint8)
        rgb = colorize(self.mesh.line_speed,self.limits)
        polygons = (((wall[:,:,:2]-mid)*scale+center)*2).reshape(-1,6).tolist()
        segments = (((lines[:,:,:2]-mid)*scale+center)*2).reshape(-1,4).tolist()
        z = np.r_[wall[:,:,2].mean(axis=1),lines[:,:,2].mean(axis=1)]
        for i in np.argsort(z):
            if i<n:
                pen.polygon(polygons[i],fill=tuple(grey[i]))
            else:
                j = i-n
                pen.line(segments[j],fill=tuple(rgb[j]),width=3)
                if self.mesh.arrows[j]:
                    a,b = np.array(segments[j]).reshape(2,2)
                    d = (b-a)/max(np.linalg.norm(b-a),1.e-8)
                    side = np.array([-d[1],d[0]])
                    head = [b+9*d,b-9*d+6*side,b-9*d-6*side]
                    pen.polygon(np.ravel(head).tolist(),fill=tuple(rgb[j]))

    def legend(self):
        lo,hi = self.limits
        mid = (lo+hi)/2
        w,h = self.winfo_width(),self.winfo_height()
        x = w/2-155
        self.create_rectangle(x-20,h-87,x+330,h-9,fill=BG,outline="#385169")
        self.create_text(w/2,h-70,text=self.units,fill=TEXT)
        colors = colorize(np.linspace(lo,hi,155),self.limits,self.field==PRESSURE)
        for i,rgb in enumerate(colors):
            self.create_rectangle(x+2*i,h-55,x+2*i+2,h-45,fill="#%02x%02x%02x"%tuple(rgb),outline="")
        for i,v in enumerate((lo,mid,hi)):
            self.create_text(x+i*155,h-29,text=f"{v:.4g}",anchor=("w","center","e")[i],fill=TEXT)


class ResultsWindow(tk.Toplevel):
    def __init__(self,parent,data):
        super().__init__(parent)
        self.title(f"Aero2D   ·   Поле течения   ·   {data.name}")
        self.configure(bg=BASE,padx=12,pady=10)
        self.geometry(f"{min(1300,self.winfo_screenwidth()-40)}x{min(820,self.winfo_screenheight()-90)}+22+25")
        self.minsize(830,540)
        top = tk.Frame(self,bg=BASE)
        top.pack(fill="x",pady=(0,10))
        label(top,"Aero2D   /   Поле течения",ACCENT,14,True).pack(side="left")
        self.stamp = label(top,f"Шаг {data.step:g}    ·    {len(data.speed):,} ячеек".replace(","," "),TEXT,11)
        self.stamp.pack(side="right")
        self.origin = label(top,"     "+data.name,MUTED)
        self.origin.pack(side="left")
        bar = tk.Frame(self,bg=PANEL,padx=7,pady=7)
        bar.pack(fill="x")
        self.tabs = {}
        for name in (PRESSURE,SPEED,STREAM,YPLUS):
            btn = action(bar,name,lambda name=name:self.select(name))
            btn.pack(side="left",padx=2)
            self.tabs[name] = btn
        if data.yplus is None:
            self.tabs[YPLUS].configure(state="disabled",text="y⁺ нет поля")
        if not len(data.lines):
            self.tabs[STREAM].configure(state="disabled")
        self.view = ResultView(self,data)
        action(bar,"Вписать",self.view.fit).pack(side="right",padx=2)
        self.edges = action(bar,"Сетка",self.toggle)
        self.edges.pack(side="right",padx=2)
        self.strip = tk.Frame(self,bg=PANEL,padx=10)
        label(self.strip,"Z, % полуразмаха").pack(side="left")
        self.position = label(self.strip,width=14)
        self.position.pack(side="right",padx=6)
        action(self.strip,"Вся область",lambda:self.view.fit(True)).pack(side="right")
        self.slider = tk.Scale(self.strip,orient="horizontal",bg=PANEL,fg=TEXT,troughcolor=FIELD,
                               highlightthickness=0,from_=.1,to=min(150,99.9*data.points[:,2].max()/data.span),
                               resolution=.1,command=self.slide)
        self.slider.set(50)
        self.slider.pack(side="left",fill="x",expand=True)
        self.parts = label(self,"",ACCENT,10)
        self.parts.pack(fill="x")
        self.show_parts(data)
        self.summary = tk.Frame(self,bg=BASE)
        self.summary.pack(fill="x",pady=6)
        self.camera = tk.Frame(self.summary,bg=BASE)
        self.camera.pack(side="right")
        for text,angles in [("Сверху",(90,90)),("Снизу",(90,-90)),("Объём",(116,42))]:
            action(self.camera,text,lambda a=angles:self.orient(a)).pack(side="left",padx=2)
        self.stats = label(self.summary,"",TEXT,10)
        self.stats.pack(side="left",fill="x",expand=True)
        footer = tk.Frame(self,bg=PANEL,padx=9,pady=7)
        footer.pack(side="bottom",fill="x")
        self.value = label(footer,"",ACCENT,10,True)
        self.value.pack(side="right")
        self.tip = label(footer,"",MUTED,9)
        self.tip.pack(side="left")
        self.view.pack(fill="both",expand=True)
        self.view.bind("<Motion>",self.motion)
        self.view.bind("<Leave>",lambda e:self.value.configure(text=""))
        self.select(PRESSURE)
        self.lift()

    def show_parts(self,data):
        parts = getattr(data,"components",None)
        if parts:
            names = {"wing":"Крыло","flap":"Закрылок"}
            self.parts.configure(text="     ·     ".join(
                f"{names[key]}   Cl {row['Cl']:.6g}   Cd {row['Cd']:.6g}" for key,row in parts.items()))
            if not self.parts.winfo_manager():
                self.parts.pack(fill="x",before=self.summary)
        else:
            self.parts.pack_forget()

    def update_fields(self,data):
        self.show_parts(data)
        self.title(f"Aero2D   ·   Поле течения   ·   {data.name}")
        self.origin.configure(text="     "+data.name)
        self.stamp.configure(text=f"Шаг {data.step:g}    ·    {len(data.speed):,} ячеек".replace(","," "))
        self.view.mesh = data
        self.tabs[YPLUS].configure(state="normal" if data.yplus is not None else "disabled",
                                   text=YPLUS if data.yplus is not None else "y⁺ нет поля")
        self.tabs[STREAM].configure(state="normal" if len(data.lines) else "disabled")
        key = self.view.field
        self.select(key if self.tabs[key]["state"]=="normal" else PRESSURE)

    def orient(self,angles):
        self.view.yaw,self.view.pitch = angles
        self.view.fit()

    def toggle(self):
        self.view.edges = not self.view.edges
        self.edges.configure(bg=ACCENT if self.view.edges else FIELD,fg=BASE if self.view.edges else TEXT)
        self.view.schedule()

    def motion(self,event):
        value = self.view.probe(event.x,event.y)
        self.value.configure(text="" if value is None else f"{self.view.units.split(' ·')[0]}  {value:.5g}")

    def slide(self,value):
        if self.view.field==SPEED:
            self.view.slice_at(float(value)*self.view.mesh.span/100)
            self.position.configure(text=f"Z = {self.view.z:.5g} м")

    def select(self,name):
        self.view.select(name)
        for key,btn in self.tabs.items():
            btn.configure(bg=ACCENT if name==key else FIELD,fg=BASE if name==key else TEXT)
        self.edges.configure(state="disabled" if name==STREAM else "normal")
        self.value.configure(text="")
        if name==SPEED:
            self.camera.pack_forget()
            self.strip.pack(before=self.summary,fill="x")
            self.position.configure(text=f"Z = {self.view.z:.5g} м")
        else:
            self.strip.pack_forget()
            self.camera.pack(side="right")
        scope = {PRESSURE:"Кинематическое давление на крыле",YPLUS:"Безразмерное расстояние до стенки",
                 SPEED:"Модуль скорости во всей области",STREAM:"Линии тока в 3D   ·   цвет по скорости в объёме"}[name]
        lo,hi = self.view.range
        self.stats.configure(text=f"  {scope}     ·     мин. {lo:.5g}     ·     макс. {hi:.5g}")
        self.tip.configure(text=("Перетаскивание — сдвиг" if name==SPEED else "ЛКМ — вращение   ·   ПКМ — сдвиг")+
                           "   ·   Колесо — масштаб   ·   Двойной щелчок — вписать")

"""Experimental single-angle half-wing dialog. Only the Tk thread touches widgets."""
import json
import os
from pathlib import Path
from queue import Queue, Empty
from threading import Thread
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from tkinter.scrolledtext import ScrolledText

from . import wing_foam as foam


class WingWindow(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app)
        self.title("3D — OpenFOAM (эксперимент)")
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.events = Queue()
        self.busy = False
        self.doc = self.shape = self.case = None
        self.ready = False
        self.values = {}
        self.buttons = []
        self.inputs = []
        frame = ttk.Frame(self, padding=10)
        frame.pack(fill="both", expand=True)

        def row():
            line = ttk.Frame(frame)
            line.pack(fill="x", pady=3)
            return line

        def button(line, label, action, enabled=lambda: True):
            widget = ttk.Button(line, text=label, command=action)
            widget.pack(side="left", padx=3)
            self.buttons.append((widget,enabled))

        def entry(line, label, key, initial, width=8):
            ttk.Label(line, text=label).pack(side="left",padx=4)
            var = self.values[key] = tk.StringVar(self, value=initial)
            field = ttk.Entry(line,textvariable=var,width=width)
            field.pack(side="left", fill="x", expand=width>20)
            self.inputs.append(field)

        ttk.Label(row(), text="Полукрыло   ·   X по хорде, Y вверх, Z по размаху   ·   Корень на Z = 0, крыло в +Z").pack(side="left")
        line = row()
        button(line, "1. Открыть STEP", self.open_file)
        ttk.Label(line,text="Тело / оболочка").pack(side="left", padx=5)
        self.body = ttk.Combobox(line, width=6, state="readonly")
        self.body.pack(side="left")
        self.body.bind("<<ComboboxSelected>>", lambda _: self.select())
        button(line, "2. Проверить / исправить", self.inspect, lambda: self.shape is not None)
        button(line, "Экспорт копии STEP", self.export, lambda: self.shape is not None)
        line = row()
        entry(line,"Допуск, мм (≤ 0,1)", "tol", ".01")
        button(line,"Сшить",self.sew,lambda: self.shape is not None and not self.ready)
        ttk.Label(line,text="Контур").pack(side="left", padx=4)
        self.loop = ttk.Combobox(line,width=5,state="readonly")
        self.loop.pack(side="left")
        button(line, "Закрыть выбранное отверстие…", self.preview, lambda: self.loop.current()>=0)
        line = row()
        entry(line,"У крыла, м","near",".06")
        entry(line,"Вдали, м","far","1")
        button(line,"3. Построить сетку",self.build,lambda: self.ready)
        line = row()
        entry(line,"α, °","angle","4")
        entry(line,"Хорда, м","chord","1")
        entry(line,"Площадь полукрыла, м²","area","2")
        button(line,"4. Рассчитать",self.solve,lambda: self.case is not None)
        ttk.Label(row(),text="simpleFoam · SST · 40 итераций · 1 процесс · U∞ = 1 м/с · ν = 10⁻⁶ м²/с · Грубая сетка для проверки запуска").pack(side="left")
        path = os.getenv("WING_FOAM","")
        if os.name == "nt" and not path:
            try:
                path = json.loads(Path(app.SETTINGS).with_name("openfoam_windows.json").read_text(encoding="utf-8"))["mingw"]
            except (OSError,ValueError,KeyError):
                pass
        line = row()
        entry(line,"OpenFOAM v2312 · "+("OpenFOAM-MSYS2.bat" if os.name=="nt" else "etc/bashrc"),"profile",path,42)
        button(line,"Обзор…",self.profile)
        self.log = ScrolledText(frame,width=90,height=17,wrap="word",state="disabled")
        self.log.pack(fill="both",expand=True,pady=5)
        self.progress = ttk.Progressbar(frame,mode="indeterminate")
        self.progress.pack(fill="x")
        for key in ("profile","near","far"):
            self.values[key].trace_add("write",self.invalidate)
        self.refresh()
        self.after(100,self.poll)

    def close(self):
        if not self.busy:
            self.destroy()

    def invalidate(self,*_):
        self.case = None
        self.refresh()

    def refresh(self):
        for widget, enabled in self.buttons:
            widget.configure(state="normal" if not self.busy and enabled() else "disabled")
        for field in self.inputs:
            field.configure(state="disabled" if self.busy else "normal")
        for combo in (self.body,self.loop):
            combo.configure(state="disabled" if self.busy else "readonly")

    def write(self,text):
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
                if callback is None:
                    self.write(value)
                    continue
                self.busy = False
                self.progress.stop()
                callback(value)
                self.refresh()
        except Empty:
            pass
        finally:
            self.after(100,self.poll)

    def profile(self):
        name = filedialog.askopenfilename(parent=self)
        if name:
            self.values["profile"].set(name)

    def open_file(self):
        path = filedialog.askopenfilename(parent=self,filetypes=[("STEP","*.step *.stp *.STEP *.STP")])
        if path:
            self.load(path)

    def load(self,path):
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
            self.body.configure(values=list(range(1,count+1)))
            self.body.current(0)
            self.select()
        self.run(read,show)

    def select(self):
        self.shape = self.doc.bodies[self.body.current()]
        self.inspect()

    def inspect(self):
        self.ready = False
        self.loop.set("")
        self.loop.configure(values=())
        self.invalidate()
        self.run(lambda: self.cad.diagnose(self.shape), self.inspected)

    def inspected(self,result):
        text,count,self.ready = result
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

    def build(self):
        root = filedialog.askdirectory(parent=self,title="Папка кейсов OpenFOAM · латиница без пробелов")
        if root:
            self.mesh(root)

    def mesh(self,root):
        self.invalidate()
        try:
            near, far = self.number("near"), self.number("far")
        except ValueError:
            self.write("Введите размеры ячеек в метрах")
            return
        profile = self.values["profile"].get()
        def ready(case):
            self.case = case
            self.write((case/"log.checkMesh").read_text(errors="replace")[-850:])
        self.run(lambda: foam.build(self.shape,root,near,far,profile,self.report),ready)

    def solve(self):
        try:
            args = [self.number(k) for k in ("angle","chord","area")]
        except ValueError:
            self.write("Проверьте угол, хорду и площадь")
            return
        profile = self.values["profile"].get()
        case,self.case = self.case,None
        def done(row):
            path = case/"log.simpleFoam"
            self.write(str(path)+"\n"+path.read_text(errors="replace")[-2100:])
            self.write(f"Cl = {row['Cl']:.7g} · Cd = {row['Cd']:.7g} · ParaView — {case/'wing.foam'}")
        self.run(lambda: foam.solve(case,profile,*args,report=self.report),done)

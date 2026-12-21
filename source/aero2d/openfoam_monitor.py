"""Read the live OpenFOAM solver log without changing the solver or its output."""
from __future__ import annotations
import csv
import math
import re
import tkinter as tk
from tkinter import ttk

_NUMBER = rb"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_AUTO = re.compile(rb"^Aero2D auto CFL: (\d+) ("+_NUMBER+rb")\s*$")
_STEP = re.compile(rb"^\s*Time\s*=\s*(" + _NUMBER + rb")\s*$")
_RESIDUAL = re.compile(rb"Solving for (Ux|Uy|Uz|p|k|omega|nuTilda),\s*Initial residual\s*=\s*(" + _NUMBER + rb")\s*,")
_P_LAST = re.compile(rb"Solving for p,\s*Initial residual\s*=\s*([^,]+),\s*Final residual\s*=\s*([^,]+),")
_CONTINUITY = re.compile(rb"continuity errors\s*:\s*sum local\s*=\s*(" + _NUMBER +
                         rb"),\s*global\s*=\s*(" + _NUMBER + rb"),\s*cumulative\s*=\s*(" + _NUMBER + rb")")
DIAGNOSTICS = ("p_last_initial", "p_last_final", "continuity_local", "continuity_global", "continuity_cumulative")
_TIME_SCALE = re.compile(rb"^(?:(?:Smoothed|Damped) flow|Flow) time scale min/max = (" + _NUMBER + rb"),\s*(" + _NUMBER + rb")")
_UMAX = re.compile(rb"^\s*max\(mag\(U\)\)\s*=\s*(" + _NUMBER +
                   rb")\s+in cell\s+(\d+)\s+at location\s*\((" + _NUMBER +
                   rb")\s+(" + _NUMBER + rb")\s+(" + _NUMBER + rb")\)(?:\s+on processor\s+(\d+))?")
FIELDS = ("Ux", "Uy", "p", "k", "omega")
_COLORS = ("#56b9ff", "#30d6bb", "#ffc15c", "#fb7f72", "#c5a2ff")


class ForceTrace:
    """Read successive records without re-scanning a growing coefficient file."""
    def __init__(self, case):
        self.directory = case/"postProcessing/aeroCoeffs"
        self.files = {}
        self.rows = {}
        self.latest = -math.inf

    def read(self, final=False):
        paths=sorted((p for p in self.directory.glob("*/*.dat")
                      if p.name in ("coefficient.dat","forceCoeffs.dat")),key=lambda path:
                     int(path.parent.name) if path.parent.name.isdigit() else -1)
        for path in paths:
            offset,pending,names = self.files.get(path,(0,b"",()))
            try:
                with path.open("rb") as f:
                    f.seek(offset)
                    data=f.read() if final else f.read(262144)
                    offset=f.tell()
            except OSError:
                continue
            if final:
                data+=b"\n"
            *lines,pending=(pending+data).split(b"\n")
            for line in lines:
                if line.startswith(b"#"):
                    cols=line[1:].split()
                    if cols[:1]==[b"Time"] and {b"Cl",b"Cd"}<=set(cols):
                        names=tuple(cols.index(x) for x in (b"Time",b"Cl",b"Cd"))
                elif names:
                    cols=line.split()
                    try:
                        t,cl,cd=(float(cols[i]) for i in names)
                    except (IndexError,ValueError):
                        continue
                    if all(map(math.isfinite,(t,cl,cd))):
                        self.rows[t]=(cl,cd)
                        self.latest=max(self.latest,t)
            self.files[path]=(offset,pending,names)


class LogResiduals:
    def __init__(self, path):
        self.path = path
        self.fields=FIELDS
        self.offset = 0
        self.pending = b""
        self.iteration = None
        self.rows = {}
        self.last = {}
        self.step_bounds = None
        self.auto_points = []
        self.completed = []
        self.diagnostics = {}
        self._diagnostic = {}
        self._last_completed = None
        self.rereads = 0
        self.reread_steps = []
        self.latest_velocity = None
        self.peak_velocity = None
        self.latest_velocity_rank = None
        self.peak_velocity_rank = None

    def velocity_summary(self):
        if self.latest_velocity is None:
            return ""
        step, value, cell, (x, y, _) = self.latest_velocity
        ps, pv, pc, (px, py, _) = self.peak_velocity
        rank = "" if self.latest_velocity_rank is None else f" [проц. {self.latest_velocity_rank}]"
        peak_rank = "" if self.peak_velocity_rank is None else f" [проц. {self.peak_velocity_rank}]"
        return (f"Макс. |U|/U∞ = {value:.4g}, ит. {step:g}, яч. {cell}{rank} (x/c={x:.4g}, y/c={y:.4g})"
                f" · пик {pv:.4g}, ит. {ps:g}, яч. {pc}{peak_rank} (x/c={px:.4g}, y/c={py:.4g})")


    def _read(self, line):
        if line.lstrip().startswith(b"ExecutionTime =") and self.iteration is not None:
            if self.iteration != self._last_completed:
                self.completed.append(self.iteration)
                self._last_completed = self.iteration
                if self._diagnostic:
                    self.diagnostics[self.iteration] = dict(self._diagnostic)
            return True
        event = _AUTO.match(line)
        if event:
            self.auto_points.append((int(event[1]),float(event[2])))
            self.iteration = None
            return True
        if b"Re-reading object fvSolution" in line:
            self.rereads += 1
            self.reread_steps.append(1+(self.iteration or getattr(self,"resume_from",None) or 0))
            return True
        scale = _TIME_SCALE.match(line)
        if scale:
            lo, hi = float(scale[1]), float(scale[2])
            if math.isfinite(lo) and math.isfinite(hi) and 0 < lo <= hi:
                self.step_bounds = lo, hi
                return True
        step = _STEP.match(line)
        if step:
            x = float(step[1])
            self.iteration = x if math.isfinite(x) and x >= 0 else None
            self._diagnostic.clear()
            return False
        if self.iteration is None:
            return False
        pressure = _P_LAST.search(line)
        if pressure:
            for field, raw in zip(DIAGNOSTICS[:2],pressure.groups()):
                try:
                    value=float(raw)
                except ValueError:
                    value=math.nan
                if math.isfinite(value) and value>=0:
                    self._diagnostic[field]=value
                else:
                    self._diagnostic.pop(field,None)
        mass = _CONTINUITY.search(line)
        if mass:
            for field, raw in zip(DIAGNOSTICS[2:],mass.groups()):
                value=float(raw)
                if math.isfinite(value):
                    self._diagnostic[field]=value
                else:
                    self._diagnostic.pop(field,None)
            return True
        umax = _UMAX.match(line)
        if umax:
            value = float(umax[1])
            xyz = tuple(float(t) for t in umax.groups()[2:5])
            if all(map(math.isfinite, (value, *xyz))) and value >= 0:
                self.latest_velocity = (self.iteration, value, int(umax[2]), xyz)
                self.latest_velocity_rank = int(umax[6]) if umax[6] is not None else None
                if self.peak_velocity is None or value > self.peak_velocity[1]:
                    self.peak_velocity = self.latest_velocity
                    self.peak_velocity_rank = self.latest_velocity_rank
                return True
        m = _RESIDUAL.search(line)
        if not m:
            return False
        field, value = m[1].decode("ascii"), float(m[2])
        if not math.isfinite(value) or value < 0:
            return False
        if field not in self.fields:
            return False
        row = self.rows.setdefault(self.iteration, {})
        if field in row:
            return False   # use the first solve per equation in that outer iteration
        row[field] = value
        self.last[field] = value
        return True

    def refresh(self, *, final=False):
        changed = False
        try:
            with self.path.open("rb") as f:
                f.seek(self.offset)
                while True:
                    block = f.read(262144)
                    self.offset = f.tell()
                    if not block:
                        break
                    *lines, self.pending = (self.pending + block).split(b"\n")
                    for line in lines:
                        changed = self._read(line) or changed
                    if not final:
                        break
        except OSError:
            return changed
        if final and self.pending:
            changed = self._read(self.pending) or changed
            self.pending = b""
        return changed

    def export(self, target):
        if self.rows:
            with target.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(("Iteration", *self.fields, *DIAGNOSTICS))
                writer.writerows((f"{x:g}", *(row.get(field, "") for field in self.fields),
                                  *(self.diagnostics.get(x,{}).get(field,"") for field in DIAGNOSTICS))
                                 for x, row in self.rows.items())


class ResidualPlot:
    def __init__(self, parent, history):
        self.history = history
        self.window = tk.Toplevel(parent)
        self.window.title("OpenFOAM — невязки по итерациям")
        self.window.geometry("730x450")
        self.window.minsize(450, 260)
        self.status = tk.StringVar(self.window, value="Ожидание невязок OpenFOAM…")
        ttk.Label(self.window, textvariable=self.status, justify="left", padding=(10, 5)).pack(anchor="w")
        legend = ttk.Frame(self.window)
        legend.pack(anchor="w", padx=8)
        self.visible = {}
        for field, color in zip(history.fields, _COLORS):
            enabled = self.visible[field] = tk.BooleanVar(self.window, value=True)
            ttk.Checkbutton(legend, text=field, variable=enabled, command=self.draw).pack(side="left")
            swatch = tk.Canvas(legend, width=14, height=12, borderwidth=0, highlightthickness=0)
            swatch.create_line(1, 6, 13, 6, fill=color, width=3)
            swatch.pack(side="left", padx=(0, 9))
        self.canvas = tk.Canvas(self.window, bg="#17202a", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=8, pady=(4, 8))
        self.canvas.bind("<Configure>", self.draw)

    def draw(self, *_):
        cv = self.canvas
        cv.delete("all")
        width, height = cv.winfo_width(), cv.winfo_height()
        if width < 100 or height < 100:
            return
        series = {}
        for field, color in zip(self.history.fields, _COLORS):
            if not self.visible[field].get():
                continue
            pairs = [(x, math.log10(row[field])) for x, row in self.history.rows.items()
                     if row.get(field, 0) > 0]
            if pairs:
                series[field] = color, pairs
        if not series:
            cv.create_text(width/2, height/2, fill="#cbd5e1",
                           text="Нет положительных значений для выбранных кривых")
            return
        x0, x1, y0, y1 = 68, width-20, height-42, 17
        end = max(self.history.rows)
        start = min(self.history.rows)
        span = max(1., end-start)
        lo = math.floor(min(min(v for _, v in p) for _, p in series.values()))
        hi = math.ceil(max(max(v for _, v in p) for _, p in series.values()))
        if hi <= lo:
            hi = lo+1
        def xp(x): return x0+(x-start)/span*(x1-x0)
        def yp(y): return y0-(y-lo)/(hi-lo)*(y0-y1)
        tick = max(1, math.ceil((hi-lo)/8))
        for y in range(lo, hi+1, tick):
            z = yp(y)
            cv.create_line(x0,z,x1,z,fill="#3a4756")
            cv.create_text(x0-7,z,text=f"1e{y:+d}",fill="#dde5ef",anchor="e")
        cv.create_line(x0,y1,x0,y0,x1,y0,fill="#cbd5e1")
        for x in sorted({round(start+i*(end-start)/5) for i in range(6)}):
            z = xp(x)
            cv.create_text(z,y0+13,text=str(x),fill="#dde5ef")
        cv.create_text((x0+x1)/2,height-10,text="Итерация OpenFOAM",fill="#dde5ef")
        # For long runs keep first/min/max/last from each x-pixel, preserving spikes.
        for color, points in series.values():
            coordinates = []
            bucket = []
            previous = None
            def flush():
                if not bucket:
                    return
                indices = {0,len(bucket)-1,min(range(len(bucket)),key=lambda i:bucket[i][1]),
                           max(range(len(bucket)),key=lambda i:bucket[i][1])}
                for i in sorted(indices):
                    x,y = bucket[i]
                    coordinates.extend((xp(x),yp(y)))
            for x,y in points:
                pixel = int(xp(x))
                if pixel != previous:
                    flush()
                    bucket = []
                    previous = pixel
                bucket.append((x,y))
            flush()
            if len(coordinates) >= 4:
                cv.create_line(*coordinates,fill=color,width=1.5)
            elif coordinates:
                x,y = coordinates
                cv.create_oval(x-2,y-2,x+2,y+2,fill=color,outline=color)

    def update(self, state):
        parts = "   ".join(f"{k}={v:.2e}" for k,v in self.history.last.items())
        if self.history.step_bounds:
            lo, hi = self.history.step_bounds
            parts += f"   Δτ: {lo:.2e}…{hi:.2e}"
        velocity = self.history.velocity_summary()
        self.status.set("\n".join(x for x in (state, parts, velocity) if x))
        self.draw()

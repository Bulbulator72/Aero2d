"""Read OpenFOAM wall forces at the same written iteration as the total coefficients."""
import csv
import math
from pathlib import Path
import re
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

_BEGIN="// Aero2D wall forces begin"
_END="// Aero2D wall forces end"
_BLOCK=re.compile(r"(?s)\n"+re.escape(_BEGIN)+r"\n.*?\n"+re.escape(_END)+r"\n")
_SAFE_NAME=re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

def _info(case):
    case=Path(case)
    path=case/"system/controlDict"
    text=path.read_text(encoding="utf-8")
    blocks=re.findall(r"(?m)^\s*aeroCoeffs\s*\{([^{}]+)\}", text)
    if len(blocks)!=1:
        raise ValueError("Разбивка Cd требует штатного блока aeroCoeffs из Aero2D.")
    coeff=blocks[0]
    def scalar(key):
        v=re.search(rf"\b{key}\s+([^;]+);",coeff)
        if not v:
            raise ValueError(f"В aeroCoeffs отсутствует {key}.")
        return float(v[1])
    def vector(key):
        v=re.search(rf"\b{key}\s*\(([^()]*)\)\s*;",coeff)
        if not v:
            raise ValueError(f"В aeroCoeffs отсутствует {key}.")
        val=tuple(map(float,v[1].split()))
        if len(val)!=3 or not all(map(math.isfinite,val)):
            raise ValueError(f"Некорректный вектор {key}.")
        return val
    if not re.search(r"\brho\s+rhoInf\s*;",coeff):
        raise ValueError("Поддерживается разбивка Cd для несжимаемого OpenFOAM.")
    direct=vector("dragDir")
    norm=math.hypot(*direct)
    if not .999999<=norm<=1.000001:
        raise ValueError("Направление сопротивления должно быть единичным вектором.")
    area,spd,rho,pref=(scalar(k) for k in ("Aref","magUInf","rhoInf","pRef"))
    center=vector("CofR")
    if not all(math.isfinite(v) and v>0 for v in (area,spd,rho)) or not math.isfinite(pref):
        raise ValueError("Некорректные опорные параметры aeroCoeffs.")
    denominator=.5*rho*spd**2*area
    if not math.isfinite(denominator) or denominator<=0:
        raise ValueError("Некорректная нормировка Cd.")
    raw=re.search(r"\bpatches\s*\(([^()]*)\)\s*;",coeff)
    names=raw[1].split() if raw else []
    boundary=(case/"constant/polyMesh/boundary").read_text(encoding="ascii")
    wall_names=set(re.findall(r"\b(\w+)\s*\{\s*type\s+wall\s*;",boundary))
    if (not names or len(set(names))!=len(names) or set(names)!=wall_names
            or not all(_SAFE_NAME.fullmatch(x) for x in names)):
        raise ValueError("Список стенок aeroCoeffs не совпадает с сеткой Aero2D.")
    return path,text,names,tuple(v/norm for v in direct),denominator,rho,pref,center

def enable_wall_drag(case):
    path,text,names,_,_,rho,pref,center=_info(case)
    text=_BLOCK.sub("\n",text)
    marker=re.search(r"(?m)^\s*functions\s*\{",text)
    if not marker:
        raise ValueError("В проекте отсутствует блок functions.")
    body=["",_BEGIN]
    for i,name in enumerate(names,1):
        obj=f"aero2dDrag_{i}"
        if re.search(rf"(?m)^\s*{obj}\s*\{{",text):
            raise ValueError("Объект разбивки Cd уже присутствует под занятым именем.")
        body.append(f"""
 {obj}
 {{
  type forces; libs ("libforces.so");
  patches ({name}); rho rhoInf; rhoInf {rho:.17g}; pRef {pref:.17g};
  CofR ({' '.join(f'{v:.17g}' for v in center)});
  log false; executeControl none; writeControl writeTime; writePrecision 14;
 }}""")
    body.extend((_END,""))
    path.write_text(text[:marker.end()]+"\n".join(body)+text[marker.end():],encoding="utf-8")

def _row_at(path,step):
    names=None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            cols=line[1:].split()
            if cols[:1]==["Time"]:
                names=cols
            continue
        vals=line.split()
        if not vals or names is None or float(vals[0])!=step:
            continue
        keys=[axis+"_"+direction for axis in ("total","pressure","viscous") for direction in "xyz"]
        values=tuple(float(vals[names.index(k)]) for k in keys)
        if not all(map(math.isfinite,values)):
            raise ValueError("В силах на стенке есть неконечные значения.")
        return values
    return None

def read_wall_drag(case,step,total_cd):
    case=Path(case)
    _,_,names,direction,qS,*_=_info(case)
    rows=[]
    for i,name in enumerate(names,1):
        files=(case/"postProcessing"/f"aero2dDrag_{i}").glob("*/force.dat")
        values=None
        for path in sorted(files):
            values=_row_at(path,step)
            if values is not None:
                break
        if values is None:
            raise ValueError(f"Нет разбивки по стенке {name} на итерации {step:g}.")
        def drag(v):
            return math.fsum(a*b for a,b in zip(v,direction))/qS
        cd,cdp,cdf=(drag(values[i:i+3]) for i in (0,3,6))
        if not math.isclose(cd,cdp+cdf,rel_tol=1e-10,abs_tol=1e-11):
            raise ValueError(f"Сумма давления и трения на {name} не совпала с её Cd.")
        rows.append(dict(wall=name,cdp=cdp,cdf=cdf,cd=cd))
    cdp,cdf,cd=(math.fsum(r[k] for r in rows) for k in ("cdp","cdf","cd"))
    error=cd-total_cd
    scale=max(1.,math.fsum(abs(r[k]) for r in rows for k in ("cdp","cdf")))
    if not math.isclose(cd,total_cd,rel_tol=2e-7,abs_tol=2e-9*scale):
        raise ValueError(f"Сумма Cd по стенкам не совпала с aeroCoeffs (разность {error:.3g}).")
    return dict(iteration=step, rows=rows, total=dict(wall="Итого",cdp=cdp,cdf=cdf,cd=cd),
                reference_cd=total_cd, difference=error)


def view_drag(app, label, breakdown):
    win=tk.Toplevel(app)
    win.title("OpenFOAM: Cd по элементам")
    win.transient(app)
    ttk.Label(win,text=f"{label}\nИтерация {breakdown['iteration']:g} · единая опорная площадь для всех элементов.",
              wraplength=680,justify="left",padding=(8,5)).pack(anchor="w")
    titles=("Элемент / стенка","Cd давления","Cd трения","Cd всего")
    keys=("wall","cdp","cdf","cd")
    cols=ttk.Treeview(win,columns=keys,show="headings",height=min(12,len(breakdown["rows"])+1))
    for k,t in zip(keys,titles):
        cols.heading(k,text=t)
        cols.column(k,width=180 if k=="wall" else 115,anchor="w" if k=="wall" else "e")
    cols.pack(fill="both",expand=True,padx=8)
    rows=breakdown["rows"]+[breakdown["total"]]
    for i,row in enumerate(rows,1):
        name=row["wall"] if i==len(rows) else f"Элемент {i} ({row['wall']})"
        cols.insert("","end",values=(name,*(f"{row[k]:.9g}" for k in keys[1:])))
    msg=f"Общий Cd OpenFOAM: {breakdown['reference_cd']:.9g} · разность с суммой: {breakdown['difference']:.2e}"
    ttk.Label(win,text=msg,padding=(8,5)).pack(anchor="w")
    btns=ttk.Frame(win,padding=6);btns.pack(fill="x")
    def save():
        out=filedialog.asksaveasfilename(parent=win,title="Экспорт Cd по элементам",defaultextension=".csv",
                                         initialfile="OpenFOAM_Cd_по_элементам.csv",filetypes=[("CSV","*.csv")])
        if not out:
            return
        try:
            with open(out,"w",encoding="utf-8-sig",newline="") as f:
                w=csv.writer(f)
                w.writerow(("iteration",*keys))
                for row in rows:
                    w.writerow((breakdown["iteration"],*(row[k] for k in keys)))
        except OSError as exc:
            messagebox.showerror("Экспорт Cd",str(exc),parent=win)
    ttk.Button(btns,text="Сохранить CSV…",command=save).pack(side="left")
    ttk.Button(btns,text="Закрыть",command=win.destroy).pack(side="right")
    return win

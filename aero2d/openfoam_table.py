"""Map OpenFOAM's single-angle coefficient sample to Aero2D's results table."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import re

import numpy as np

from .core import Polar
from .openfoam_bridge import read_coefficients, read_simplec
from .openfoam_field import field_reference
from .openfoam_turbulence import MODELS, read_model
from .openfoam_wall_drag import read_wall_drag


def _finite(value, fallback=math.nan):
    try:
        value = float(value)
    except (ValueError, TypeError, OverflowError):
        return fallback
    return value if math.isfinite(value) else fallback


def _vec(text, key, header=False):
    start = r"^#\s*" if header else r"\b"
    delimiter = r"\s*:\s*" if header else r"\s*"
    m = re.search(start+re.escape(key)+delimiter+r"\(([^()]+)\)",text,re.M)
    if not m:
        return None
    vector = [_finite(x) for x in m[1].split()]
    if len(vector)==3 and all(math.isfinite(x) for x in vector):
        return vector
    return None


def _old_csv(case):
    path = case/"aero2d-openfoam.csv"
    if not path.is_file():
        raise ValueError("В выбранной папке нет результатов OpenFOAM.")
    last = None
    with path.open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            values = {k:_finite(v) for k,v in row.items()}
            if all(math.isfinite(values.get(k,math.nan)) for k in ("Time","Cl","Cd")):
                if last is None or values["Time"] >= last["Time"]:
                    last = values
    if last is None:
        raise ValueError("В старом CSV не найдено значений Cl и Cd.")
    return last


def as_polar(case, result=None):
    path = Path(case).resolve()
    control_file = path/"system/controlDict"
    if not control_file.is_file():
        raise ValueError("Выберите папку готового расчёта Aero2D_OF_…, а не отдельный CSV.")
    control = control_file.read_text(encoding="utf-8")
    solver = re.search(r"\bapplication\s+(simpleFoam|pimpleFoam)\s*;",control)
    if not solver or "aeroCoeffs" not in control:
        raise ValueError("Выберите проект OpenFOAM, созданный в Aero2D.")
    meta_file = path/"input-aero2d.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
    last = (result or {}).get("coefficients")
    if last is None:
        try:
            last = read_coefficients(path)[-1]
        except ValueError:
            if any((path/"postProcessing/aeroCoeffs").glob("*/*.dat")):
                raise
            last = _old_csv(path)
    angle = _finite(meta.get("alpha"))
    if not math.isfinite(angle):
        drag = _vec(control,"dragDir")
        if not drag or math.hypot(drag[0],drag[1])==0:
            raise ValueError("Не найден угол атаки расчёта OpenFOAM.")
        angle = math.degrees(math.atan2(drag[1],drag[0]))
    re_number = _finite(meta.get("re_number"))
    transport = path/"constant/transportProperties"
    if not math.isfinite(re_number) and transport.is_file():
        nu = re.search(r"\bnu\s+(?:\[[^\]]+\]\s*)?([^;\s]+)\s*;",
                       transport.read_text(encoding="utf-8"))
        if nu and _finite(nu[1],0)>0:
            re_number = 1/float(nu[1])
    mach = _finite(meta.get("mach"))
    chord = _finite(meta.get("chord_input"), 1.)
    center = _vec(control,"CofR") or (.25,0.,0.)
    # Do not treat Cd(f) as friction. Align Cm with native clockwise convention
    # using the *actual* reported pitch axis, not the input alias.
    cm = math.nan
    dat = sorted((path/"postProcessing/aeroCoeffs").glob("*/*.dat"))
    if dat:
        with dat[-1].open(encoding="utf-8",errors="replace") as f:
            top = "".join(f.readline() for _ in range(13))
        axis = _vec(top,"pitchAxis",header=True)
        if axis and math.isclose(abs(axis[2]),1,abs_tol=1e-8):
            cm = -math.copysign(1, axis[2])*_finite(last.get("CmPitch"))
        center = _vec(top,"CofR",header=True) or center
    record = (float(last["Time"]),float(last["Cl"]),float(last["Cd"]))
    if not all(math.isfinite(x) for x in record):
        raise ValueError("OpenFOAM: получены нечисловые значения.")
    iteration, cl, cd = record
    mode = "LTS" if solver[1]=="pimpleFoam" else ("SIMPLEC" if read_simplec(path) else "SIMPLE")
    cfl = _finite((meta.get("pseudo_time") or {}).get("maxCo"))
    tag = f", CFL {cfl:g}" if mode=="LTS" and math.isfinite(cfl) else ""
    field_ctx = field_reference(path, iteration, angle)
    label_model=MODELS[(result or {}).get("turbulence_model") or read_model(path)][0]
    split=(result or {}).get("wall_drag")
    if split is None:
        try:
            split=read_wall_drag(path,iteration,cd)
        except (OSError,ValueError,IndexError):
            pass
    if split is not None:
        total=split["total"]
        split_note=(f"Cd давления {total['cdp']:.8g}; Cd трения {total['cdf']:.8g}. "
                    "Разбивка: «Таблица → Cd по элементам…»; используется общая опорная площадь.")
    else:
        split_note=("Cd трения недоступен для этой итерации. "
                    + (result or {}).get("wall_drag_warning","Старые проекты требуют хотя бы одного нового прогона или продолжения."))
    notes = [f"OpenFOAM {mode} ({solver[1]}), {label_model}. Последняя записанная итерация {iteration:g}.",
             "Cl и Cd перенесены без изменения. Сходимость не подтверждается автоматически.",
             split_note,
             (f"Поле течения: записанная итерация {field_ctx['step']:g}." if field_ctx else
              "Поле течения не найдено: нет записанной папки положительной итерации с U и p."),
             f"Проект OpenFOAM: {path}"]
    point = Polar(label=f"OpenFOAM · {mode}{tag} · {label_model} · {path.name}", method="openfoam",
                  mach=mach, re=re_number, alpha=np.array([angle]), cl=np.array([cl]),cd=np.array([cd]),
                  cm=np.array([cm]),cdf=np.array([split["total"]["cdf"]]) if split else None,ok=np.array([False]),notes=notes,chord_ref=chord,
                  xref=(center[0]*chord,center[1]*chord),field_ctx=field_ctx)
    return point

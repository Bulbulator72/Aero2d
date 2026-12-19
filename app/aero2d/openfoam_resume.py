"""Resume a completed Aero2D OpenFOAM run in a new case, preserving the checkpoint."""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import shutil

from .openfoam_turbulence import MODELS, read_model, checkpoint_fields

from .openfoam_bridge import (
    validate_processes, validate_cfl, validate_max_delta_t, read_max_delta_t,
    write_live_cfl, write_live_max_delta_t, _PIMPLE_MARKER, _FIXED_STEP_MARKER,
    apply_simplec, read_simplec, apply_steady_pressure_correctors,
)


@dataclass(frozen=True)
class ResumePoint:
    solver: str
    processes: int
    step: int
    cfl: float | None = None
    delta_tau: float | None = None
    fixed: bool = False
    simplec: bool = False
    model: str = "kOmegaSST"


def inspect_resume(source):
    source = Path(source)
    result = source/"aero2d-openfoam.json"
    if not result.is_file():
        raise ValueError("Выберите папку завершённого или штатно остановленного расчёта Aero2D OpenFOAM.")
    info = json.loads(result.read_text(encoding="utf-8"))
    try:
        solver, step = info["solver"], float(info["iteration"])
        ranks = validate_processes(info.get("processes",1))
    except (KeyError, TypeError, ValueError):
        raise ValueError("Не удалось определить сохранённую итерацию или число процессов.") from None
    if solver not in ("simpleFoam", "pimpleFoam") or not math.isfinite(step) or step != int(step) or step < 1:
        raise ValueError("Нужен сохранённый стационарный расчёт OpenFOAM из Aero2D.")
    step = int(step)
    control = (source/"system/controlDict").read_text(encoding="utf-8")
    if len(re.findall(r"(?m)^\s*application\s+"+solver+r"\s*;",control))!=1:
        raise ValueError("Решатель в настройках не совпадает с сохранённым результатом.")
    model=read_model(source)
    fields = checkpoint_fields(model) + (("rDeltaT",) if solver=="pimpleFoam" else ())
    proc = sorted(d.name for d in source.iterdir() if d.is_dir() and re.fullmatch(r"processor\d+",d.name))
    expected = [f"processor{i}" for i in range(ranks)] if ranks>1 else []
    if proc!=sorted(expected):
        raise ValueError("Не совпадают папки процессов. Продолжение требует исходного MPI-разбиения.")
    for root in ([source / d for d in expected] if expected else [source]):
        if not (root/"constant/polyMesh/points").is_file() or not all(
                (root/str(step)/f).is_file() and (root/str(step)/f).stat().st_size>0 for f in fields):
            raise ValueError(f"Поля итерации {step} сохранены не полностью. Проверьте проект и папки процессов.")
    if ranks>1:
        mesh_dict = (source/"system/decomposeParDict").read_text(encoding="utf-8")
        if not re.search(rf"\bnumberOfSubdomains\s+{ranks}\s*;",mesh_dict):
            raise ValueError("Число процессов в сохранённой сетке не совпадает с настройками.")
    if solver=="simpleFoam":
        return ResumePoint(solver,ranks,step,simplec=read_simplec(source),model=model)
    sol=(source/"system/fvSolution").read_text(encoding="utf-8")
    match=re.findall(_PIMPLE_MARKER,sol)
    if len(match)!=1:
        raise ValueError("Не найдены настройки псевдошага Aero2D в сохранённом проекте.")
    fixed=_FIXED_STEP_MARKER in match[0]
    value=re.findall(r"(?m)^\s*maxCo\s+([^;]+);",match[0])
    cfl=None if fixed else validate_cfl(float(value[0])) if len(value)==1 else None
    if not fixed and cfl is None:
        raise ValueError("Не найден CFL сохранённого проекта.")
    return ResumePoint(solver,ranks,step,cfl,read_max_delta_t(source),fixed,model=model)


def copy_resume_case(source, dest, point, iterations, *, cfl=None, delta_tau=None, simplec=None, pressure_correctors=None):
    """Clone static inputs and the exact saved step, without copying old logs."""
    source, dest = Path(source).resolve(), Path(dest).resolve()
    if source==dest or source in dest.parents:
        raise ValueError("Копия расчёта должна находиться вне исходной папки.")
    if inspect_resume(source)!=point:
        raise ValueError("После выбора проект изменился. Выберите его заново.")
    if type(iterations) is not int or not 1<=iterations<=100000 or point.step+iterations>999999:
        raise ValueError("Число дополнительных итераций должно быть от 1 до 100 000.")
    if cfl is not None:
        validate_cfl(cfl)
    if delta_tau is not None:
        validate_max_delta_t(delta_tau)
    if (point.solver=="simpleFoam" and (cfl is not None or delta_tau is not None)
            or point.fixed and cfl is not None):
        raise ValueError("Выбранный решатель не принимает эту настройку псевдошага.")
    if simplec is not None and point.solver!="simpleFoam":
        raise ValueError("Выбор SIMPLE/SIMPLEC доступен только для simpleFoam.")
    if pressure_correctors is not None and (point.solver!="simpleFoam" or
            type(pressure_correctors) is not int or pressure_correctors not in (1,2,3)):
        raise ValueError("1–3 поправки давления доступны только для SIMPLE/SIMPLEC.")
    end = point.step + iterations
    control=(source/"system/controlDict").read_text(encoding="utf-8")
    control, sep, functions = control.partition("\nfunctions")
    for key,val,pattern in (("startFrom","startTime",r"\w+"),("startTime",str(point.step),r"[\d.eE+\-]+"),
            ("stopAt","endTime",r"\w+"),("endTime",str(end),r"[\d.eE+\-]+"),
            ("writeInterval",str(end),r"[\d.eE+\-]+")):
        control,n=re.subn(rf"\b{key}\s+{pattern}\s*;",f"{key} {val};",control)
        if n!=1:
            raise ValueError(f"Не удалось однозначно поменять {key} в сохранённом проекте.")
    if not re.search(r"\bwriteControl\s+timeStep\s*;",control):
        raise ValueError("Поддерживаются сохранённые проекты Aero2D с шагом записи по итерациям.")
    dest.mkdir()
    try:
        for folder in ("0","constant","system"):
            shutil.copytree(source/folder,dest/folder)
        if point.processes>1:
            for i in range(point.processes):
                name=f"processor{i}"
                (dest/name).mkdir()
                for folder in ("constant",str(point.step)):
                    shutil.copytree(source/name/folder,dest/name/folder)
        else:
            shutil.copytree(source/str(point.step),dest/str(point.step))
        (dest/"system/controlDict").write_text(control+sep+functions,encoding="utf-8")
        meta=source/"input-aero2d.json"
        if meta.is_file():
            shutil.copyfile(meta,dest/meta.name)
        if simplec is not None:
            apply_simplec(dest,simplec)
        if pressure_correctors is not None:
            apply_steady_pressure_correctors(dest,pressure_correctors)
        if cfl is not None and cfl!=point.cfl:
            write_live_cfl(dest,cfl)
        if delta_tau is not None and delta_tau!=point.delta_tau:
            write_live_max_delta_t(dest,delta_tau)
        (dest/"aero2d-resume.json").write_text(json.dumps({
            "from_iteration":point.step, "additional_iterations":iterations,
            "processes":point.processes, "solver":point.solver,
        },indent=2)+"\n",encoding="utf-8")
        (dest/"flow.foam").touch()
    except Exception:
        shutil.rmtree(dest)
        raise
    return dest


def validate_resume_launch(case, solver, ranks, step):
    try:
        info=json.loads((case/"aero2d-resume.json").read_text(encoding="utf-8"))
    except (OSError,ValueError):
        raise ValueError("Для продолжения сначала создайте копию сохранённого расчёта.") from None
    if (type(step) is not int or step<1 or info.get("from_iteration")!=step
            or info.get("processes")!=ranks or info.get("solver")!=solver):
        raise ValueError("Параметры продолжения не совпадают с сохранённой копией.")
    control=(case/"system/controlDict").read_text(encoding="utf-8")
    if not (re.search(r"\bstartFrom\s+startTime\s*;",control)
            and re.search(rf"\bstartTime\s+{step}\s*;",control)):
        raise ValueError("Номер итерации для продолжения не совпадает с проектом.")

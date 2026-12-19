"""Single-process v2312 case. Only operate on a newly created case directory."""
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from . import openfoam_bridge as bridge

TEMPLATE = Path(__file__).parent/"data"/"halfwing"
PATCHES = {"wing":"wall", "symmetryRoot":"symmetryPlane", "farfield":"patch"}


def invoke(case, app, profile, extra=()):
    if os.name == "nt":
        if not profile:
            raise ValueError("Укажите OpenFOAM-MSYS2.bat в поле OpenFOAM v2312")
        root = Path(profile).expanduser().resolve()
        if root.name.lower() == "openfoam-msys2.bat":
            root = root.parent
        msys = root/"msys64"
        home = msys/"home/ofuser/OpenFOAM/OpenFOAM-v2312"
        bins = home/"platforms/win64MingwDPInt32Opt/bin"
        for required in (msys/"usr/bin/bash.exe", home/"etc/bashrc", bins/"gmshToFoam.exe",
                         bins/"checkMesh.exe", bins/"simpleFoam.exe", bins/"libforces.dll"):
            if not required.is_file():
                raise ValueError(f"Нет {required}. Укажите OpenFOAM-MSYS2.bat в поле OpenFOAM v2312")
        cmd, env = bridge.mingw_invocation(profile, app, extra=extra)
    else:
        cmd, env = bridge.command(case, app, bashrc=str(profile), extra=extra), None
    return execute(case, app, cmd, env)


def execute(case, app, cmd, env=None):
    path = case/("log."+app)
    with path.open("wb") as stream:
        result = subprocess.run(cmd, cwd=case, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                timeout=1800, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    log = path.read_text(encoding="utf-8", errors="replace")
    if result.returncode or (app != "gmsh" and not re.search(r"OPENFOAM=2312\b|Version:\s+2312\b",log)):
        hint = "Установите зависимости wing3d (gmsh)" if app == "gmsh" else "Проверьте путь OpenFOAM v2312"
        raise ValueError(f"{app} — {hint}. {path}\n{log[-1000:]}")
    return log


def patches(case, convert=False):
    path = case/"constant/polyMesh/boundary"
    text = path.read_text()
    found = {}
    def check(match):
        name, body = match.groups()
        if name not in PATCHES or name in found:
            raise ValueError(f"Недопустимый патч {name}")
        faces = re.search(r"\bnFaces\s+(\d+)\s*;", body)
        kind = re.search(r"\btype\s+(\w+)\s*;", body)
        if not faces or not int(faces[1]) or not kind:
            raise ValueError("Пустой или некорректный патч "+name)
        found[name] = int(faces[1])
        if kind[1] == PATCHES[name]:
            return match[0]
        if not convert or kind[1] != "patch":
            raise ValueError(f"Неверный тип {name} {kind[1]}")
        return match[0].replace(kind[0], "type "+PATCHES[name]+";")
    text = re.sub(r"(?m)^\s*(?!FoamFile\b)(\w+)\s*\{([^{}]*)\}", check, text)
    if found.keys() != PATCHES.keys() or not re.search(r"(?m)^\s*3\s*\(", text):
        raise ValueError("Не найдены все границы полукрыла")
    if convert:
        path.write_text(text)
    return found


def validate(log):
    volume = re.search(r"Min volume\s*=\s*([^\s]+)", log)
    cells = re.search(r"\bcells:\s+(\d+)", log)
    tets = re.search(r"tetrahedra:\s+(\d+)", log)
    if not cells or not tets or not int(cells[1]) or cells[1] != tets[1]:
        raise ValueError("Ожидается объёмная сетка из тетраэдров")
    if ("Mesh OK." not in log or "Failed " in log or not re.search(r"Number of regions:\s+1\b", log)
            or not volume or not 0 < float(volume[1].rstrip(".")) < math.inf):
        raise ValueError("Нужен успешный checkMesh, одна область и положительные объёмы. См. log.checkMesh")


def check(case, profile):
    counts = patches(case)
    validate(invoke(case, "checkMesh", profile))
    return counts


def generate(shape, parent, near=.06, far=1., margin=4., downstream=8., transition=3., report=print):
    from .wing_cad import solid, write_brep
    body = solid(shape)
    if not 0 < near <= far < math.inf:
        raise ValueError("Нужно 0 < шаг у крыла ≤ дальний шаг в метрах")
    if not (0 < margin < math.inf and 0 < downstream < math.inf and 1 < transition < math.inf):
        raise ValueError("Отступы должны быть положительными, ширина перехода больше одного дальнего шага")
    if not str(Path(parent).resolve()).isascii() or any(c.isspace() for c in str(Path(parent).resolve())):
        raise ValueError("Для OpenFOAM выберите путь латиницей без пробелов")
    case = Path(tempfile.mkdtemp(prefix="wing_", dir=parent)).resolve()
    report(str(case))
    shutil.copytree(TEMPLATE, case, dirs_exist_ok=True)
    write_brep(body, case/"wing.brep")
    report("Gmsh")
    execute(case, "gmsh", [sys.executable, str(Path(__file__).with_name("wing_mesh.py")), *map(str, (near, far, margin, downstream, transition))])
    return case


def convert(case, profile="", report=print):
    if (case/"constant/polyMesh/boundary").exists():
        # A previous conversion may have finished even if checkMesh was unavailable.
        patches(case, True)
        report(str(check(case, profile)))
        return case
    report("gmshToFoam")
    invoke(case, "gmshToFoam", profile, ("air.msh",))
    patches(case, True)
    report(str(check(case, profile)))
    return case


def build(shape, parent, near=.06, far=1., profile="", report=print):
    return convert(generate(shape, parent, near, far, report=report), profile, report)


def verify_field(path, count, components):
    text = path.read_text()
    m = re.search(r"internalField\s+nonuniform\s+List<\w+>\s+(\d+)\s*\((.*?)\)\s*;", text, re.S)
    if not m or int(m[1]) != count:
        raise ValueError(f"Нет конечного поля {path}")
    values = m[2].replace("(", " ").replace(")", " ").split()
    if len(values) != components*count or not all(math.isfinite(float(x)) for x in values):
        raise ValueError(f"Повреждено поле {path}")


def solve(case, profile="", angle=4., chord=1., area=2., report=print):
    if not (-90 < angle < 90 and 0 < chord < math.inf and 0 < area < math.inf):
        raise ValueError("Проверьте угол, хорду и площадь полукрыла")
    if (case/"log.simpleFoam").exists() or (case/"postProcessing").exists():
        raise ValueError("Этот кейс уже запускался. Постройте новую сетку.")
    check(case, profile)
    a = math.radians(angle)
    x,y = math.cos(a),math.sin(a)
    drag = f"({x:.15g} {y:.15g} 0)"
    lift = f"({-y:.15g} {x:.15g} 0)"
    control = (TEMPLATE/"system/controlDict").read_text()
    for key,value in dict(liftDir=lift, dragDir=drag, lRef=chord, Aref=area, endTime=40).items():
        control = re.sub(rf"\b{key}\s+[^;]+;", f"{key} {value};", control)
    (case/"system/controlDict").write_text(control.replace("writeInterval 25;", "writeInterval 40;"))
    velocity = (TEMPLATE/"0/U").read_text()
    (case/"0/U").write_text(re.sub(r"uniform \([^)]+\)", "uniform "+drag, velocity))
    report(f"simpleFoam SST · U = {drag} м/с · D = {drag} · L = {lift} · c = {chord} м · S/2 = {area} м²")
    log = invoke(case, "simpleFoam", profile)
    row = bridge.read_coefficients(case)[-1]
    if row["Time"] != 40 or not re.search(r"(?m)^End\s*$",log):
        raise ValueError("Расчёт прерван до шага 40")
    count = int(re.search(r"\bcells:\s+(\d+)", (case/"log.checkMesh").read_text())[1])
    for key,n in (("U",3),("p",1)):
        verify_field(case/"40"/key,count,n)
    (case/"wing.foam").touch()
    report(f"40 итераций · Cl = {row['Cl']:.7g} · Cd = {row['Cd']:.7g}\n{case/'wing.foam'}")
    return row

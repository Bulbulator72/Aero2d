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
        cmd, env = bridge.mingw_invocation(profile, app, extra=extra)
    else:
        cmd, env = bridge.command(case, app, bashrc=str(profile), extra=extra), None
    return execute(case, app, cmd, env)


def execute(case, app, cmd, env=None):
    path = case/("log."+app)
    with path.open("wb") as stream:
        result = subprocess.run(cmd, cwd=case, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                timeout=1800, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    log = path.read_text(errors="replace")
    if result.returncode:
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


def build(shape, parent, near=.06, far=1., profile="", report=print):
    from .wing_cad import solid, write_brep
    body = solid(shape)
    if not 0 < near <= far < math.inf:
        raise ValueError("Нужно 0 < шаг у крыла ≤ дальний шаг в метрах")
    if not str(Path(parent).resolve()).isascii() or any(c.isspace() for c in str(Path(parent).resolve())):
        raise ValueError("Для OpenFOAM выберите путь латиницей без пробелов")
    case = Path(tempfile.mkdtemp(prefix="wing_", dir=parent)).resolve()
    report(str(case))
    shutil.copytree(TEMPLATE, case, dirs_exist_ok=True)
    write_brep(body, case/"wing.brep")
    report("Gmsh")
    execute(case, "gmsh", [sys.executable, str(Path(__file__).with_name("wing_mesh.py")), str(near), str(far)])
    report("gmshToFoam")
    invoke(case, "gmshToFoam", profile, ("air.msh",))
    patches(case, True)
    report(str(check(case, profile)))
    return case

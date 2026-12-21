"""Experimental one-angle, low-Mach SST adapter; OpenFOAM is an external process."""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np

from .openfoam_turbulence import (SA_MODELS, SA_RC,
    DEFAULT_MODEL, configure_model, read_model, validate_inlet, fields_for, checkpoint_fields,
)


def header(kind, obj):
    return (f"FoamFile\n{{\n version 2.0;\n format ascii;\n class {kind};\n object {obj};\n}}\n")


def mesh_to_foam(m, dest, chord):
    """Extrude the exact 2D connectivity into a unit-span empty-sided mesh."""
    from .mesh_check import validate_rans_mesh
    validate_rans_mesh(m)
    dest.mkdir(parents=True, exist_ok=True)
    # Gmsh may retain isolated CAD points. They are not part of the cell topology.
    used = np.unique(np.concatenate([np.asarray(c, dtype=int) for c in m.cells]))
    remap = np.full(len(m.nodes), -1, dtype=int)
    remap[used] = np.arange(len(used))
    n = len(used)
    xy = np.asarray(m.nodes, dtype=float)[used] / chord
    internal, outer = [], []
    walls = {}
    for cells, ns, normal, tag, body in zip(
            m.face_cells, m.face_nodes, m.face_normal, m.face_tag, m.face_body, strict=True):
        lo, hi = map(int, cells)
        a, b = map(int, remap[ns])
        d = xy[b] - xy[a]
        if np.dot([d[1], -d[0]], normal) < 0:
            a, b = b, a
        if tag == 0 and hi < lo:
            lo, hi, a, b = hi, lo, b, a
        face = (lo, hi, (a, b, b+n, a+n))
        if tag == 0:
            internal.append(face)
        elif tag == 1:
            walls.setdefault(f"wall{int(body)+1}", []).append(face)
        elif tag == 2:
            outer.append(face)
        else:
            raise ValueError(f"OpenFOAM: неподдерживаемая метка грани {tag}")
    if not walls or not outer:
        raise ValueError("OpenFOAM: нужны стенки и внешняя граница.")
    caps = []
    for i, c in enumerate(m.cells):
        c = tuple(map(int, remap[list(c)]))
        caps.extend(((i, -1, c[::-1]), (i, -1, tuple(v+n for v in c))))
    internal.sort(key=lambda f: f[:2])
    groups = [(key, "wall", faces) for key, faces in sorted(walls.items())]
    groups += [("farfield", "patch", outer), ("frontAndBack", "empty", caps)]
    faces = internal + [f for _, _, chunk in groups for f in chunk]
    def listing(name, kind, count, rows):
        with (dest/name).open("w", encoding="ascii", newline="\n") as f:
            f.write(header(kind,name) + f"{count}\n(\n")
            f.writelines(row + "\n" for row in rows)
            f.write(")\n")
    listing("points","vectorField",2*n,
            (f"({x:.17g} {y:.17g} {z})" for z in (0,1) for x,y in xy))
    listing("faces","faceList",len(faces),
            (str(len(ns))+"("+" ".join(map(str,ns))+")" for _,_,ns in faces))
    listing("owner","labelList",len(faces),(str(lo) for lo,_,_ in faces))
    listing("neighbour","labelList",len(internal),(str(hi) for _,hi,_ in internal))
    start = len(internal)
    defs = []
    for key, kind, chunk in groups:
        defs.append(f"{key} {{ type {kind}; nFaces {len(chunk)}; startFace {start}; }}")
        start += len(chunk)
    listing("boundary","polyBoundaryMesh",len(defs),defs)
    return list(sorted(walls))


_VELOCITY_STANDARD = "div(phi,U) bounded Gauss linearUpwind grad(U);"
_VELOCITY_STABLE = "div(phi,U) bounded Gauss upwind;"
_RELAX_STANDARD = "relaxationFactors { fields { p 0.3; } equations { U 0.65; k 0.5; omega 0.5; } }"
_RELAX_STABLE = "relaxationFactors { fields { p 0.4; } equations { U 0.55; k 0.4; omega 0.4; } }"


def _extended_relax(s):
    f="0.5" if s==_RELAX_STANDARD else "0.4"
    return s.replace(f"omega {f};",f"omega {f}; nuTilda {f};")


def apply_numerics(case, preset):
    """Set the known Aero2D schemes and relaxation independently of the copied preset."""
    if preset not in ("standard", "stable_start", "second_order_stable_relax"):
        raise ValueError("Неизвестный режим численной схемы OpenFOAM.")
    case = Path(case)
    first_order = preset == "stable_start"
    damped = preset != "standard"
    changes = []
    for name, standard, stable, use_stable in (
        ("fvSchemes", _VELOCITY_STANDARD, _VELOCITY_STABLE, first_order),
        ("fvSolution", _RELAX_STANDARD, _RELAX_STABLE, damped),
    ):
        path = case / "system" / name
        content = path.read_text(encoding="utf-8")
        choices = [candidate for candidate in (standard, stable) if candidate in content]
        extended=False
        if not choices and name=="fvSolution":
            standard,stable=map(_extended_relax,(standard,stable))
            choices=[candidate for candidate in (standard,stable) if candidate in content]
            extended=True
        if len(choices) != 1 or content.count(choices[0]) != 1:
            raise ValueError(f"Не удалось сменить схему: нестандартный {name}. "
                             "Выберите «Как в готовом проекте» или подготовьте новый проект.")
        target = stable if use_stable else standard
        if choices[0] != target:
            changes.append((path, content.replace(choices[0], target, 1)))
    meta = case / "input-aero2d.json"
    data = json.loads(meta.read_text(encoding="utf-8")) if meta.is_file() else {}
    for path, content in changes:
        path.write_text(content, encoding="utf-8")
    data["numerics"] = {
        "preset": preset,
        "div_phi_U": "bounded Gauss upwind" if first_order else "bounded Gauss linearUpwind grad(U)",
        "relaxation": ({"p": 0.40, "U": 0.55, "k": 0.40, "omega": 0.40} if damped else
                       {"p": 0.30, "U": 0.65, "k": 0.50, "omega": 0.50}),

    }
    meta.write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")


def apply_stable_start(case):
    apply_numerics(case, "stable_start")


_APPLICATIONS = ("gmshToFoam", "checkMesh", "simpleFoam", "pimpleFoam", "decomposePar", "reconstructPar", "potentialFoam")
MPI_LAYOUTS = {1: (1, 1, 1), 2: (2, 1, 1), 4: (2, 2, 1),
               8: (4, 2, 1), 16: (4, 4, 1)}


def validate_processes(processes, auto_cfl=None):
    if type(processes) is not int or processes not in MPI_LAYOUTS:
        raise ValueError("OpenFOAM: выберите 1, 2, 4, 8 или 16 процессов.")
    if processes > 1 and auto_cfl is not None:
        raise ValueError("Параллельный OpenFOAM пока не поддерживает авто-CFL. "
                         "Отключите авто-CFL или выберите 1 процесс.")
    return processes


def prepare_decomposition(case, processes):
    # A fresh case only. Do not touch a previous parallel run.
    stale = any(p.is_dir() and re.fullmatch(r"processors?\d+(?:_\d+-\d+)?", p.name)
                for p in case.iterdir())
    if stale:
        raise ValueError("В проекте уже есть части предыдущего расчёта. Создайте новую копию проекта.")
    x, y, z = MPI_LAYOUTS[processes]
    path = case/"system/decomposeParDict"
    if path.exists():
        raise ValueError("В копии проекта уже есть decomposeParDict. Уберите его из копии, а не из исходного проекта.")
    path.write_text(header("dictionary", "decomposeParDict") +
                    f"numberOfSubdomains {processes};\nmethod simple;\n"
                    f"simpleCoeffs {{ n ({x} {y} {z}); }}\n", encoding="ascii")


def _latest_processor_time(case):
    steps = []
    for p in (case/"processor0").iterdir():
        if p.is_dir():
            try:
                val = float(p.name)
            except ValueError:
                continue
            if math.isfinite(val) and val > 0:
                steps.append((val, p.name))
    return max(steps)[1] if steps else None
_PIMPLE_BLOCK = """
// Aero2D LTS begin
PIMPLE
{{
    nOuterCorrectors 1;
    nCorrectors 2;
    nNonOrthogonalCorrectors 1;
    pRefCell 0;
    pRefValue 0;
    maxCo {cfl:.12g};
    maxDeltaT {max_delta_t:.12g};
    rDeltaTSmoothingCoeff {smoothing};
    rDeltaTDampingCoeff {damping};
}}
// Aero2D LTS end
"""
_PIMPLE_MARKER = r"(?s)\n// Aero2D LTS begin\n.*?\n// Aero2D LTS end\n"


def validate_cfl(value):
    if not math.isfinite(value) or not .05 <= value <= 20:
        raise ValueError("CFL: укажите число от 0,05 до 20. Для первого прогона попробуйте 1.")
    return value


def validate_max_delta_t(value):
    if not math.isfinite(value) or not 1e-10 <= value <= 1e4:
        raise ValueError("Δτ макс.: укажите положительное число от 1e-10 до 1e4.")
    return value


def read_max_delta_t(case):
    path = Path(case)/"system/fvSolution"
    content = path.read_text(encoding="utf-8")
    matches = re.findall(_PIMPLE_MARKER, content)
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError("В проекте несколько блоков локального шага.")
    values = re.findall(r"(?m)^\s*maxDeltaT\s+([^;]+);", matches[0])
    if len(values)!=1:
        raise ValueError("В блоке локального шага не задан однозначный maxDeltaT.")
    return validate_max_delta_t(float(values[0]))


_FIXED_STEP_MARKER = "// Aero2D fixed pseudo step"
_FIXED_STEP_MAX_CO = 1e30


def apply_lts(case, cfl, max_delta_t=None, *, fixed_step=False):
    """Configure v2312 localEuler; fixed mode uses a uniform pseudo step."""
    if fixed_step:
        if cfl is not None or max_delta_t is None:
            raise ValueError("Задайте фиксированный Δτ без CFL.")
        cfl = _FIXED_STEP_MAX_CO
    else:
        cfl = validate_cfl(cfl)
    case = Path(case)
    control, schemes, solution = (case/"system"/n for n in ("controlDict","fvSchemes","fvSolution"))
    c, s, v = (f.read_text(encoding="utf-8") for f in (control, schemes, solution))
    if max_delta_t is None:
        max_delta_t = read_max_delta_t(case)
        if max_delta_t is None:
            max_delta_t = 0.1
    max_delta_t = validate_max_delta_t(max_delta_t)
    marker = _PIMPLE_BLOCK.format(cfl=cfl, max_delta_t=max_delta_t,
                                  smoothing=1 if fixed_step else 0.02,
                                  damping=1 if fixed_step else 0.2)
    if fixed_step:
        marker = marker.replace("PIMPLE\n", _FIXED_STEP_MARKER+"\nPIMPLE\n", 1)
    count = len(re.findall(_PIMPLE_MARKER, v))
    prefix = "Псевдошаг недоступен: выберите штатный проект OpenFOAM из Aero2D."
    if count == 1 and "application pimpleFoam;" in c and "default localEuler;" in s:
        v = re.sub(_PIMPLE_MARKER, lambda _: marker, v)
    elif (count == 0 and c.count("application simpleFoam;") == 1
          and s.count("default steadyState;") == 1 and v.count("solvers {") == 1
          and not re.search(r"\bPIMPLE\s*\{",v)):
        c = c.replace("application simpleFoam;", "application pimpleFoam;", 1)
        s = s.replace("default steadyState;", "default localEuler;", 1)
        v = v.replace("solvers {", 'solvers {\n pFinal { solver GAMG; tolerance 1e-8; relTol 0; smoother GaussSeidel; }\n'
                      ' "(U|k|omega|nuTilda)Final" { solver smoothSolver; smoother symGaussSeidel; '
                      'tolerance 1e-9; relTol 0.02; }',1) + marker
    else:
        raise ValueError(prefix)
    c = re.sub(r"\brunTimeModifiable\s+false\s*;", "runTimeModifiable true;", c, count=1)
    if not re.search(r"\brunTimeModifiable\s+true\s*;",c):
        raise ValueError(prefix)
    meta = case / "input-aero2d.json"
    data = json.loads(meta.read_text(encoding="utf-8")) if meta.is_file() else {}
    for path, content in ((control,c),(schemes,s),(solution,v)):
        path.write_text(content,encoding="utf-8")
    data["pseudo_time"] = {"solver": "pimpleFoam", "scheme": "localEuler",
                           "mode": "fixed" if fixed_step else "cfl",
                           "maxCo": None if fixed_step else cfl,
                           "maxDeltaT": max_delta_t}
    meta.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")



def write_live_cfl(case, value):
    _write_live_limit(case, "maxCo", validate_cfl(value))


def write_live_max_delta_t(case, value):
    _write_live_limit(case, "maxDeltaT", validate_max_delta_t(value))


def _write_live_limit(case, key, value):
    """Atomically replace just one generated PIMPLE key."""
    path = Path(case)/"system/fvSolution"
    content = path.read_text(encoding="utf-8")
    matches = list(re.finditer(_PIMPLE_MARKER,content))
    if len(matches)!=1:
        raise ValueError("Параметры локального шага в этом проекте не найдены.")
    m = matches[0]
    if key == "maxCo" and _FIXED_STEP_MARKER in m[0]:
        raise ValueError("В режиме фиксированного Δτ управление CFL отключено.")
    changed,n = re.subn(rf"(?m)^(\s*{re.escape(key)}\s+)[^;]+;",lambda x:x[1]+f"{value:.12g};",m[0])
    if n!=1:
        raise ValueError(f"Не найдено однозначное поле {key}.")
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,
                                     prefix=".aero2d-",delete=False) as out:
        tmp = Path(out.name)
        out.write(content[:m.start()]+changed+content[m.end():])
    try:
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)

def _simple_switch(text):
    """Locate the literal top-level consistent switch inside a SIMPLE dictionary."""
    mask=re.sub(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"',
                lambda m:"".join("\n" if c=="\n" else " " for c in m[0]),text)
    blocks=list(re.finditer(r"(?m)^\s*SIMPLE\s*\{",mask))
    if not blocks:
        return None,None
    if len(blocks)!=1:
        raise ValueError("В проекте несколько блоков SIMPLE.")
    start=blocks[0].end()
    depth=0
    direct=[]
    for i,c in enumerate(mask[start:],start):
        if c=="}" and depth==0:
            break
        direct.append(c if depth==0 and c!="{" else " ")
        if c=="{":depth+=1
        if c=="}":depth-=1
    else:
        raise ValueError("Не закрыт блок SIMPLE в fvSolution.")
    switches=list(re.finditer(r"\bconsistent\s+(yes|no|true|false|on|off|1|0)\s*;","".join(direct)))
    if len(switches)>1 or (not switches and re.search(r"\bconsistent\b","".join(direct))):
        raise ValueError("Неоднозначная настройка consistent в блоке SIMPLE.")
    return start, switches[0] if switches else None


def read_simplec(case):
    text=(Path(case)/"system/fvSolution").read_text(encoding="utf-8")
    _,m=_simple_switch(text)
    return bool(m and m[1] in ("yes","true","on","1"))


def apply_simplec(case, enabled):
    """Choose stock simpleFoam coupling without changing the linear solves or relaxation."""
    if type(enabled) is not bool:
        raise ValueError("Выберите SIMPLE или SIMPLEC.")
    f=Path(case)/"system/fvSolution"
    text=f.read_text(encoding="utf-8")
    a,m=_simple_switch(text)
    if a is None:
        if not enabled:
            return
        raise ValueError("Для SIMPLEC нужен явный блок SIMPLE в fvSolution проекта.")
    if m is None:
        if not enabled:
            return
        text=text[:a]+" consistent yes;"+text[a:]
    else:
        if (m[1] in ("yes","true","on","1")) == enabled:
            return
        i,j=m.span(1)
        text=text[:a+i]+("yes" if enabled else "no")+text[a+j:]
    f.write_text(text,encoding="utf-8")


def apply_steady_pressure_correctors(case, count):
    """Override only the SIMPLE non-orthogonal correction count in a copied case."""
    if type(count) is not int or count not in (1, 2, 3):
        raise ValueError("Выберите 1, 2 или 3 поправки давления.")
    path = Path(case)/"system/fvSolution"
    text = path.read_text(encoding="utf-8")
    mask = re.sub(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"',
                  lambda m: "".join("\n" if c=="\n" else " " for c in m[0]), text)
    start, _ = _simple_switch(text)
    if start is None:
        raise ValueError("В проекте нет явного блока SIMPLE для поправок давления.")
    depth = 0
    direct = []
    for c in mask[start:]:
        if c=="}" and depth==0:
            break
        direct.append(c if depth==0 and c!="{" else " ")
        if c=="{": depth+=1
        if c=="}": depth-=1
    direct = "".join(direct)
    matches = list(re.finditer(r"\bnNonOrthogonalCorrectors\s+(\d+)\s*;", direct))
    if len(matches) != 1 or len(re.findall(r"\bnNonOrthogonalCorrectors\b",direct)) != 1:
        raise ValueError("Не удалось однозначно определить число поправок давления SIMPLE.")
    i,j = matches[0].span(1)
    path.write_text(text[:start+i]+str(count)+text[start+j:], encoding="utf-8")


def make_case(case, mesh, chord, *, alpha, re_number, mach, iterations, tu=0.1, ratio=0.1,
              stable_start=False, cfl=None, numerics=None, initial_velocity=None, max_delta_t=None, fixed_step=False, simplec=None,
              model=DEFAULT_MODEL, sa_ratio=3):
    validate_inlet(model,tu,ratio,sa_ratio)
    if model in SA_MODELS:
        tu,ratio=0.1,0.1   # the SST template is replaced before solving
    if cfl is not None:
        validate_cfl(cfl)
    if simplec and (cfl is not None or fixed_step):
        raise ValueError("SIMPLEC не использует псевдошаг.")
    if not all(math.isfinite(x) for x in (chord, alpha, re_number, mach, tu, ratio)):
        raise ValueError("OpenFOAM: проверьте числовые параметры.")
    if not (chord > 0 and re_number > 0 and 0 <= mach <= .3 and 0 < tu <= 30 and ratio > 0
            and type(iterations) is int and 1 <= iterations <= 100000):
        raise ValueError("OpenFOAM: первый режим только M ≤ 0,3, Re > 0; Tu > 0, μt/μ > 0.")
    case = Path(case).resolve()
    if not str(case).isascii() or any(c.isspace() for c in str(case)):
        raise ValueError(r"OpenFOAM: выберите папку без пробелов и кириллицы, например C:\Aero2D_cases.")
    from .sst_inlet import sst_inlet_coefficients
    k, omega = sst_inlet_coefficients(tu, ratio, re_number)
    nu = 1/re_number
    if not math.isfinite(nu*ratio) or nu*ratio <= 0:
        raise ValueError("OpenFOAM: проверьте число Рейнольдса и отношение μt/μ.")
    case.mkdir(parents=True, exist_ok=False)
    walls = mesh_to_foam(mesh, case/"constant/polyMesh", chord)
    def write(name, body, kind="dictionary"):
        p = case/name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(header(kind,p.name)+body+"\n", encoding="ascii")
    theta = math.radians(alpha)
    u, v = math.cos(theta), math.sin(theta)
    vec = f"({u:.16g} {v:.16g} 0)"
    lift = f"({-v:.16g} {u:.16g} 0)"
    def field(name, dims, value, wall, outer, kind="volScalarField"):
        bc = "".join(f" {w} {{ {wall} }}\n" for w in walls)
        write("0/"+name, f"dimensions {dims};\ninternalField uniform {value};\n"
              f"boundaryField\n{{\n{bc} farfield {{ {outer} }}\n frontAndBack {{ type empty; }}\n}}", kind)
    field("U","[0 1 -1 0 0 0 0]",vec,"type fixedValue; value uniform (0 0 0);",
          f"type freestream; freestreamValue uniform {vec}; value uniform {vec};","volVectorField")
    field("p","[0 2 -2 0 0 0 0]","0","type zeroGradient;","type freestreamPressure; freestreamValue uniform 0; value uniform 0;")
    def inlet(q):
        return f"type inletOutlet; inletValue uniform {q:.15g}; value uniform {q:.15g};"
    field("k","[0 2 -2 0 0 0 0]",f"{k:.15g}","type kqRWallFunction; value uniform 0;",inlet(k))
    field("omega","[0 0 -1 0 0 0 0]",f"{omega:.15g}",f"type omegaWallFunction; value uniform {omega:.15g};",inlet(omega))
    field("nut","[0 2 -1 0 0 0 0]",f"{nu*ratio:.15g}","type nutLowReWallFunction; value uniform 0;","type calculated; value uniform 0;")
    write("constant/transportProperties",f"transportModel Newtonian;\nnu [0 2 -1 0 0 0 0] {nu:.16g};")
    write("constant/turbulenceProperties","simulationType RAS;\nRAS { RASModel kOmegaSST; turbulence on; printCoeffs on; }")
    write("system/controlDict",f"""
application simpleFoam;
startFrom startTime; startTime 0; stopAt endTime; endTime {iterations}; deltaT 1;
writeControl timeStep; writeInterval {iterations}; purgeWrite 1; writeFormat ascii;
writePrecision 9; writeCompression off; timeFormat general; timePrecision 9; runTimeModifiable false;
functions
{{
 aeroCoeffs
 {{
  type forceCoeffs; libs ("libforces.so");
  patches ({' '.join(walls)}); rho rhoInf; rhoInf 1; pRef 0;
  magUInf 1; lRef 1; Aref 1;
  dragDir {vec}; liftDir {lift}; pitchAxis (0 0 1); CofR (0.25 0 0);
  writeControl timeStep; writeInterval 1; log false;
 }}
}}""")
    write("system/fvSchemes","""
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; }
divSchemes {
 default none;
 div(phi,U) bounded Gauss linearUpwind grad(U);
 div(phi,k) bounded Gauss upwind;
 div(phi,omega) bounded Gauss upwind;
 div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear limited 0.5; }
interpolationSchemes { default linear; }
snGradSchemes { default limited 0.5; }
wallDist { method meshWave; }
fluxRequired { default no; p; }""")
    write("system/fvSolution","""
solvers {
 p { solver GAMG; tolerance 1e-8; relTol 0.05; smoother GaussSeidel; }
 "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-9; relTol 0.05; }
}
SIMPLE { nNonOrthogonalCorrectors 1; pRefCell 0; pRefValue 0; }
relaxationFactors { fields { p 0.3; } equations { U 0.65; k 0.5; omega 0.5; } }""")
    (case/"input-aero2d.json").write_text(json.dumps(dict(
        alpha=alpha, re_number=re_number, mach=mach, tu_percent=tu, viscosity_ratio=ratio,
        iterations=iterations, cells=mesh.n_cells, chord_input=chord, model="kOmegaSST",
        chord_ref=1, speed_ref=1, span_ref=1, walls=walls, compressible=False),
        indent=2)+"\n",encoding="utf-8")
    if numerics is not None or stable_start:
        apply_numerics(case, numerics or "stable_start")
    if model!=DEFAULT_MODEL:
        configure_model(case,model,tu=tu,ratio=ratio,sa_ratio=sa_ratio)
    if cfl is not None or fixed_step:
        apply_lts(case,cfl,max_delta_t,fixed_step=fixed_step)
    elif simplec is not None:
        apply_simplec(case,simplec)
    if initial_velocity is not None:
        from .openfoam_initial import apply_initial_velocity
        apply_initial_velocity(case, initial_velocity)
    (case/"flow.foam").touch()
    return case


_SHELL = r"""
# OpenFOAM setup interprets positional arguments as configuration options.
load_foam_profile() { source "$rc"; }
if [[ -n "$1" ]]; then
    [[ -r "$1" ]] || { echo "Cannot read OpenFOAM bashrc: $1" >&2; exit 3; }
    rc="$1"; load_foam_profile || exit 3
elif ! command -v simpleFoam >/dev/null; then
    shopt -s nullglob
    for rc in /opt/openfoam*/etc/bashrc /usr/lib/openfoam/*/etc/bashrc /usr/share/openfoam/etc/bashrc; do
        load_foam_profile >/dev/null && command -v simpleFoam >/dev/null && break
    done
fi
shift
command -v "$1" >/dev/null || { echo "Missing $1. Install OpenFOAM with simpleFoam or provide its /.../etc/bashrc." >&2; exit 127; }
exec "$@"
"""


def command(case, app, *, bashrc="", distro="", processes=1, extra=()):
    """Pass paths/flags as arguments, not interpolated shell text."""
    if app not in _APPLICATIONS:
        raise ValueError("Unsupported OpenFOAM command")
    path = str(Path(case).resolve())
    prefix = []
    if os.name == "nt":
        prefix = ["wsl.exe"] + (["--distribution",distro] if distro else []) + ["--exec"]
        got = subprocess.run(prefix+["wslpath","-a",path], capture_output=True, timeout=30)
        if got.returncode or not got.stdout.strip():
            raise RuntimeError("Не удалось открыть папку WSL. Проверьте дистрибутив и путь.")
        raw = got.stdout
        path = raw.decode("utf-16le" if b"\x00" in raw else "utf-8").strip()
    live = ["-opt-switch","fileModificationSkew=0"] if app=="pimpleFoam" else []
    launch = (["mpiexec", "-n", str(processes), app, "-parallel"]
              if processes > 1 else [app])
    return prefix+["bash","-lc",_SHELL,"aero2d-openfoam",bashrc,*launch,"-case",path,*live,*extra]


# Match the launcher's bundled MSYS2 and etc/bashrc. No interactive terminal,
# user .bashrc, WSL, or shell interpolation of installation or case paths.
_MINGW_SHELL = r"""
export HOME="/home/ofuser" USER=ofuser LOGNAME=ofuser MSYSTEM=MSYS
export PATH="/usr/bin:/bin:$PATH"
unset BASH_ENV ENV
profile="/home/ofuser/OpenFOAM/OpenFOAM-v2312/etc/bashrc"
[[ -r "$profile" ]] || { echo "OpenFOAM v2312 profile not found" >&2; exit 3; }
source "$profile" || exit 3
exe="/home/ofuser/OpenFOAM/OpenFOAM-v2312/platforms/win64MingwDPInt32Opt/bin/$1.exe"
[[ -f "$exe" ]] || { echo "Missing $exe" >&2; exit 127; }
app="$1"
ranks="$2"
shift 2
if [[ "$app" == pimpleFoam ]]; then
    set -- -opt-switch fileModificationSkew=0 "$@"
fi
if [[ "$ranks" != 1 ]]; then
    mpi="$(command -v mpiexec.exe)"
    if [[ -z "$mpi" && -n "$MSMPI_BIN" ]]; then
        mpi="$(cygpath -u "$MSMPI_BIN")/mpiexec.exe"
    fi
    if [[ ! -f "$mpi" ]]; then
        mpi="$(cygpath -u "${ProgramW6432:-${ProgramFiles:-${PROGRAMFILES:-C:/Program Files}}}")/Microsoft MPI/Bin/mpiexec.exe"
    fi
    [[ -f "$mpi" ]] || { echo "Microsoft MPI launcher (mpiexec.exe) not found. Install msmpisetup.exe or verify the Microsoft MPI runtime." >&2; exit 127; }
    target="$(cygpath -aw "$exe")" || exit 3
    work="$(cygpath -aw .)" || exit 3
    export MSYS2_ARG_CONV_EXCL='*'
    exec "$mpi" -np "$ranks" -wdir "$work" "$target" -parallel -case . "$@"
fi
exec "$exe" -case . "$@"
"""


def mingw_bash(installation):
    """Only accept the layout of the supplied v2312 Windows installer."""
    root = Path(installation).expanduser().resolve()
    if root.name.lower() == "openfoam-msys2.bat":
        root = root.parent
    runtime = root / "msys64"
    bash = runtime / "usr/bin/bash.exe"
    foam = runtime / "home/ofuser/OpenFOAM/OpenFOAM-v2312"
    bins = foam / "platforms/win64MingwDPInt32Opt/bin"
    expected = (bash, foam/"etc/bashrc", bins/"checkMesh.exe", bins/"simpleFoam.exe", bins/"libforces.dll")
    if not all(p.is_file() for p in expected):
        raise ValueError("Выберите файл OpenFOAM-MSYS2.bat в папке установленного OpenFOAM v2312 MinGW. "
                         "Не выбирайте ZIP, установщик или папку Aero2D.")
    return bash


def mingw_invocation(installation, app, *, processes=1, extra=()):
    if app not in _APPLICATIONS:
        raise ValueError("Unsupported OpenFOAM command")
    env = os.environ.copy()
    # A batch file or caller can export another OpenFOAM's settings.
    for key in list(env):
        if key.upper().startswith(("WM_", "FOAM_")) or key.upper() in ("BASH_ENV", "ENV", "SHELLOPTS", "BASHOPTS"):
            env.pop(key, None)
    return [str(mingw_bash(installation)), "--noprofile", "--norc", "-c",
            _MINGW_SHELL, "aero2d-openfoam", app, str(processes), *extra], env


def copy_prepared_case(source, dest, *, stable_start=False, cfl=None, numerics=None, initial_velocity=None, max_delta_t=None, fixed_step=False, simplec=None,
                       model=None, tu=0.1, ratio=0.1, sa_ratio=3):
    """Keep the old case and history intact; start in a clean directory."""
    source, dest = Path(source), Path(dest)
    need = ("system/controlDict", "system/fvSolution", "system/fvSchemes",
            "constant/polyMesh/points", "0/U", "0/p", "0/nut", "constant/turbulenceProperties")
    if not all((source/name).is_file() for name in need):
        raise ValueError("Выберите папку Aero2D_OF_… или TEST_NACA0012 с каталогами 0, constant и system.")
    src_model=read_model(source)
    if not all((source/"0"/name).is_file() for name in checkpoint_fields(src_model)[4:]):
        raise ValueError("Начальные поля выбранной модели турбулентности не найдены.")
    if model is not None:
        validate_inlet(model,tu,ratio,sa_ratio)
    if cfl is not None:
        validate_cfl(cfl)
    elif not fixed_step and re.search(r"\bapplication\s+pimpleFoam\s*;", (source/"system/controlDict").read_text(encoding="utf-8")):
        raise ValueError("Для этого проекта выберите управление псевдошагом (CFL или Δτ) "
                         "или выберите исходную папку simpleFoam.")
    if simplec and (cfl is not None or fixed_step):
        raise ValueError("SIMPLEC не использует псевдошаг.")
    dest.mkdir(parents=False, exist_ok=False)
    for name in ("0", "constant", "system"):
        shutil.copytree(source/name, dest/name,
                        ignore=shutil.ignore_patterns("decomposeParDict") if name == "system" else None)
    if (source/"aero2d-resume.json").is_file():
        f=dest/"system/controlDict"
        f.write_text(re.sub(r"\bstartTime\s+\d+\s*;", "startTime 0;", f.read_text(encoding="utf-8"), count=1),
                     encoding="utf-8")
    if (source/"input-aero2d.json").is_file():
        shutil.copy2(source/"input-aero2d.json", dest/"input-aero2d.json")
    if numerics is not None or stable_start:
        apply_numerics(dest, numerics or "stable_start")
    if model is not None:
        configure_model(dest,model,tu=tu,ratio=ratio,sa_ratio=sa_ratio)
    if cfl is not None or fixed_step:
        apply_lts(dest,cfl,max_delta_t,fixed_step=fixed_step)
    elif simplec is not None:
        apply_simplec(dest,simplec)
    if initial_velocity is not None:
        from .openfoam_initial import apply_initial_velocity
        apply_initial_velocity(dest, initial_velocity)
    (dest/"flow.foam").touch()
    return dest


def read_coefficients(case, function="aeroCoeffs"):
    # Different releases call the file coefficient.dat or forceCoeffs.dat.
    data = {}
    for path in sorted((Path(case)/"postProcessing"/function).glob("*/*.dat")):
        names = None
        for line in path.read_text(errors="replace").splitlines():
            s = line.strip()
            if s.startswith("#"):
                cols = s[1:].split()
                if len(cols) and cols[0]=="Time" and {"Cl","Cd"} <= set(cols):
                    names = cols
            elif s and names:
                cols = s.split()
                if len(cols) == len(names):
                    row = dict(zip(names,map(float,cols)))
                    if not all(math.isfinite(row[k]) for k in ("Time","Cl","Cd")):
                        raise ValueError("OpenFOAM: получены нечисловые Cl/Cd.")
                    data[row["Time"]] = row
    if not data:
        raise ValueError("OpenFOAM не записал Cl/Cd; см. log.simpleFoam или log.pimpleFoam.")
    return [data[k] for k in sorted(data)]



def automatic_cfl_plan(initial, limit, factor, every, iterations):
    """Bounded, deterministic schedule. A target maxCo is held per block."""
    initial,limit=validate_cfl(initial),validate_cfl(limit)
    if not initial<=limit or not math.isfinite(factor) or not 1<factor<=3:
        raise ValueError("Авто-CFL: максимум не ниже начального, множитель больше 1 и не выше 3.")
    if type(every) is not int or not 5<=every<=1000 or type(iterations) is not int or iterations<1:
        raise ValueError("Авто-CFL: интервал от 5 до 1000 итераций.")
    start,value=0,initial
    plan=[]
    while start<iterations:
        end=iterations if value>=limit else min(start+every,iterations)
        plan.append((start,end,value))
        if len(plan)>32:
            raise ValueError("Авто-CFL: больше 32 этапов. Увеличьте интервал или множитель роста.")
        start,value=end,min(limit,value*factor)
    return plan


def _configure_checkpoint_block(case, original, start, end):
    content=original
    for key,value in (("startFrom","startTime"),("startTime",start),("stopAt","endTime"),
                      ("endTime",end),("writeInterval",end),("writePrecision",17),("purgeWrite",0)):
        # Each control belongs to the top-level dictionary; the first writeInterval
        # controls field snapshots, not the coefficient function's sampling.
        content,n=re.subn(r"\b"+key+r"\s+[^;]+;",f"{key} {value};",content,count=1)
        if n!=1:
            raise ValueError(f"Авто-CFL: в controlDict не найдено поле {key}.")
    if not re.search(r"\bdeltaT\s+1\s*;",content) or not re.search(r"\bwriteControl\s+timeStep\s*;",content):
        raise ValueError("Авто-CFL: требуются настройки проекта, созданного Aero2D.")
    (case/"system/controlDict").write_text(content,encoding="utf-8")


def _with_checkpoints(case, log, plan, call, stop=None):
    control=case/"system/controlDict"
    original=control.read_text(encoding="utf-8")
    completed=[]
    # The previously prepared parts never run in-place; keep source results safe.
    if any((case/str(end)).exists() for _,end,_ in plan):
        raise ValueError("Авто-CFL: запустите расчёт в новой копии проекта.")
    (case/"aero2d-openfoam-auto-cfl.json").write_text(json.dumps({
        "plan":[{"first_iteration":a+1,"last_iteration":b,"maxCo":c} for a,b,c in plan],
    },indent=2)+"\n",encoding="utf-8")
    try:
        for start,end,val in plan:
            if completed and stop and stop.wants_end:
                break
            _configure_checkpoint_block(case,original,start,end)
            write_live_cfl(case,val)
            log.write(f"\nAero2D auto CFL: {start+1} {val:.12g}\n".encode("ascii"))
            log.flush()
            ret=call()
            if ret.returncode or (stop and stop.wants_end):
                return ret
            fields=("U","p","k","omega","nut","phi","rDeltaT","uniform/time")
            if not all((case/str(end)/f).is_file() for f in fields):
                raise RuntimeError(f"Авто-CFL: неполная контрольная точка на итерации {end}.")
            completed.append(end)
            # Only remove snapshots created and verified in this clean run; retain
            # the newest two in case one needs to be inspected or resumed later.
            if len(completed)>2:
                shutil.rmtree(case/str(completed[-3]))
        return ret
    finally:
        control.write_text(original,encoding="utf-8")
        write_live_cfl(case,plan[0][2])

def run_case(case, *, bashrc="", distro="", mingw="", solver="simpleFoam", auto_cfl=None, residual_stop=None, manual_stop=None, processes=1, report=lambda x: None, timeout=7200, resume_from=None, live_interval=None):
    case = Path(case).resolve()
    if solver not in ("simpleFoam","pimpleFoam"):
        raise ValueError("Unsupported OpenFOAM solver")
    processes=validate_processes(processes, auto_cfl)
    control_path = case/"system/controlDict"
    if not re.search(r"\bapplication\s+"+solver+r"\s*;", control_path.read_text(encoding="utf-8")):
        raise ValueError(f"Настройки проекта не соответствуют выбранному решателю {solver}.")
    if resume_from is not None:
        from .openfoam_resume import validate_resume_launch
        validate_resume_launch(case,solver,processes,resume_from)
        if auto_cfl is not None:
            raise ValueError("Для продолжения используется сохранённый CFL без нового авторазгона.")
    plan=None
    if auto_cfl is not None:
        if solver!="pimpleFoam":
            raise ValueError("Авто-CFL требует локального псевдошага OpenFOAM.")
        if _FIXED_STEP_MARKER in (case/"system/fvSolution").read_text(encoding="utf-8"):
            raise ValueError("Авто-CFL недоступен при фиксированном Δτ.")
        match=re.search(r"\bendTime\s+([1-9][0-9]*)\s*;",control_path.read_text(encoding="utf-8"))
        if not match:
            raise ValueError("Авто-CFL: не найден лимит итераций OpenFOAM.")
        plan=automatic_cfl_plan(iterations=int(match[1]),**auto_cfl)
    model=read_model(case)
    algorithm=("SIMPLEC" if read_simplec(case) else "SIMPLE") if solver=="simpleFoam" else "PIMPLE"
    from .openfoam_initial import enable_velocity_monitor
    from .openfoam_wall_drag import enable_wall_drag, read_wall_drag
    enable_velocity_monitor(case)
    wall_drag_warning=None
    try:
        enable_wall_drag(case)
    except (ValueError,OSError) as exc:
        wall_drag_warning=str(exc)
    if mingw:
        bash = mingw_bash(mingw)
        if solver == "pimpleFoam":
            exe = (bash.parents[2] / "home/ofuser/OpenFOAM/OpenFOAM-v2312/"
                   "platforms/win64MingwDPInt32Opt/bin/pimpleFoam.exe")
            if not exe.is_file():
                raise RuntimeError("В установленном OpenFOAM v2312 MinGW не найден pimpleFoam.exe.")
        if os.name == "nt":
            bins = (bash.parents[2] / "home/ofuser/OpenFOAM/OpenFOAM-v2312/"
                    "platforms/win64MingwDPInt32Opt/bin")
            system = Path(os.environ.get("SystemRoot") or r"C:\Windows") / "System32"
            if ((pstream := bins/"libPstream.dll").is_file()
                    and b"msmpi.dll\0" in pstream.read_bytes().lower()
                    and not (system/"msmpi.dll").is_file()
                    and not (bins/"msmpi.dll").is_file()):
                raise RuntimeError("В установленной сборке требуется Microsoft MPI, даже для одного процесса. "
                                   "Запустите msmpisetup.exe из второй части офлайн-комплекта.")
        control = case/"system/controlDict"
        old = control.read_bytes()
        new = old.replace(b'"libforces.so"', b'"libforces.dll"').replace(
            b'"libfieldFunctionObjects.so"', b'"libfieldFunctionObjects.dll"')
        if old != new:
            control.write_bytes(new)
    from .openfoam_sarc import configure_plugin
    configure_plugin(case, model == SA_RC, mingw=bool(mingw))
    live_warning = None
    from .openfoam_live import configure as configure_live
    try:
        # Sampling is optional and uses its own output directory, not checkpoint times.
        live_bin = ((bash.parents[2] / "home/ofuser/OpenFOAM/OpenFOAM-v2312/"
                     "platforms/win64MingwDPInt32Opt/bin") if mingw else None)
        configure_live(case, live_interval, windows_libs=live_bin)
    except (OSError, ValueError) as exc:
        if live_interval is not None:
            live_warning = str(exc)
    if live_warning:
        report("liveFieldUnavailable:" + live_warning)
    stop=None
    if residual_stop is not None or manual_stop is not None:
        from .openfoam_stop import ResidualStop
        stop=ResidualStop(case,solver,*(residual_stop or (None,None)),manual_stop=manual_stop,fields=fields_for(model))
    t0 = time.monotonic()
    stage_seconds = {}
    manual = False
    if processes > 1 and resume_from is None:
        prepare_decomposition(case, processes)
    stages = ("checkMesh",)
    if processes > 1 and resume_from is None:
        stages += ("decomposePar",)
    stages += (solver,)
    if processes > 1:
        stages += ("reconstructPar",)
    for app in stages:
        if app == "reconstructPar":
            latest = _latest_processor_time(case)
            if latest is None:
                continue
        report(app)
        stage_started=time.monotonic()
        logfile=case/("log."+app)
        opts = {}
        extra = (["-fileHandler","uncollated"] if processes > 1 and app != "checkMesh" else [])
        if app == "reconstructPar":
            extra += ["-latestTime"]
        ranks = processes if app == solver else 1
        if mingw:
            argv, env = mingw_invocation(mingw, app, processes=ranks, extra=extra)
            opts.update(cwd=case, env=env)
            if os.name == "nt":
                opts["creationflags"] = subprocess.CREATE_NO_WINDOW
        else:
            argv = command(case,app,bashrc=bashrc,distro=distro,processes=ranks,extra=extra)
        with logfile.open("wb") as f:
            def call():
                if stop and app==solver:
                    flags=["-opt-switch","fileModificationSkew=0"] if solver=="simpleFoam" else []
                    return stop.run(argv+flags,f,timeout,opts)
                return subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, timeout=timeout, **opts)
            done=_with_checkpoints(case,f,plan,call,stop) if plan and app==solver else call()
        with logfile.open("rb") as f:
            f.seek(max(0,logfile.stat().st_size-32768))
            tail=f.read().decode("utf-8",errors="replace")
        if (done.returncode or (app == "checkMesh" and
                                ("Mesh OK." not in tail or re.search(r"Failed\s+[1-9]\d*\s+mesh checks",tail)))):
            hint = ("\nЕсли Windows сообщает, что не найдена msmpi.dll, установите msmpisetup.exe "
                    "из второй части комплекта." if mingw and
                    (done.returncode & 0xffffffff == 0xc0000135 or "msmpi.dll" in tail.lower()) else "")
            raise RuntimeError(f"{app}: не завершено (код {done.returncode})."
                               f"{hint}\n{tail[-1600:]}\n{logfile}")
        stage_seconds[app]=time.monotonic()-stage_started
        if app == solver:
            manual=stop is not None and stop.manual
            if processes > 1:
                with logfile.open("r",encoding="utf-8",errors="replace") as stream:
                    head=stream.read(16384)
                if not re.search(r"(?m)^\s*nProcs\s*:\s*"+str(processes)+r"\s*$",head):
                    raise RuntimeError(f"OpenFOAM не подтвердил запуск на {processes} процессах. {logfile}")
        if app == "reconstructPar" and not all(
                (case/latest/name).is_file() for name in ("U","p")):
            raise RuntimeError(f"Поля параллельного запуска не собраны на итерации {latest}. {logfile}")
    rows=read_coefficients(case)
    last=rows[-1]
    if resume_from is not None:
        if rows[0]["Time"]!=resume_from+1 or last["Time"]<=resume_from:
            raise RuntimeError("OpenFOAM не подтвердил продолжение с выбранной итерации.")
        if not (case/format(last["Time"],"g")/"p").is_file():
            raise RuntimeError("Не найдено новое сохранённое поле давления OpenFOAM.")
    met=stop is not None and stop.hit is not None
    if plan and not (met or manual) and (len(rows)!=plan[-1][1] or last["Time"]!=plan[-1][1]):
        raise RuntimeError(f"Авто-CFL: история коэффициентов неполная. См. {case/'log.pimpleFoam'}.")
    tail=rows[-30:]
    res=dict(solver=solver, algorithm=algorithm, turbulence_model=model, coefficients=last, iteration=last["Time"],Cl=last["Cl"],Cd=last["Cd"],seconds=time.monotonic()-t0,
             processes=processes, stage_seconds=stage_seconds, samples=len(rows),
             tail_count=len(tail),delta_Cl=max(r["Cl"] for r in tail)-min(r["Cl"] for r in tail),
             delta_Cd=max(r["Cd"] for r in tail)-min(r["Cd"] for r in tail))
    if resume_from is not None:
        res["resumed_from"]=resume_from
    if manual:
        fields=checkpoint_fields(model)
        snapshot=case/format(last["Time"], "g")
        if not all((snapshot/name).is_file() for name in fields):
            raise RuntimeError(f"OpenFOAM остановился, но не записал поля итерации {last['Time']:g}. "
                               f"Проверьте журнал {case/('log.'+solver)}.")
        res["manual_stop"]=True
    if residual_stop is not None:
        limit_match=re.search(r"\bendTime\s+([0-9.]+)\s*;",control_path.read_text(encoding="utf-8"))
        limit=float(limit_match[1]) if limit_match else last["Time"]
        res["residual_stop"]={"threshold":stop.threshold,"hold":stop.hold,
                              "met_at":stop.hit,"ended_early":met and last["Time"]<limit,
                              "requested":stop.requested}
        if stop.force_limits:
            res["residual_stop"]["force_limits"]=dict(zip(("Cl","Cd"),stop.force_limits))
            if stop.force_at_hit is not None:
                res["residual_stop"]["force_spans_at_hit"]=dict(zip(("Cl","Cd"),stop.force_at_hit))
    if wall_drag_warning is None:
        try:
            res["wall_drag"]=read_wall_drag(case,last["Time"],last["Cd"])
        except (ValueError,OSError,IndexError) as exc:
            wall_drag_warning=str(exc)
    if wall_drag_warning:
        res["wall_drag_warning"]=wall_drag_warning
    if live_warning:
        res["live_field_warning"]=live_warning
    (case/"aero2d-openfoam.json").write_text(json.dumps(res,indent=2)+"\n",encoding="utf-8")
    return res

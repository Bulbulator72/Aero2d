"""Serial or MPI v2312 case. Only operate on a newly created case directory."""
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


def invoke(case, app, profile, extra=(), *, feed=None, processes=1):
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
        cmd, env = bridge.mingw_invocation(profile, app, extra=extra, processes=processes)
    else:
        cmd, env = bridge.command(case, app, bashrc=str(profile), extra=extra, processes=processes), None
    suffix = ".full" if "-allGeometry" in extra else ".yPlus" if "-postProcess" in extra else ""
    if app=="checkMesh" and "-writeSets" in extra:
        suffix = ".cellSet"
    return execute(case, app, cmd, env, suffix, feed)


def execute(case, app, cmd, env=None, suffix="", feed=None):
    path = case/("log."+app+suffix)
    with path.open("wb") as stream:
        options = dict(cwd=case, env=env, stdout=stream, stderr=subprocess.STDOUT,
                       creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        if feed is None:
            result = subprocess.run(cmd, timeout=1800, **options)
        else:
            with path.open("rb") as reader, subprocess.Popen(cmd, **options) as result:
                try:
                    while result.poll() is None:
                        try:
                            result.wait(timeout=.25)
                        except subprocess.TimeoutExpired:
                            pass
                        feed(reader.read().decode("ascii",errors="replace"))
                    feed(reader.read().decode("ascii",errors="replace")+"\n")
                except BaseException:
                    result.kill()
                    raise
    log = path.read_text(encoding="utf-8", errors="replace")
    if result.returncode or (app != "gmsh" and not re.search(r"OPENFOAM=2312\b|Version:\s+2312\b",log)):
        hint = "Проверьте путь OpenFOAM v2312"
        if app == "gmsh":
            hint = "Проверьте установку Gmsh"
            for line in reversed(log.splitlines()):
                if line.startswith("ValueError:"):
                    hint = line.split(":",1)[1].strip()
                    break
        elif "mpiexec" in log.lower():
            hint = "Проверьте установку Microsoft MPI (Windows) или MPI OpenFOAM (Linux). Для последовательного запуска укажите 1 процесс"
        elif "OPENFOAM=2312" in log:
            hint = "Ошибка выполнения, см. журнал"
        raise ValueError(f"{app} — {hint}. {path}\n{log[-1000:]}")
    return log


def paired_block(case):
    import numpy as np
    if (case/"cblock.npz").is_file():
        with np.load(case/"cblock.npz") as data:
            return "flap" in data
    return False


def patches(case, convert=False):
    expected = dict(PATCHES,flap="wall") if paired_block(case) else PATCHES
    path = case/"constant/polyMesh/boundary"
    text = path.read_text()
    found = {}
    def check(match):
        name, body = match.groups()
        if name not in expected or name in found:
            raise ValueError(f"Недопустимый патч {name}")
        faces = re.search(r"\bnFaces\s+(\d+)\s*;", body)
        kind = re.search(r"\btype\s+(\w+)\s*;", body)
        if not faces or not int(faces[1]) or not kind:
            raise ValueError("Пустой или некорректный патч "+name)
        found[name] = int(faces[1])
        if kind[1] == expected[name]:
            return match[0]
        if not convert or kind[1] != "patch":
            raise ValueError(f"Неверный тип {name} {kind[1]}")
        return match[0].replace(kind[0], "type "+expected[name]+";")
    text = re.sub(r"(?m)^\s*(?!FoamFile\b)(\w+)\s*\{([^{}]*)\}", check, text)
    if found.keys() != expected.keys() or not re.search(rf"(?m)^\s*{len(expected)}\s*\(", text):
        raise ValueError("Не найдены все границы полукрыла")
    if convert:
        path.write_text(text)
    return found


def validate(log, *, swept=False):
    volume = re.search(r"Min volume\s*=\s*([^\s]+)", log)
    cells = re.search(r"\bcells:\s+(\d+)", log)
    primary = "hexahedra" if swept else "tetrahedra"
    primary_count = re.search(primary+r":\s+(\d+)", log)
    match = re.search(r"\bprisms:\s+(\d+)", log)
    prisms = int(match[1]) if match else 0
    if not cells or not primary_count or not int(primary_count[1]) or int(cells[1]) != int(primary_count[1])+prisms:
        raise ValueError("Ожидаются гексаэдры и призмы" if swept else "Ожидаются тетраэдры с возможным слоем призм")
    if ("Mesh OK." not in log or "Failed " in log or not re.search(r"Number of regions:\s+1\b", log)
            or not volume or not 0 < float(volume[1].rstrip(".")) < math.inf):
        raise ValueError("Нужен успешный checkMesh, одна область и положительные объёмы. См. log.checkMesh")
    return int(primary_count[1]), prisms


def small_determinants(log):
    m = re.search(r"Cells with small determinant .*number of cells:\s*(\d+)",log)
    return int(m[1]) if m else 0


def interpolation_weight(log):
    m = re.search(r"Face interpolation weight\s*:\s*minimum:\s*([0-9.eE+-]+)",log)
    if not m or not 0 <= float(m[1]) <= 1:
        raise ValueError("Нет корректного веса интерполяции в log.checkMesh.full")
    return float(m[1])


def validate_layers(log):
    # The optional full check flags high aspect ratio prisms even on planar walls.
    # Report that criterion separately. Every other failure blocks the solve.
    weight = interpolation_weight(log)
    if "Faces with small interpolation weight" in log or weight < .05:
        raise ValueError(f"Малый вес интерполяции {weight:.4g}. Проверьте переход от призм к тетраэдрам. "
                         "Увеличьте число рядов или уменьшите шаг у крыла.")
    if small_determinants(log) and re.search(r"Failed 1 mesh checks?\.", log):
        return
    if "Mesh OK." not in log or "Failed " in log:
        raise ValueError("Не пройдена расширенная проверка. См. log.checkMesh.full")


def check(case, profile):
    counts = patches(case)
    import numpy as np
    swept = (case/"cblock.npz").exists()
    primary_count, prisms = validate(invoke(case, "checkMesh", profile),swept=swept)
    if swept:
        with np.load(case/"cblock.npz") as data:
            if (primary_count!=data["hexes"] or not prisms or prisms!=data["prisms"]
                    or any(data[k]!=v for k,v in counts.items())):
                raise ValueError("После импорта изменился состав C-блока")
        validate_layers(invoke(case,"checkMesh",profile,("-allGeometry",)))
        return counts
    with np.load(case/"preview.npz") as data:
        rows = len(data["heights"]) if "heights" in data else 0
        if (len(data["cells"]) != primary_count or len(data["wall"]) != counts["wing"]
                or rows*counts["wing"] != prisms or (len(data["prisms"]) if "prisms" in data else 0) != prisms):
            raise ValueError("Число ячеек или граней крыла после импорта отличается от сетки Gmsh")
    if prisms:
        validate_layers(invoke(case, "checkMesh", profile, ("-allGeometry",)))
    return counts


def generate(shape, parent, near=.06, far=1., margin=4., downstream=8., transition=3., report=print,
             *, layers=0, first=.0008, growth=1.2, leading=1., trailing=1., tip=1.,
             wake=0., length=1., width=.06, match=False, cylinder=False):
    from .wing_refine import validate as validate_targets, stations, matched_size
    local = validate_targets(leading,trailing,tip,wake,length,width,match)
    if wake and not cylinder and length>downstream:
        raise ValueError("Длина сгущения следа больше отступа за крылом")
    from .wing_layers import levels
    heights = levels(layers, first, growth)
    from .wing_cad import solid, write_brep, surface
    paired = isinstance(shape,tuple)
    if paired and (len(shape)!=2 or local):
        raise ValueError("Для пары тел отключите локальное сгущение кнопкой «Сбросить»")
    body = solid(shape[0] if paired else shape)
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
    if paired:
        write_brep(solid(shape[1]), case/"flap.brep")
    if local:
        import numpy as np
        np.save(case/"stations.npy",stations(surface(body)))
    if layers and match:
        report(f"Шаг у крыла после согласования с призмами {matched_size(near,heights):.5g} м")
    report("Gmsh")
    args = (near, far, margin, downstream, transition, layers, first, growth,
            leading, trailing, tip, wake, length, width, int(match), int(cylinder))
    execute(case, "gmsh", [sys.executable, str(Path(__file__).with_name("wing_mesh.py")), *map(str,args)])
    return case


def convert(case, profile="", report=print):
    if (case/"constant/polyMesh/boundary").exists():
        # A previous conversion may have finished even if checkMesh was unavailable.
        patches(case, True)
        report(str(check(case, profile)))
        return case
    report("gmshToFoam")
    import numpy as np
    with np.load(case/"preview.npz") as data:
        args = ("-keepOrientation","air.msh") if ("prisms" in data and len(data["prisms"])) else ("air.msh",)
    invoke(case, "gmshToFoam", profile, args)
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


def wall_yplus(log):
    m = re.search(r"patch wing y\+\s*:\s*min = ([^,]+), max = ([^,]+), average = (\S+)", log)
    if not m:
        raise ValueError("Нет статистики y+ стенки wing")
    low, high, mean = map(float,m.groups())
    if not 0 <= low <= mean <= high < math.inf:
        raise ValueError("Некорректная статистика y+ стенки wing")
    return f"y⁺ крыла   {low:.3g}–{high:.3g}   ·   среднее {mean:.3g}"


def split_walls(case):
    """Add the second no-slip wall and clone the same force reference twice."""
    for name in ("U","p","k","omega","nut"):
        path = case/"0"/name
        text = path.read_text()
        wing = re.search(r"(?m)^ wing (\{[^{}]*\})",text)
        if not wing:
            raise ValueError(f"Не найдены условия wing для {name}")
        path.write_text(text[:wing.end()]+"\n flap "+wing[1]+text[wing.end():])
    path = case/"system/controlDict"
    control = path.read_text()
    block = re.search(r"aeroCoeffs\s*\{[^{}]*\}",control)[0]
    total = block.replace("(wing)","(wing flap)")
    parts = [block.replace("aeroCoeffs",name+"Coeffs").replace("(wing)",f"({name})")
             for name in ("wing","flap")]
    path.write_text(control.replace(block,"\n ".join([total,*parts])))



def configure_sa(case, nu, nut, sa_ratio, pair):
    nt = nu*sa_ratio
    walls = ("wing","flap") if pair else ("wing",)
    bc = "".join(f" {name} {{ type fixedValue; value uniform 0; }}\n" for name in walls)
    (case/"0/nuTilda").write_text(bridge.header("volScalarField","nuTilda") +
        f"dimensions [0 2 -1 0 0 0 0];\ninternalField uniform {nt:.15g};\nboundaryField\n{{\n"
        +bc+f" farfield {{ type inletOutlet; inletValue uniform {nt:.15g}; value uniform {nt:.15g}; }}\n"
        " symmetryRoot { type symmetryPlane; }\n}\n", encoding="ascii")
    path = case/"0/nut"
    path.write_text(path.read_text().replace("nutkWallFunction","nutLowReWallFunction")
                    .replace("internalField uniform 1e-07;",f"internalField uniform {nut:.15g};"))
    for name in ("k","omega"):
        (case/"0"/name).unlink()
    path = case/"constant/turbulenceProperties"
    path.write_text(path.read_text().replace("RASModel kOmegaSST;","RASModel SpalartAllmaras;"))
    path = case/"system/fvSchemes"
    path.write_text(path.read_text().replace("div(phi,k) bounded Gauss upwind;","div(phi,nuTilda) bounded Gauss upwind;")
                    .replace(" div(phi,omega) bounded Gauss upwind;\n",""))
    path = case/"system/fvSolution"
    path.write_text(path.read_text().replace("(U|k|omega)","(U|nuTilda)")
                    .replace("k 0.5; omega 0.5;","nuTilda 0.5;"))


def initialize_potential(case, profile, count, report):
    from .wing_run import internal_field
    sol = case/"system/fvSolution"
    original = sol.read_text()
    path = case/"0/U"
    velocity = path.read_text()
    if os.name=="nt":
        binary = bridge.mingw_bash(profile).parents[2]/"home/ofuser/OpenFOAM/OpenFOAM-v2312/platforms/win64MingwDPInt32Opt/bin/potentialFoam.exe"
        if not binary.is_file():
            raise ValueError("В установленном OpenFOAM нет potentialFoam.exe. Выберите равномерное начальное поле.")
    try:
        sol.write_text(original.replace("solvers {","solvers {\n Phi { solver GAMG; tolerance 1e-8; relTol 0; smoother GaussSeidel; }")
                       +"\npotentialFlow { nNonOrthogonalCorrectors 3; }\n")
        log = invoke(case,"potentialFoam",profile,("-initialiseUBCs","-noFunctionObjects"))
        if not re.search(r"(?m)^End\s*$",log):
            raise ValueError("potentialFoam не завершился штатно. См. log.potentialFoam.")
        field = internal_field(path,count,3)
        if "nonuniform" not in field:
            raise ValueError("potentialFoam не записал пространственно изменяющееся поле U.")
    finally:
        sol.write_text(original)
        path.write_text(velocity)
        for name in ("phi","Phi"):
            (case/"0"/name).unlink(missing_ok=True)
    path.write_text(re.sub(r"(?m)^internalField\s+[^;]+;",lambda _:field,velocity))
    report("Инициализация · potentialFoam, внутреннее поле U передано в simpleFoam; условия на границах сохранены")


def components(case,total):
    parts = {name:bridge.read_coefficients(case,name+"Coeffs")[-1] for name in ("wing","flap")}
    if any(row["Time"]!=total["Time"] for row in parts.values()):
        raise ValueError("Разные шаги записи сил крыла и закрылка")
    for key in ("Cl","Cd"):
        values = [r[key] for r in parts.values()]
        if abs(sum(values)-total[key])>2e-12*max(1.,sum(map(abs,values))):
            raise ValueError(f"Вклады крыла и закрылка не дают суммарный {key}")
    return parts


def solve(case, profile="", angle=4., chord=1., area=2., report=print, *, settings=None, feed=None, seed=None, controls=None):
    from .wing_run import Conditions
    settings = settings or Conditions(re=chord*1e6)
    speed,nu,k,nut,omega = settings.flow(chord)
    steps = int(settings.steps)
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
    for key,value in dict(liftDir=lift, dragDir=drag, lRef=chord, Aref=area, magUInf=speed, endTime=steps).items():
        control = re.sub(rf"\b{key}\s+[^;]+;", f"{key} {value};", control)
    (case/"system/controlDict").write_text(control.replace("writeInterval 25;", f"writeInterval {int(settings.interval or steps)};\npurgeWrite 3;"))
    velocity = (TEMPLATE/"0/U").read_text()
    u = f"({speed*x:.15g} {speed*y:.15g} 0)"
    (case/"0/U").write_text(re.sub(r"uniform \([^)]+\)", "uniform "+u, velocity))
    prop = "constant/transportProperties"
    (case/prop).write_text((TEMPLATE/prop).read_text().replace("1e-06;",f"{nu:.15g};"))
    pair = paired_block(case)
    if pair:
        split_walls(case)
    if settings.model=="SpalartAllmaras":
        configure_sa(case,nu,nut,settings.sa_ratio,pair)
    else:
        for name,old,value in (("k","1.5e-06",k),("omega","15",omega),("nut","1e-07",nut)):
            path = case/"0"/name
            path.write_text(path.read_text().replace(f"uniform {old};",f"uniform {value:.15g};"))
    bridge.apply_simplec(case,settings.algorithm=="SIMPLEC")
    report(f"simpleFoam {settings.algorithm} · {settings.model} · Re {settings.re:g} · M {settings.mach:g} · U = {u} м/с · ν {nu:.6g} м²/с · D = {drag} · L = {lift} · c = {chord} м · S/2 = {area} м²")
    from .wing_run import integrate, seed_fields
    count = int(re.search(r"\bcells:\s+(\d+)", (case/"log.checkMesh").read_text())[1])
    if seed is not None:
        seed_fields(case,seed,count,settings.model)
        report(f"Старт от полей {seed}")
    elif settings.initialization=="potential":
        initialize_potential(case,profile,count,report)
    else:
        report("Инициализация · равномерное набегание")
    row = integrate(case, profile, settings, feed, controls, report)
    if pair:
        row["components"] = components(case,row)
        for name,part in row["components"].items():
            report(f"{name} · Cl = {part['Cl']:.8g} · Cd = {part['Cd']:.8g}")
    steps = int(row["Time"])
    for key,n in (("U",3),("p",1)):
        verify_field(case/str(steps)/key,count,n)
    (case/"wing.foam").touch()
    report(f"{steps} итераций · Cl = {row['Cl']:.7g} · Cd = {row['Cd']:.7g}\n{case/'wing.foam'}")
    if (case/"log.checkMesh.full").exists():
        try:
            stats = invoke(case,"simpleFoam",profile,("-postProcess","-func","yPlus","-latestTime"))
            row["yPlus"] = wall_yplus(stats)
            report(row["yPlus"])
        except (ValueError,OSError,subprocess.TimeoutExpired) as exc:
            report(f"Не удалось получить y⁺ · {exc}")
    return row


def import_mesh(source,parent,report=print):
    if not str(Path(parent).resolve()).isascii() or any(c.isspace() for c in str(Path(parent).resolve())):
        raise ValueError("Для OpenFOAM выберите путь латиницей без пробелов")
    case = Path(tempfile.mkdtemp(prefix="wing_",dir=parent)).resolve()
    report(str(case))
    shutil.copytree(TEMPLATE,case,dirs_exist_ok=True)
    shutil.copyfile(source,case/"air.msh")
    execute(case,"gmsh",[sys.executable,str(Path(__file__).with_name("wing_import.py"))])
    return case

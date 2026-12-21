"""Operating point, restartable polar cases and incremental v2312 logs."""
from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
import re
import shutil
import tempfile


@dataclass(frozen=True)
class Conditions:
    re: float = 1e6
    mach: float = 0
    sound: float = 340
    tu: float = .1
    ratio: float = .1
    steps: int = 40
    interval: int = 0

    processes: int = 1
    warm: bool = False
    auto: bool = False
    threshold: float = 1e-4
    hold: int = 20
    cl_range: float = .001
    cd_range: float = .0001
    algorithm: str = "SIMPLE"
    model: str = "kOmegaSST"
    initialization: str = "uniform"
    sa_ratio: float = 3.

    def flow(self, chord):
        from .openfoam_bridge import validate_processes
        from .openfoam_stop import validate_stop
        validate_processes(self.processes)
        if self.algorithm not in ("SIMPLE","SIMPLEC"):
            raise ValueError("Выберите SIMPLE или SIMPLEC.")
        if self.model not in ("kOmegaSST","SpalartAllmaras"):
            raise ValueError("Выберите k-ω SST или Spalart–Allmaras.")
        if self.initialization not in ("uniform","potential"):
            raise ValueError("Неизвестный тип начального поля.")
        if self.model=="SpalartAllmaras" and not 1.e-6 <= self.sa_ratio <= 1000:
            raise ValueError("Укажите ν̃/ν для SA от 1e-6 до 1000.")
        if self.auto:
            validate_stop(self.threshold,self.hold,self.cl_range,self.cd_range)
        if not (0 <= self.mach <= .3):
            raise ValueError("Для несжимаемого simpleFoam задайте M от 0 до 0,3")
        if not all(0 < x < math.inf for x in (self.sound, chord, self.re)):
            raise ValueError("Проверьте Re, хорду и скорость звука")
        if not (1 <= self.steps <= 1000000 and int(self.steps)==self.steps and
                0 <= self.interval <= self.steps and int(self.interval)==self.interval and
                (not self.interval or self.steps % self.interval == 0)):
            raise ValueError("Число итераций 1–1 000 000. Интервал записи должен делить его без остатка или быть 0.")
        speed = self.mach*self.sound if self.mach else 1.
        nu = speed*chord/self.re
        if self.model=="SpalartAllmaras":
            chi = self.sa_ratio
            nut = (nu*chi)*(chi**3/(chi**3 + 7.1**3))
            if not all(0 < x < math.inf for x in (speed, nu, nut)):
                raise ValueError("Некорректные параметры потока")
            return speed, nu, None, nut, None
        if not all(0 < x < math.inf for x in (self.tu, self.ratio)):
            raise ValueError("Проверьте Tu и отношение вязкостей.")
        k = 1.5*(speed*self.tu/100)**2
        nut = nu*self.ratio
        if not all(0 < x < math.inf for x in (speed, nu, k, nut)) or not 0 < k/nut < math.inf:
            raise ValueError("Некорректные параметры потока")
        return speed, nu, k, nut, k/nut



def residual_fields(model):
    return ("Ux","Uy","Uz","p") + (("nuTilda",) if model=="SpalartAllmaras" else ("k","omega"))


def saved_fields(model):
    return ("U","p","nut") + residual_fields(model)[4:]


def angles(start, end, step):
    if not (-90 < start < 90 and -90 < end < 90 and 0 < abs(step) < math.inf):
        raise ValueError("Углы должны быть между −90° и 90°, шаг ненулевой")
    n = (end-start)/step
    if not 0 <= n <= 360 or abs(n-round(n)) > 1.e-8:
        raise ValueError("Проверьте направление и кратность шага. Максимум 361 угол.")
    return [start+i*step for i in range(round(n)+1)]


def fresh(source, root, index, angle):
    from .wing_foam import TEMPLATE
    case = root/f"{index:03d}_a{angle:.8g}"
    shutil.copytree(TEMPLATE, case)
    shutil.copytree(source/"constant/polyMesh", case/"constant/polyMesh")
    for name in ("preview.npz","cblock.npz"):
        if (source/name).is_file():
            shutil.copy2(source/name,case/name)
    (case/"wing.foam").touch()
    return case


class History:
    """Emit a completed SIMPLE step only once, keeping the first p solve."""
    def __init__(self, emit):
        self.emit = emit
        self.partial = ""
        self.row = {}

    def feed(self, text):
        *lines,self.partial = (self.partial+text).split("\n")
        for line in lines:
            line = line.strip()
            if line.startswith("Time = ") or line=="End":
                if self.row and "p" in self.row:
                    self.emit(self.row)
                self.row = {} if line=="End" else {"Time":int(float(line.split()[-1]))}
            elif self.row:
                m = re.search(r"Solving for (Ux|Uy|Uz|omega|k|nuTilda|p), Initial residual = ([^,]+)",line)
                if not m:
                    m = re.match(r"(Cl|Cd):\s+(\S+)",line)
                if m:
                    self.row.setdefault(m[1],float(m[2]))


def polar(source, profile, points, chord, area, settings, report, update, snapshot, stop, controls=None, initial=None):
    from . import wing_foam as foam
    controls = controls or Controls()
    settings.flow(chord)
    parent = source.parent if initial is None else source.parent.parent
    root = Path(tempfile.mkdtemp(prefix="polar_",dir=parent))
    config = dict(asdict(settings), angles=points, chord_m=chord, area_m2=area, source=source.name)
    config["initial"] = str(initial) if initial else None
    (root/"conditions.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    report(f"Серия · {root}")
    rows = []
    with (root/"polar.csv").open("w",encoding="utf-8",newline="") as out:
        pair = foam.paired_block(source)
        extra = ",wing_Cl,wing_Cd,flap_Cl,flap_Cd" if pair else ""
        out.write("alpha,Cl,Cd,iterations,case,status,criterion_step"+extra+"\n")
        for i,angle in enumerate(points,1):
            if rows and (stop.is_set() or controls.stop.is_set()):
                break
            while rows and controls.pause.is_set() and not controls.stop.wait(.15):
                pass
            if rows and controls.stop.is_set():
                break
            case = fresh(source,root,i,angle)
            report(f"Угол {i}/{len(points)} · α = {angle:g}° · {case}")
            def progress(row):
                update(angle,row)
                t = row["Time"]
                if settings.processes==1 and settings.interval and t < settings.steps and t % settings.interval == 0:
                    snapshot(case,t,angle,None)
            seed = initial if not rows else None
            if rows and settings.warm:
                _,prior,previous = rows[-1]
                seed = previous/str(int(prior["Time"]))
                if prior["status"]!="converged":
                    report("Старт с предыдущего угла без подтверждённой сходимости")
            controls.checkpoint = lambda t:snapshot(case,t,angle,None)
            result = foam.solve(case,profile,angle,chord,area,report,settings=settings,
                                feed=History(progress).feed, seed=seed, controls=controls)
            actual = int(result["Time"])
            if pair:
                extra = "".join(f",{result['components'][name][key]}" for name in ("wing","flap") for key in ("Cl","Cd"))
            out.write(f"{angle},{result['Cl']},{result['Cd']},{actual},{case.name},{result['status']},{result['hit'] or ''}{extra}\n")
            out.flush()
            rows.append((angle,result,case))
            snapshot(case,actual,angle,result)
    return rows


class Controls:
    def __init__(self):
        from threading import Event
        self.checkpoint = None
        self.stop = Event()
        self.pause = Event()

    def is_set(self):
        return self.stop.is_set() or self.pause.is_set()


def internal_field(path, count, components):
    from .wing_foam import verify_field
    text = path.read_text(encoding="ascii")
    match = re.search(r"(?m)^internalField\s+([^;]+);",text)
    if not match:
        raise ValueError(f"Нет внутреннего поля {path}")
    value = match[1]
    if value.startswith("nonuniform"):
        verify_field(path,count,components)
    else:
        match_uniform = re.fullmatch(r"uniform\s+(.*)",value)
        values = match_uniform[1].strip() if match_uniform else ""
        if components==3:
            values = values[1:-1] if values.startswith("(") and values.endswith(")") else ""
        try:
            numbers = list(map(float,values.split()))
        except ValueError:
            numbers = []
        if len(numbers)!=components or not all(math.isfinite(v) for v in numbers):
            raise ValueError(f"Некорректное поле {path}")
    return match[0]


def seed_fields(case, folder, count, model="kOmegaSST"):
    """Only copy cell values. Boundary conditions belong to the new incidence."""
    fields = {name:internal_field(folder/name,count,3 if name=="U" else 1)
              for name in saved_fields(model)}
    for name,value in fields.items():
        target = case/"0"/name
        target.write_text(re.sub(r"(?m)^internalField\s+[^;]+;",lambda _:value,target.read_text()))


def integrate(case, profile, settings, feed, controls, report):
    """Pause only after a complete OpenFOAM write. Restart from that exact time."""
    import time
    from . import wing_foam as fo
    from .openfoam_stop import ResidualStop, _atomic
    controls = controls or Controls()
    ranks = settings.processes
    opts = ("-fileHandler","uncollated") if ranks>1 else ()
    if ranks>1:
        fo.bridge.prepare_decomposition(case,ranks)
        report(f"decomposePar · {ranks} процессов MPI")
        fo.invoke(case,"decomposePar",profile,opts)
    path = case/"system/controlDict"
    original = path.read_text()
    start = 0
    limits = (settings.threshold,settings.hold,settings.cl_range,settings.cd_range) if settings.auto else ()
    while True:
        live = original.replace("runTimeModifiable false;", "runTimeModifiable true;")
        live = live.replace("startTime 0;",f"startTime {start};")
        _atomic(path,live)
        monitor = ResidualStop(case,"simpleFoam",*limits,manual_stop=controls,
                               fields=residual_fields(settings.model))
        reason = None
        def poll(chunk):
            nonlocal reason
            if feed:
                feed(chunk)
            monitor.poll()
            if (monitor.wants_end and not monitor.requested and monitor.log.completed
                    and int(time.time())>int(path.stat().st_mtime)):
                reason = "stop" if controls.stop.is_set() else "converged" if monitor.hit else "pause"
                _atomic(path,live.replace("stopAt endTime;","stopAt writeNow;"))
                monitor.requested = True
                report("Запрошена запись полей и штатная остановка OpenFOAM")
        try:
            log = fo.invoke(case,"simpleFoam",profile,(*opts,"-opt-switch","fileModificationSkew=0"),
                            processes=ranks,feed=poll)
            monitor.poll(final=True)
        finally:
            _atomic(path,original)
        row = fo.bridge.read_coefficients(case)[-1]
        t = int(row["Time"])
        if not (start<t<=settings.steps and (t==settings.steps or reason)
                and re.search(r"(?m)^End\s*$",log)):
            raise ValueError(f"Расчёт прерван на шаге {t}. См. log.simpleFoam")
        if ranks>1:
            report(f"reconstructPar · шаг {t}")
            fo.invoke(case,"reconstructPar",profile,(*opts,"-time",str(t)))
        for key in saved_fields(settings.model):
            if not (case/str(t)/key).is_file():
                raise ValueError(f"Нет поля {key} на шаге {t}")
        if reason=="pause" and t<settings.steps and not controls.stop.is_set():
            report(f"Пауза · поля шага {t} записаны")
            if controls.checkpoint:
                controls.checkpoint(t)
            while controls.pause.is_set() and not controls.stop.wait(.15):
                pass
            if not controls.stop.is_set():
                (case/"log.simpleFoam").rename(case/f"log.simpleFoam.until{t}")
                start = t
                report(f"Продолжение с шага {t}")
                continue
        row["hit"] = monitor.hit
        if monitor.hit:
            report(f"Критерий выполнен на шаге {monitor.hit:g} · итоговое поле на шаге {t}")
        row["status"] = "stopped" if controls.stop.is_set() else "converged" if monitor.hit else "limit"
        return row


def saved_point(marker):
    """Recover the operating point of one Aero2D 3D result, never write to it."""
    case = marker.parent
    try:
        if marker.name!="wing.foam" or not marker.is_file():
            raise ValueError
        config = json.loads((case.parent/"conditions.json").read_text(encoding="utf-8"))
        index = int(case.name.split("_")[0])
        angle = float(config["angles"][index-1])
        if index<1 or case.name!=f"{index:03d}_a{angle:.8g}" or not (case/"preview.npz").is_file():
            raise ValueError
        chord,area = float(config["chord_m"]),float(config["area_m2"])
        options = Conditions(**{k:config[k] for k in Conditions.__annotations__ if k in config})
        options.flow(chord)
        folder = max((p for p in case.iterdir() if p.name.isdigit() and int(p.name)>0
                      and p.is_dir()),key=lambda p:int(p.name))
        if not all((folder/key).is_file() for key in saved_fields(options.model)):
            raise ValueError
        from .openfoam_turbulence import read_model
        if read_model(case)!=options.model:
            raise ValueError
    except (OSError,ValueError,TypeError,IndexError,KeyError,OverflowError) as exc:
        raise ValueError("Выберите wing.foam из серии Aero2D с conditions.json и полным набором полей выбранной модели") from exc
    return folder,angle,chord,area,options

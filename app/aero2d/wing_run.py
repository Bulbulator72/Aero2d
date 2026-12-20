"""Operating point, independent fresh cases and incremental v2312 logs."""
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

    def flow(self, chord):
        if not (0 <= self.mach <= .3):
            raise ValueError("Для несжимаемого simpleFoam задайте M от 0 до 0,3")
        if not all(0 < x < math.inf for x in (self.sound, chord, self.re, self.ratio, self.tu)):
            raise ValueError("Проверьте Re, хорду, скорость звука, Tu и отношение вязкостей")
        if not (1 <= self.steps <= 1000000 and int(self.steps)==self.steps and
                0 <= self.interval <= self.steps and int(self.interval)==self.interval and
                (not self.interval or self.steps % self.interval == 0)):
            raise ValueError("Число итераций 1–1 000 000. Интервал записи должен делить его без остатка или быть 0.")
        speed = self.mach*self.sound if self.mach else 1.
        nu = speed*chord/self.re
        k = 1.5*(speed*self.tu/100)**2
        nut = nu*self.ratio
        if not all(0 < x < math.inf for x in (speed, nu, k, nut)) or not 0 < k/nut < math.inf:
            raise ValueError("Некорректные параметры потока")
        return speed, nu, k, nut, k/nut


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
                m = re.search(r"Solving for (Ux|Uy|Uz|omega|k|p), Initial residual = ([^,]+)",line)
                if not m:
                    m = re.match(r"(Cl|Cd):\s+(\S+)",line)
                if m:
                    self.row.setdefault(m[1],float(m[2]))


def polar(source, profile, points, chord, area, settings, report, update, snapshot, stop):
    from . import wing_foam as foam
    root = Path(tempfile.mkdtemp(prefix="polar_", dir=source.parent))
    config = dict(asdict(settings), angles=points, chord_m=chord, area_m2=area, source=source.name)
    (root/"conditions.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    report(f"Серия · {root}")
    rows = []
    with (root/"polar.csv").open("w",encoding="utf-8",newline="") as out:
        out.write("alpha,Cl,Cd,iterations,case\n")
        for i,angle in enumerate(points,1):
            if stop.is_set() and rows:
                break
            case = fresh(source,root,i,angle)
            report(f"Угол {i}/{len(points)} · α = {angle:g}° · {case}")
            def progress(row):
                update(angle,row)
                t = row["Time"]
                if settings.interval and t < settings.steps and t % settings.interval == 0:
                    snapshot(case,t,angle,None)
            result = foam.solve(case,profile,angle,chord,area,report,settings=settings,
                                feed=History(progress).feed)
            out.write(f"{angle},{result['Cl']},{result['Cd']},{settings.steps},{case.name}\n")
            out.flush()
            rows.append((angle,result,case))
            snapshot(case,settings.steps,angle,result)
    return rows

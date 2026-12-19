"""Read the written cell field of a serial, extruded 2D Aero2D OpenFOAM case."""
from __future__ import annotations
import math
from pathlib import Path
import re

import numpy as np

from .openfoam_initial import _body
from .openfoam_turbulence import MODELS, read_model

QUANTITIES = {
    "Давление Cp": ("p", "Cp", "RdBu_r"),
    "Скорость |V|/V∞": ("U", "|U| / U∞", "viridis"),
    "Вихревая вязкость μt/μ∞ (RANS)": ("nut", "νt / ν", "magma"),
    "Энергия турбулентности k/V∞² (RANS)": ("k", "k / U∞²", "magma"),
    "Удельная диссипация ω·c/V∞ (RANS, SST)": ("omega", "ω·c / U∞", "magma"),
    "Модифицированная вязкость ν̃/ν (SA)": ("nuTilda", "ν̃ / ν", "magma"),
}


def quantities_for(model):
    selected={"U","p","nut",*MODELS.get(model,MODELS["kOmegaSST"])[1]}
    return [label for label,(field,_,_) in QUANTITIES.items() if field in selected]


def field_reference(case, last, angle):
    """Reference only whole-written U/p snapshots, not the initial time folder."""
    case = Path(case)
    if not (case/'constant/polyMesh/boundary').is_file():
        return None
    # Coefficient values are logged each iteration, fields sometimes only at the end.
    candidates = []
    for item in case.iterdir():
        try:
            n = float(item.name)
        except ValueError:
            continue
        if (math.isfinite(n) and 0 < n <= last and item.is_dir()
                and (item/'U').is_file() and (item/'p').is_file()):
            candidates.append((n, item.name))
    if not candidates:
        return None
    n, name = max(candidates)
    return dict(method='openfoam', case_dir=str(case.resolve()), time_dir=name,
                step=n, result_step=float(last), alpha=float(angle), turbulence_model=read_model(case))


def _faces(mesh):
    raw = np.fromstring(_body(mesh/'points').replace('(', ' ').replace(')', ' '), sep=' ')
    if not raw.size or raw.size % 3 or not np.isfinite(raw).all():
        raise ValueError("Некорректные координаты сетки OpenFOAM.")
    nodes = raw.reshape(-1, 3)
    bounds = (mesh/'boundary').read_text(encoding='ascii')
    cap = re.search(r'\bfrontAndBack\s*\{([^}]*)\}', bounds)
    if not cap or not re.search(r'\btype\s+empty\s*;', cap[1]):
        raise ValueError("Поддерживаются 2D-сетки OpenFOAM, созданные в Aero2D.")
    start = int(re.search(r'\bstartFace\s+(\d+);', cap[1])[1])
    count = int(re.search(r'\bnFaces\s+(\d+);', cap[1])[1])
    owner = np.fromstring(_body(mesh/'owner'), sep=' ', dtype=np.int64)
    caps = re.findall(r'\d+\s*\(([^()]*)\)', _body(mesh/'faces'))[start:start+count]
    owners = owner[start:start+count]
    nc = count // 2
    if (not nc or count != 2*nc or len(caps) != count
            or not np.array_equal(owners, np.repeat(np.arange(nc), 2))):
        raise ValueError("Не удалось сопоставить ячейки поля и 2D-сетки OpenFOAM.")
    faces = []
    for line in caps[::2]:
        ids = np.fromstring(line, sep=' ', dtype=int)
        if len(ids)<3 or np.any(ids<0) or np.any(ids>=len(nodes)):
            raise ValueError("Некорректная грань сетки OpenFOAM.")
        faces.append(nodes[ids, :2])
    return faces


def _internal(path, nc, vector=False):
    s = path.read_text(encoding='ascii')
    if not re.search(r'\bformat\s+ascii\s*;',s[:1800]):
        raise ValueError(f"Поле {path.name} не в формате OpenFOAM ASCII.")
    s = re.sub(r'(?s)/\*.*?\*/|//[^\n]*', '', s)
    m = re.search(r'\binternalField\s+uniform\s+(\([^()]*\)|[^;\s]+)\s*;',s)
    width = 3 if vector else 1
    parse = lambda t: np.fromstring(t.replace('(', ' ').replace(')', ' '), sep=' ')
    if m:
        row = parse(m[1])
        if row.size != width:
            raise ValueError(f"Некорректное поле {path.name}.")
        a = np.tile(row,(nc,1))
    else:
        kind = 'vector' if vector else 'scalar'
        m = re.search(r'\binternalField\s+nonuniform\s+List<'+kind+r'>\s+(\d+)\s*\(([^;]*)\)\s*;',s)
        if not m or int(m[1])!=nc:
            raise ValueError(f"Число значений поля {path.name} не совпало с сеткой OpenFOAM.")
        vals = parse(m[2])
        if vals.size != nc*width:
            raise ValueError(f"Сохранённое поле {path.name} неполное.")
        a = vals.reshape(nc,width)
    if not np.isfinite(a).all():
        raise ValueError(f"В сохранённом поле {path.name} есть неконечные значения.")
    return a if vector else a[:,0]


def read_field(ctx, box):
    base = Path(ctx['case_dir'])
    folder = base / ctx['time_dir']
    if not all((folder / n).is_file() for n in ('U','p')):
        raise ValueError("Папка сохранённого поля недоступна. Откройте папку расчёта OpenFOAM заново.")
    faces = _faces(base/'constant/polyMesh')
    ctrl = (base/'system/controlDict').read_text(encoding='utf-8')
    def setting(key, default):
        m = re.search(r'\b'+key+r'\s+([^;\s]+)\s*;',ctrl)
        return float(m[1]) if m else default
    speed = setting('magUInf',1.)
    chord = setting('lRef',1.)
    rho = setting('rhoInf',1.)
    p_ref = setting('pRef',0.)
    if not all(math.isfinite(x) and x>0 for x in (speed,chord,rho)) or not math.isfinite(p_ref):
        raise ValueError("Некорректные опорные величины OpenFOAM.")
    x1,x2,y1,y2 = box
    region = np.array(box)*chord
    selected = np.fromiter(
        (poly[:,0].max()>=region[0] and poly[:,0].min()<=region[1]
         and poly[:,1].max()>=region[2] and poly[:,1].min()<=region[3] for poly in faces),
        dtype=bool,count=len(faces))
    if not selected.any():
        raise ValueError("В выбранной области нет ячеек OpenFOAM.")
    values = {}
    vectors = None
    for name in ('U','p','nut',*MODELS[ctx.get('turbulence_model') or read_model(base)][1]):
        file = folder/name
        if not file.is_file():
            continue
        try:
            v = _internal(file,len(faces),vector=name=='U')[selected]
        except (ValueError, OSError) as exc:
            if name in ('p','U'):
                raise
            continue
        if name=='U':
            vectors = v[:,:2] / speed
            v=np.hypot(np.hypot(v[:,0],v[:,1]),v[:,2])/speed
        elif name=='p':
            # p of simpleFoam/pimpleFoam is kinematic; forceCoeffs pRef is dimensional.
            v=2*(v-p_ref/rho)/speed**2
        elif name=='k':
            v=v/speed**2
        elif name=='omega':
            v=v*chord/speed
        else:
            tr=(base/'constant/transportProperties').read_text(encoding='ascii')
            nu=re.search(r'\bnu\s+(?:\[[^\]]*\]\s*)?([^\s;]+);',tr)
            if not nu or not math.isfinite(float(nu[1])) or float(nu[1])<=0:
                continue
            v=v/float(nu[1])
        values[name]=v
    return dict(openfoam=True, box=(x1,x2,y1,y2), values=values, vectors=vectors,
                polygons=[poly/chord for poly, show in zip(faces,selected) if show], **ctx)


def draw_field(fig, label, data, quantity, *, mesh=False, streamlines=False, viewport=None):
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import TwoSlopeNorm
    fig.clear()
    ax=fig.add_subplot(111)
    field,name,cmap=QUANTITIES.get(quantity,QUANTITIES["Скорость |V|/V∞"])
    if field not in data['values']:
        ax.text(.5,.5,"Эта величина не записана в выбранном поле OpenFOAM.",
                transform=ax.transAxes,ha='center',va='center')
        ax.set_axis_off()
        return
    z=data['values'][field]
    lo, hi=np.percentile(z,[.5,99.5])
    opts={}
    if field=='p':
        opts['norm']=TwoSlopeNorm(vmin=min(lo,-1e-6),vcenter=0.,vmax=max(hi,1e-6))
    else:
        if hi<=lo+1e-14:
            pad=max(abs(hi)*.01,1e-8)
            lo,hi=lo-pad,hi+pad
    from .openfoam_overlays import mesh_style, cell_grid, draw_streamlines
    coll=PolyCollection(data['polygons'],array=z,cmap=cmap,rasterized=True,**opts)
    mesh_style(coll,mesh)
    if field!='p':
        coll.set_clim(lo,hi)
    ax.add_collection(coll)
    fig.colorbar(coll,ax=ax,label=name,shrink=.85,extend='both')
    box=viewport or data['box']
    x1,x2,y1,y2=box
    ax.set(xlim=(x1,x2),ylim=(y1,y2),aspect='equal',xlabel='x/c',ylabel='y/c')
    if streamlines and data.get('vectors') is not None:
        if data.get('_of_grid_box') != box:
            data['_of_grid_map']=cell_grid(data['polygons'],box)
            data['_of_grid_box']=box
        draw_streamlines(ax,data['_of_grid_map'],data['vectors'],dark=cmap in ('viridis','magma'))
    ax.set_title(f"{label}, α = {data['alpha']:g}°\n"
                 f"{name} · записанное поле, итерация {data['step']:g} · сходимость не проверена",fontsize=9)

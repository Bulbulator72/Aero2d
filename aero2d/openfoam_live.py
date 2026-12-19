"""Opt-in live 2-D OpenFOAM preview. Separate from solver checkpoints."""
from __future__ import annotations

import base64
import hashlib
import re
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

NAME = "aero2dLiveField"
LIVE_QUANTITIES = ("Давление Cp", "Скорость |V|/V∞")
_BEGIN = "// AERO2D_LIVE_FIELD_BEGIN"
_END = "// AERO2D_LIVE_FIELD_END"
_BLOCK = re.compile(r"(?ms)^ *" + _BEGIN + r"\n.*?^ *" + _END + r"\n")
_NUM = re.compile(r"[1-9][0-9]{0,8}")


def validate_interval(value):
    if not _NUM.fullmatch(str(value)) or not 1 <= int(value) <= 500:
        raise ValueError("Поле OpenFOAM: период обновления должен быть от 1 до 500 итераций.")
    return int(value)


def configure(case, interval, *, windows_libs=None):
    """Update only our marker block; unsuitable cases can still run normally."""
    case = Path(case)
    path = case / "system/controlDict"
    old = path.read_text(encoding="utf-8")
    stripped = _BLOCK.sub("", old)
    if stripped != old:
        path.write_text(stripped, encoding="utf-8")
    if interval is None:
        return
    interval = validate_interval(interval)
    lib = "libsampling.so"
    if windows_libs is not None:
        lib = "libsampling.dll"
        if not (Path(windows_libs) / lib).is_file():
            raise ValueError("В этой сборке OpenFOAM нет libsampling.dll. Расчёт продолжится без автообновления.")
    from .openfoam_initial import _body
    mesh = case / "constant/polyMesh"
    bounds = (mesh / "boundary").read_text(encoding="ascii")
    cap = re.search(r"\bfrontAndBack\s*\{([^}]*)\}", bounds, re.S)
    if not cap or not re.search(r"\btype\s+empty\s*;", cap[1]):
        raise ValueError("Автообновление сейчас поддерживает двумерные сетки Aero2D.")
    coords = np.fromstring(_body(mesh / "points").replace("(", " ").replace(")", " "), sep=" ")
    if coords.size == 0 or coords.size % 3 or not np.isfinite(coords).all():
        raise ValueError("Не удалось определить среднюю плоскость сетки.")
    zs = coords[2::3]
    if zs.max() <= zs.min():
        raise ValueError("Не удалось определить толщину двумерной сетки OpenFOAM.")
    z = (float(zs.min()) + float(zs.max())) * .5
    match = re.search(r"(?m)^[ \t]*functions\s*\{", stripped)
    if match is None or re.search(r"\b" + NAME + r"\s*\{", stripped):
        raise ValueError("Не удалось добавить живой срез в functions файла controlDict.")
    block = f"""
    {_BEGIN}
    {NAME}
    {{
        type surfaces;
        libs ("{lib}");
        fields (U p);
        writeControl timeStep;
        writeInterval {interval};
        surfaceFormat vtk;
        interpolationScheme cell;
        surfaces
        {{
            mid
            {{
                type cuttingPlane;
                planeType pointAndNormal;
                pointAndNormalDict {{ point (0 0 {z:.17g}); normal (0 0 1); }}
                interpolate false;
            }}
        }}
    }}
    {_END}
"""
    path.write_text(stripped[:match.end()] + block + stripped[match.end():], encoding="utf-8")


def reference(case):
    text = (Path(case) / "system/controlDict").read_text(encoding="utf-8")
    def setting(key, default):
        item = re.search(r"\b" + key + r"\s+([^;\s]+)\s*;", text)
        return float(item[1]) if item else default
    speed, chord, rho, p_ref = (setting("magUInf", 1.), setting("lRef", 1.),
                                  setting("rhoInf", 1.), setting("pRef", 0.))
    if not np.isfinite([speed, chord, rho, p_ref]).all() or min(speed, chord, rho) <= 0:
        raise ValueError("Некорректные опорные величины OpenFOAM.")
    return speed, chord, p_ref/rho


def candidates(case):
    root = Path(case) / "postProcessing" / NAME
    if root.is_symlink() or not root.is_dir():
        return []
    found = []
    for path in root.iterdir():
        file = path / "mid.vtp"
        if (_NUM.fullmatch(path.name) and not path.is_symlink()
                and file.is_file() and not file.is_symlink()):
            found.append((int(path.name), file))
    return sorted(found, reverse=True)


def prune(frames, keep=2):
    # Only the single known file written by our function; never remove whole case folders.
    for _, file in frames[keep:]:
        try:
            file.unlink()
            file.parent.rmdir()  # succeeds only if no other files
        except OSError:
            pass


_DTYPES = {"Float32":"f4", "Float64":"f8", "Int32":"i4", "Int64":"i8",
           "UInt32":"u4", "UInt64":"u8"}


def _array(node, endian, header):
    if node is None or node.get("type") not in _DTYPES or not node.text:
        raise ValueError("В VTK-срезе нет необходимых данных.")
    dt = np.dtype(endian + _DTYPES[node.get("type")])
    if node.get("format") == "ascii":
        return np.fromstring(node.text, sep=" ", dtype=dt)
    if node.get("format") != "binary":
        raise ValueError("Этот формат VTK-среза пока не поддерживается.")
    buf = base64.b64decode("".join(node.text.split()), validate=True)
    if len(buf) < header.itemsize:
        raise ValueError("Срез ещё не записан.")
    size = int(np.frombuffer(buf, dtype=header, count=1)[0])
    actual = len(buf)-header.itemsize
    # OpenFOAM v2312 parallel surface writer can report connectivity bytes
    # four times too large. Offsets and point indices are verified independently.
    connectivity_quirk = (node.get("Name") == "connectivity" and dt.itemsize == 4
                          and size == 4 * actual)
    if (size != actual and not connectivity_quirk) or actual % dt.itemsize:
        raise ValueError("Срез ещё не записан или повреждён.")
    return np.frombuffer(buf, dtype=dt, offset=header.itemsize)


def read_frame(path, step, refs, previous=None):
    """Read only a complete VTP frame; reuse geometry when its encoded arrays match."""
    root = ET.parse(path).getroot()
    if root.get("type") != "PolyData" or root.get("compressor"):
        raise ValueError("Неподдерживаемый тип VTK-среза.")
    endian = "<" if root.get("byte_order", "LittleEndian") == "LittleEndian" else ">"
    ht = root.get("header_type", "UInt32")
    if ht not in ("UInt32","UInt64"):
        raise ValueError("Неподдерживаемый заголовок VTK.")
    header = np.dtype(endian + _DTYPES[ht])
    arrays = lambda n: _array(n,endian,header)
    time = arrays(root.find("./PolyData/FieldData/DataArray[@Name='TimeValue']"))
    piece = root.find("./PolyData/Piece")
    if piece is None or len(time) != 1 or float(time[0]) != step:
        raise ValueError("Номер кадра VTK не совпал с номером итерации.")
    count = int(piece.get("NumberOfPolys", 0))
    speed, chord, p_ref = refs
    g = (piece.find("./Points/DataArray"), piece.find("./Polys/DataArray[@Name='connectivity']"),
         piece.find("./Polys/DataArray[@Name='offsets']"))
    if any(n is None or not n.text for n in g):
        raise ValueError("В VTK-срезе нет геометрии.")
    geometry_tag = tuple(hashlib.sha256(n.text.encode("ascii")).digest() for n in g)
    if previous is not None and previous["geometry_tag"] == geometry_tag:
        points, ids, offsets, bounds = (previous[k] for k in ("points", "ids", "offsets", "bounds"))
    else:
        points=arrays(g[0]).reshape(-1,3)[:,:2]/chord
        ids=arrays(g[1])
        offsets=np.r_[0,arrays(g[2])]
        if (count < 1 or count != len(offsets)-1 or offsets[-1] != len(ids)
                or np.any(np.diff(offsets)<3) or np.any(ids<0) or np.any(ids>=len(points))
                or not np.isfinite(points).all()):
            raise ValueError("Неполная геометрия VTK-среза.")
        flat=points[ids]
        bounds=np.c_[np.minimum.reduceat(flat,offsets[:-1],axis=0),
                     np.maximum.reduceat(flat,offsets[:-1],axis=0)]
    p=arrays(piece.find("./CellData/DataArray[@Name='p']"))
    u=arrays(piece.find("./CellData/DataArray[@Name='U']")).reshape(-1,3)
    if len(p)!=count or len(u)!=count or not np.isfinite(p).all() or not np.isfinite(u).all():
        raise ValueError("Срез не содержит полного поля давления и скорости.")
    return dict(step=step, geometry_tag=geometry_tag, points=points,ids=ids, offsets=offsets,bounds=bounds,
                values={"p":2*(p-p_ref)/speed**2, "U":np.linalg.norm(u,axis=1)/speed},
                vectors=u[:,:2]/speed)

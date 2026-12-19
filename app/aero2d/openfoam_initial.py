"""Experimental OpenFOAM near-wall initial velocity, independent of solver settings."""
from pathlib import Path
import json
import re
import numpy as np

_BAND = .006   # exported coordinates are expressed in reference chords


def _body(path):
    text = path.read_text(encoding="ascii")
    parts = re.split(r'\n\s*\d+\s*\n\s*\(', text, maxsplit=1)
    if len(parts) != 2 or ')' not in parts[1]:
        raise ValueError("Invalid OpenFOAM ASCII list")
    return parts[1].rsplit(')', 1)[0]


def _wall_taper(mesh):
    from scipy.spatial import cKDTree
    bounds = (mesh / 'boundary').read_text(encoding='ascii')
    caps = re.search(r'\bfrontAndBack\s*\{[^}]*\btype\s+empty\s*;[^}]*\bstartFace\s+(\d+)', bounds)
    walls = [(int(m[1]), int(m[2])) for m in re.finditer(
        r'\bwall\d+\s*\{[^}]*\bnFaces\s+(\d+)\s*;[^}]*\bstartFace\s+(\d+)', bounds)]
    if not caps or not walls:
        raise ValueError("Expected Aero2D wall patches and frontAndBack")
    faces = re.findall(r'\b(\d+)\s*\(([^)]*)\)', _body(mesh / 'faces'))
    start = int(caps[1])
    nc = (len(faces) - start) // 2
    if nc < 1 or start + 2*nc != len(faces):
        raise ValueError("Invalid 2D face count")
    owners = np.fromstring(_body(mesh / 'owner'), sep=' ', dtype=np.int64)
    if len(owners) != len(faces) or not np.array_equal(owners[start:], np.repeat(np.arange(nc), 2)):
        raise ValueError("Unexpected rank of Aero2D frontAndBack faces")
    xyz = np.fromstring(_body(mesh / 'points').replace('(', ' ').replace(')', ' '), sep=' ')
    if xyz.size == 0 or xyz.size % 3:
        raise ValueError("Invalid point list")
    xy = xyz.reshape(-1, 3)[:, :2]
    centers = np.empty((nc, 2))
    for i, (n, row) in enumerate(faces[start::2]):
        ids = np.fromstring(row, sep=' ', dtype=int)
        if len(ids) != int(n) or not np.all((ids >= 0) & (ids < len(xy))):
            raise ValueError("Invalid cell face")
        centers[i] = xy[ids].mean(axis=0)
    edge_ids = []
    for count, first in walls:
        for n, row in faces[first:first+count]:
            if n != '4':
                raise ValueError("Expected extruded wall quads")
            edge_ids.append([int(x) for x in row.split()[:2]])
    edge_ids = np.asarray(edge_ids, dtype=int)
    if not len(edge_ids) or (edge_ids < 0).any() or (edge_ids >= len(xy)).any():
        raise ValueError("Invalid wall edges")
    ends = xy[edge_ids]
    tree = cKDTree(ends.mean(axis=1))
    taper = np.empty(nc)
    for start in range(0, nc, 16384):
        pos = centers[start:start+16384]
        _, ids = tree.query(pos, k=list(range(1, min(8, len(ends))+1)))
        a = ends[ids, 0]
        d = ends[ids, 1] - a
        delta = pos[:, None, :] - a
        denom = np.sum(d*d, axis=-1)
        if np.any(denom <= 0):
            raise ValueError("Collapsed wall edge")
        along = np.clip(np.sum(delta*d, axis=-1) / denom, 0., 1.)
        distance = np.linalg.norm(delta - along[..., None]*d, axis=-1).min(axis=1)
        q = np.clip(distance/_BAND, 0., 1.)
        taper[start:start+len(pos)] = q*q*(3.-2.*q)
    return taper


def apply_initial_velocity(case, mode):
    if mode is None:  # Keep 0/U as supplied.
        return
    if mode not in ('uniform', 'wall_taper'):
        raise ValueError("Неизвестный режим начального поля OpenFOAM.")
    case = Path(case)
    try:
        path = case / '0/U'
        contents = path.read_text(encoding='ascii')
        outer = re.search(r'\bfarfield\s*\{[^}]*\bfreestreamValue\s+uniform\s*\(([^()]*)\)', contents)
        pat = r'(?s)(\binternalField\s+)(?:uniform\s+\([^()]*\)|nonuniform\s+List<vector>\s+\d+\s*\([^;]*\))\s*;'
        found = list(re.finditer(pat, contents))
        if not outer or len(found) != 1:
            raise ValueError("Expected Aero2D freestream and internalField")
        speed = np.asarray([float(x) for x in outer[1].split()])
        if speed.size != 3 or not np.isfinite(speed).all() or np.linalg.norm(speed) <= 0:
            raise ValueError("Invalid freestream vector")
        if mode == 'uniform':
            value = 'uniform (' + outer[1] + ');'
        else:
            taper = _wall_taper(case/'constant/polyMesh')
            lines = '\n'.join('({:.16g} {:.16g} {:.16g})'.format(*u) for u in taper[:, None]*speed)
            value = 'nonuniform List<vector>\n{}\n(\n{}\n);'.format(len(taper), lines)
        meta = case/'input-aero2d.json'
        info = json.loads(meta.read_text(encoding='utf-8')) if meta.is_file() else {}
        info['initial_velocity'] = {'mode': mode}
        if mode == 'wall_taper':
            info['initial_velocity']['band_chords'] = _BAND
        path.write_text(contents[:found[0].start()] + found[0][1] + value + contents[found[0].end():],
                        encoding='ascii')
        meta.write_text(json.dumps(info, indent=2)+'\n', encoding='utf-8')
    except (ValueError, UnicodeError, IndexError, OSError) as exc:
        raise ValueError("Не удалось задать начальную скорость: выберите штатный ASCII-проект Aero2D "
                         "или оставьте исходное поле готового проекта.") from exc


_MONITOR = """
    aero2dVelocityMax
    {
        type fieldMinMax;
        libs ("libfieldFunctionObjects.so");
        fields (U);
        mode magnitude;
        location true;
        log true;
        executeControl timeStep;
        executeInterval 1;
        writeControl timeStep;
        writeInterval 1;
    }
"""


def enable_velocity_monitor(case):
    """Install once, only in known Aero2D force-report cases."""
    path = Path(case)/'system/controlDict'
    contents = path.read_text(encoding='utf-8')
    if 'aero2dVelocityMax' in contents or not re.search(r'\bfunctions\s*\{\s*aeroCoeffs\s*\{', contents):
        return
    path.write_text(re.sub(r'(\bfunctions\s*\{)', lambda m:m[1]+_MONITOR, contents, count=1),
                    encoding='utf-8')


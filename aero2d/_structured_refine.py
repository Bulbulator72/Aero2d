"""Conformal macro topology, tensor patches and exact block connectivity.

The finite-volume Mesh remains compatible with the existing solver. Logical
indices and block connections are additional data, not a new flow model.
"""
from __future__ import annotations

import copy
import numpy as np

from .allquad import _validate_polygons

SIDES = ("bottom", "right", "top", "left")


def _key(a, b):
    return (min(int(a), int(b)), max(int(a), int(b)))


def _stable_mesh(nodes, cells, wall, far, elements):
    """Build connectivity, with local polygon moments for thin wall cells."""
    from .rans_mesh import _connectivity
    from scipy.spatial import cKDTree

    nodes = np.asarray(nodes, dtype=float)
    cells = np.asarray(cells, dtype=np.int64)
    if cells.ndim != 2 or cells.shape[1] != 4 or not len(cells):
        raise ValueError("Structured: нужны четырёхугольные ячейки")
    points = nodes[cells]
    area = _validate_polygons(points, "структурированные блоки")
    if not wall or not far:
        raise ValueError("Structured: потеряны стенки или внешняя граница")
    wall_nodes = np.unique(np.asarray(list(wall), dtype=np.int64))
    origin = nodes[wall_nodes].mean(axis=0)
    mesh = _connectivity(nodes - origin, cells.tolist(), wall, far, elements)
    local = points - points[:, :1]
    following = np.roll(local, -1, axis=1)
    cr = local[..., 0] * following[..., 1] - local[..., 1] * following[..., 0]
    mesh.centroid = points[:, 0] + ((local + following) * cr[..., None]).sum(axis=1) / (6 * area[:, None])
    mesh.volume = area
    mesh.nodes = nodes.copy()
    pa, pb = nodes[mesh.face_nodes[:, 0]], nodes[mesh.face_nodes[:, 1]]
    tangent = pb - pa
    mesh.face_area = np.linalg.norm(tangent, axis=1)
    if np.any(mesh.face_area <= 0):
        raise ValueError("Structured: вырожденная грань")
    mesh.face_normal = np.column_stack((tangent[:, 1], -tangent[:, 0])) / mesh.face_area[:, None]
    mesh.face_center = pa + .5 * tangent
    wf = np.flatnonzero(mesh.face_tag == 1)
    sub = np.linspace(0., 1., 9)
    samples = (pa[wf, None] - origin + sub[None, :, None] * tangent[wf, None]).reshape(-1, 2)
    mesh.wall_dist = cKDTree(samples).query(mesh.centroid - origin)[0]
    if not all(np.isfinite(v).all() for v in (mesh.centroid, mesh.volume, mesh.face_normal, mesh.wall_dist)):
        raise ValueError("Structured: некорректная геометрия блоков")
    return mesh


def _seed_edges(seed):
    """Validate the seed's oriented ownership and return insertion-ordered edges."""
    nodes = np.asarray(seed.nodes)
    if nodes.ndim != 2 or nodes.shape[1] != 2 or not np.isfinite(nodes).all():
        raise ValueError("Structured: некорректные узлы исходной сетки")
    edges = {}
    grouped = {3: [], 4: []}
    for ci, cell in enumerate(seed.cells):
        c = np.asarray(cell)
        if (len(c) not in (3, 4) or not np.issubdtype(c.dtype, np.integer)
                or np.any(c < 0) or np.any(c >= len(nodes)) or len(set(map(int, c))) != len(c)):
            raise ValueError("Structured: некорректная исходная ячейка")
        grouped[len(c)].append(c)
        for a, b in zip(c, np.roll(c, -1)):
            k = _key(a, b)
            if k not in edges:
                edges[k] = [(ci, int(a), int(b))]
            else:
                own = edges[k]
                if len(own) != 1 or own[0][1:] != (int(b), int(a)):
                    raise ValueError("Structured: нарушено соседство исходных ячеек")
                own.append((ci, int(a), int(b)))
    for group in grouped.values():
        if group:
            _validate_polygons(nodes[np.asarray(group)], "исходная топология")
    expected_shapes = ((len(edges),2),(len(edges),2),(len(edges),),(len(edges),))
    face_arrays = (np.asarray(seed.face_nodes),np.asarray(seed.face_cells),
                   np.asarray(seed.face_tag),np.asarray(seed.face_body))
    if any(arr.shape != shape or not np.issubdtype(arr.dtype,np.integer)
           for arr,shape in zip(face_arrays,expected_shapes)):
        raise ValueError("Structured: неполная таблица граней")
    seen = set()
    for face, owners, tag, body in zip(seed.face_nodes, seed.face_cells, seed.face_tag, seed.face_body):
        k = _key(*face)
        if k not in edges or k in seen:
            raise ValueError("Structured: повторная или неизвестная исходная грань")
        seen.add(k)
        actual = edges[k]
        expected = {item[0] for item in actual}
        listed = {int(owners[0])} if owners[1] == -1 else set(map(int, owners))
        if expected != listed or (len(actual) == 1) != (owners[1] == -1):
            raise ValueError("Structured: владельцы исходной грани не совпадают")
        direction = next(item[1:] for item in actual if item[0] == owners[0])
        if tuple(map(int, face)) != direction:
            raise ValueError("Structured: неправильная ориентация исходной грани")
        if (len(actual) == 1 and not (tag == 2 or tag == 1 and body >= 0)) or (len(actual) == 2 and tag != 0):
            raise ValueError("Structured: неправильная метка исходной грани")
    return edges


def _area_by_cell(nodes, cells):
    area=np.empty(len(cells));tolerance=np.empty(len(cells))
    for kind in (3,4):
        indices=[i for i,c in enumerate(cells) if len(c)==kind]
        if not indices:continue
        points=nodes[np.asarray([cells[i] for i in indices])]
        area[indices]=_validate_polygons(points,"контроль площади")
        perimeter=np.linalg.norm(np.roll(points,-1,axis=1)-points,axis=2).sum(axis=1)
        tolerance[indices]=32*np.spacing(np.max(np.abs(points),axis=(1,2)))*perimeter
    return area,tolerance


def build_macro_mesh(seed, elements=None, split_fractions=None, quad_centers=None):
    """Split triangles into three and quads into four convex macro patches.

    Fractions are measured from the lower to higher node id of a canonical
    edge. ``quad_centers`` may map seed cell ids to two-coordinate points.
    Both inputs and all seed arrays remain unchanged.
    """
    edges = _seed_edges(seed)
    fractions = dict(split_fractions or {})
    if any(tuple(k) != _key(*k) or k not in edges for k in fractions):
        raise ValueError("Structured: дробление задано для неизвестного или неканонического ребра")
    old_nodes = np.asarray(seed.nodes, dtype=float)
    points = [p.copy() for p in old_nodes]
    midpoint = {}
    for k in edges:
        value = float(fractions.get(k, .5))
        if not np.isfinite(value) or not 0 < value < 1:
            raise ValueError("Structured: доля разбиения ребра должна быть между 0 и 1")
        midpoint[k] = len(points)
        points.append(old_nodes[k[0]] + value * (old_nodes[k[1]] - old_nodes[k[0]]))
    centers = np.empty(len(seed.cells), dtype=np.int64)
    macro_cells, starts, counts = [], [], []
    for ci, cell in enumerate(seed.cells):
        c = list(map(int, cell))
        center = old_nodes[c].mean(axis=0)
        if len(c) == 4 and quad_centers is not None:
            if isinstance(quad_centers, dict):
                center = np.asarray(quad_centers.get(ci, center), dtype=float)
            else:
                center = np.asarray(quad_centers[ci], dtype=float)
        if np.shape(center) != (2,) or not np.isfinite(center).all():
            raise ValueError("Structured: некорректный центр макроблока")
        centers[ci] = len(points)
        points.append(center)
        starts.append(len(macro_cells));counts.append(len(c))
        mids = [midpoint[_key(a, b)] for a, b in zip(c, c[1:] + c[:1])]
        macro_cells.extend([[v, mids[i], int(centers[ci]), mids[i - 1]] for i, v in enumerate(c)])
    wall, far = {}, set()
    for face, tag, body in zip(seed.face_nodes, seed.face_tag, seed.face_body):
        if not tag:
            continue
        a, b = map(int, face);mid = midpoint[_key(a, b)]
        for half in (_key(a, mid), _key(mid, b)):
            if tag == 1:wall[half] = int(body)
            elif tag == 2:far.add(half)
    mesh = _stable_mesh(np.asarray(points), macro_cells, wall, far, elements)
    source_area,roundoff=_area_by_cell(old_nodes,seed.cells)
    divided_area=np.add.reduceat(mesh.volume,np.asarray(starts))
    if np.any(np.abs(divided_area-source_area)>np.maximum(5e-11*source_area,roundoff)):
        raise ValueError("Structured: при создании макроблоков изменилась площадь")
    mapping = dict(seed_edge_midpoint=midpoint, seed_cell_center=centers,
                   seed_to_macro=dict(starts=np.asarray(starts), counts=np.asarray(counts)),
                   macro_parent=np.repeat(np.arange(len(seed.cells)), counts))
    mesh.structured_macro_parent = mapping["macro_parent"].copy()
    return mesh, mapping


def _parameters(values, n):
    p = np.asarray(values, dtype=float)
    if (p.shape != (n + 1,) or not np.isfinite(p).all() or p[0] != 0 or p[-1] != 1
            or np.any(np.diff(p) <= 0)):
        raise ValueError("Structured: параметры ребра должны строго возрастать от 0 до 1")
    return p


def tensor_refine(macromesh, n, elements=None, edge_parameters=None):
    """Create a Coons tensor grid in each macroquad, sharing all edge nodes.

    Opposite sides may use different physical spacing. The Coons blending
    uses logical uniform indices, so every supplied edge sample is retained.
    Call :func:`finalize_blocks` once after optional wall-block aggregation.
    """
    if isinstance(n, bool) or int(n) != n or int(n) < 2:
        raise ValueError("Structured: в макроблоке нужны минимум 2×2 ячейки")
    n = int(n)
    edges = _seed_edges(macromesh)
    if any(len(c) != 4 for c in macromesh.cells):
        raise ValueError("Structured: тензорное уточнение требует четырёхугольных макроблоков")
    parameters = dict(edge_parameters or {})
    if any(tuple(k) != _key(*k) or k not in edges for k in parameters):
        raise ValueError("Structured: параметры заданы для неизвестного ребра")
    source = np.asarray(macromesh.nodes, dtype=float)
    points = [p.copy() for p in source]
    edge_nodes = {}
    for k in edges:
        p = _parameters(parameters.get(k, np.linspace(0., 1., n + 1)), n)
        ids = [k[0]]
        for value in p[1:-1]:
            ids.append(len(points))
            points.append(source[k[0]] + value * (source[k[1]] - source[k[0]]))
        ids.append(k[1]);edge_nodes[k] = np.asarray(ids, dtype=np.int64)

    def oriented(a, b):
        ids = edge_nodes[_key(a, b)]
        return ids if a < b else ids[::-1]

    cells, blocks = [], []
    logical = np.linspace(0., 1., n + 1)
    boundary_points = np.asarray(points)
    for mi, cell in enumerate(macromesh.cells):
        a, b, c, d = map(int, cell)
        grid = np.empty((n + 1, n + 1), dtype=np.int64)
        grid[0] = oriented(a, b);grid[-1] = oriented(d, c)
        grid[:, 0] = oriented(a, d);grid[:, -1] = oriented(b, c)
        bottom, top = boundary_points[grid[0]], boundary_points[grid[-1]]
        left, right = boundary_points[grid[:, 0]], boundary_points[grid[:, -1]]
        p0, p1, p2, p3 = source[[a, b, c, d]]
        for j, t in enumerate(logical[1:-1], 1):
            for i, s in enumerate(logical[1:-1], 1):
                bilinear = (1-s)*(1-t)*p0+s*(1-t)*p1+s*t*p2+(1-s)*t*p3
                xy = ((1-t)*bottom[i]+t*top[i]+(1-s)*left[j]+s*right[j]-bilinear)
                grid[j, i] = len(points);points.append(xy)
        start = len(cells)
        for j in range(n):
            for i in range(n):
                cells.append([grid[j,i],grid[j,i+1],grid[j+1,i+1],grid[j+1,i]])
        blocks.append(dict(name=f"outer-{mi}", kind="outer", macro_id=mi,
                           node_ids=grid, cell_ids=np.arange(start, len(cells)).reshape(n, n)))
    wall, far = {}, set()
    for face, tag, body in zip(macromesh.face_nodes, macromesh.face_tag, macromesh.face_body):
        if not tag:continue
        ids = oriented(*map(int, face))
        for a, b in zip(ids[:-1], ids[1:]):
            if tag == 1:wall[_key(a, b)] = int(body)
            elif tag == 2:far.add(_key(a, b))
    mesh = _stable_mesh(np.asarray(points), cells, wall, far, elements)
    source_area,roundoff=_area_by_cell(source,macromesh.cells)
    divided_area=mesh.volume.reshape(len(macromesh.cells),n*n).sum(axis=1)
    if np.any(np.abs(divided_area-source_area)>np.maximum(5e-11*source_area,roundoff)):
        raise ValueError("Structured: при уточнении макроблоков изменилась площадь")
    mesh.structured_blocks = blocks
    mesh.structured_macro_node_grids = [block["node_ids"] for block in blocks]
    mesh.structured_macro_cell_grids = [block["cell_ids"] for block in blocks]
    mesh.structured_edge_nodes = edge_nodes
    return mesh


def _side_nodes(grid, side):
    if side == "bottom":return grid[0]
    if side == "right":return grid[:, -1]
    if side == "top":return grid[-1, ::-1]
    if side == "left":return grid[::-1, 0]
    raise ValueError("Structured: неизвестная сторона блока")


def merge_outer_blocks(blocks, max_aspect=8, max_cells=512):
    """Greedily combine compatible complete outer sides, changing metadata only.

    A side registry keeps candidate discovery linear in the number of stored
    side nodes per round. Wall blocks and partial-side matches are untouched.
    Physical nodes, fine cells and all cell ids remain exactly as supplied.
    """
    if (not np.isfinite(max_aspect) or max_aspect < 1 or isinstance(max_cells,bool)
            or int(max_cells)!=max_cells or max_cells<4):
        raise ValueError("Structured: некорректные пределы объединения блоков")
    work=[copy.copy(block) for block in blocks]
    max_cells=int(max_cells)

    def eligible(block):
        return block.get("kind")=="outer" and block.get("body",-1)==-1

    def merge(a,sa,b,sb):
        ka={"right":0,"top":1,"left":2,"bottom":3}[sa]
        kb={"left":0,"bottom":1,"right":2,"top":3}[sb]
        ga=np.rot90(np.asarray(a["node_ids"]),ka)
        gb=np.rot90(np.asarray(b["node_ids"]),kb)
        ca=np.rot90(np.asarray(a["cell_ids"]),ka)
        cb=np.rot90(np.asarray(b["cell_ids"]),kb)
        if ga.shape[0]!=gb.shape[0] or not np.array_equal(ga[:,-1],gb[:,0]):return None
        nj,ni=ca.shape[0],ca.shape[1]+cb.shape[1]
        if ni*nj>max_cells or max(ni/nj,nj/ni)>max_aspect:return None
        def macro_ids(block):
            if "merged_macro_ids" in block:return tuple(block["merged_macro_ids"])
            if "macro_ids" in block:return tuple(block["macro_ids"])
            return (int(block["macro_id"]),) if block.get("macro_id") is not None else ()
        ids=macro_ids(a)+macro_ids(b)
        out=copy.copy(a)
        out.update(node_ids=np.concatenate((ga,gb[:,1:]),axis=1),
                   cell_ids=np.concatenate((ca,cb),axis=1),kind="outer",body=-1,
                   name=f"outer-merged-{ids[0]}" if ids else "outer-merged",
                   merged_macro_ids=ids,macro_ids=ids,ni=ni,nj=nj)
        out.pop("macro_id",None)
        return out

    while True:
        registry={}
        for bi,block in enumerate(work):
            if not eligible(block):continue
            g=np.asarray(block["node_ids"])
            c=np.asarray(block["cell_ids"])
            if g.ndim!=2 or min(g.shape)<3 or c.shape!=(g.shape[0]-1,g.shape[1]-1):
                raise ValueError("Structured: некорректный внешний блок при объединении")
            for side in SIDES:
                nodes=tuple(map(int,_side_nodes(g,side)))
                key=min(nodes,nodes[::-1])
                registry.setdefault(key,[]).append((bi,side))
        used=set();merged={}
        for matches in registry.values():
            if len(matches)!=2:continue
            (ai,sa),(bi,sb)=matches
            if ai==bi or ai in used or bi in used:continue
            result=merge(work[ai],sa,work[bi],sb)
            if result is None:continue
            used.update((ai,bi));merged[min(ai,bi)]=result
        if not merged:return work
        work=[merged[i] if i in merged else block for i,block in enumerate(work)
              if i in merged or i not in used]


def finalize_blocks(mesh, blocks, *, allow_corner_blocks=False, allow_thin_transitions=False):
    """Validate complete logical coverage, reorder cells and connect block sides.

    Partial sides and periodic/self connections are represented explicitly.
    No input arrays or attributes are modified until all validation succeeds.
    Node numbering and physical geometry do not change.
    The ICEM backend may explicitly retain a one-cell corner-fan patch;
    ordinary blocks and all existing callers still require two cells per axis.
    """
    ncell = mesh.n_cells
    if not blocks:
        raise ValueError("Structured: отсутствуют логические блоки")
    normalized, order, owner = [], [], np.full(ncell, -1, dtype=np.int64)
    ii, jj = np.empty(ncell, dtype=np.int64), np.empty(ncell, dtype=np.int64)
    for bi, original in enumerate(blocks):
        block = copy.copy(original)
        g, ids = np.asarray(block["node_ids"]), np.asarray(block["cell_ids"])
        thin = ((allow_corner_blocks and block.get("kind") == "corner_layer")
                or (allow_thin_transitions and block.get("kind") == "transition"))
        minimum_nodes = 2 if thin else 3
        if (g.ndim != 2 or min(g.shape) < minimum_nodes or ids.shape != (g.shape[0]-1, g.shape[1]-1)
                or not np.issubdtype(g.dtype, np.integer) or not np.issubdtype(ids.dtype, np.integer)
                or np.any(g < 0) or np.any(g >= len(mesh.nodes))
                or np.any(ids < 0) or np.any(ids >= ncell)):
            raise ValueError("Structured: некорректные логические индексы блока")
        flat = ids.ravel()
        if len(np.unique(flat)) != len(flat) or np.any(owner[flat] >= 0):
            raise ValueError("Structured: ячейка принадлежит нескольким блокам")
        logical_cells = np.stack((g[:-1,:-1],g[:-1,1:],g[1:,1:],g[1:,:-1]),axis=-1).reshape(-1,4)
        _validate_polygons(mesh.nodes[logical_cells], "логическая сетка блока")
        actual = np.asarray([mesh.cells[k] for k in flat])
        if actual.shape != logical_cells.shape or not np.array_equal(np.sort(actual,axis=1),np.sort(logical_cells,axis=1)):
            raise ValueError("Structured: логические ячейки не совпадают с расчётной сеткой")
        owner[flat] = bi
        jgrid, igrid = np.indices(ids.shape)
        ii[flat], jj[flat] = igrid.ravel(), jgrid.ravel()
        block["node_ids"], block["cell_ids"] = g.copy(), ids.copy()
        block["ni"], block["nj"] = ids.shape[1], ids.shape[0]
        normalized.append(block);order.extend(map(int, flat))
    if np.any(owner < 0) or len(order) != ncell:
        raise ValueError("Structured: логические блоки не покрывают всю сетку")

    face_index = {_key(*ed): fi for fi, ed in enumerate(mesh.face_nodes)}
    if len(face_index) != len(mesh.face_nodes):
        raise ValueError("Structured: повторная грань в расчётной сетке")
    side_records = {}
    for bi, block in enumerate(normalized):
        g, c = block["node_ids"], block["cell_ids"]
        side_cells = (c[0],c[:,-1],c[-1,::-1],c[::-1,0])
        for side, adjacent in zip(SIDES, side_cells):
            nodes = _side_nodes(g, side)
            for seg,(a,b,ci) in enumerate(zip(nodes[:-1],nodes[1:],adjacent)):
                fi = face_index.get(_key(a,b))
                if fi is None:
                    raise ValueError("Structured: сторона блока не совпала с гранями сетки")
                side_records.setdefault(fi,[]).append((bi,side,seg,int(a),int(b),int(ci)))
    units, boundary_units = {}, {}
    for fi,(left,right) in enumerate(mesh.face_cells):
        records = side_records.get(fi,[])
        if right < 0:
            if len(records) != 1 or records[0][-1] != left or mesh.face_tag[fi] not in (1,2):
                raise ValueError("Structured: неполное покрытие внешней границы блоками")
            bi,side,seg,*_ = records[0]
            key=(bi,side,int(mesh.face_tag[fi]),int(mesh.face_body[fi]))
            boundary_units.setdefault(key,[]).append((seg,fi))
        elif not records:
            if owner[left] != owner[right] or abs(int(ii[left])-int(ii[right]))+abs(int(jj[left])-int(jj[right])) != 1:
                raise ValueError("Structured: внутренняя грань не имеет логического соседа")
        else:
            if (len(records) != 2 or {r[-1] for r in records} != {int(left),int(right)}
                    or records[0][3:5] != records[1][4:2:-1]):
                raise ValueError("Structured: несовместимые стороны соседних блоков")
            a,b=sorted(records,key=lambda r:(r[0],SIDES.index(r[1]),r[2]))
            key=(a[0],a[1],b[0],b[1])
            units.setdefault(key,[]).append((a[2],b[2],fi))
    interfaces=[]
    for (ba,sa,bb,sb),items in units.items():
        items.sort();groups=[]
        for item in items:
            if not groups or item[0] != groups[-1][-1][0]+1 or item[1] != groups[-1][-1][1]-1:
                groups.append([])
            groups[-1].append(item)
        for group in groups:
            start_a,end_a=group[0][0],group[-1][0]+1
            start_b,end_b=group[-1][1],group[0][1]+1
            na=_side_nodes(normalized[ba]["node_ids"],sa)[start_a:end_a+1]
            nb=_side_nodes(normalized[bb]["node_ids"],sb)[start_b:end_b+1]
            if not np.array_equal(na,nb[::-1]):
                raise ValueError("Structured: узлы сопряжения блоков не совпали")
            interfaces.append(dict(block_a=ba,side_a=sa,start_a=start_a,end_a=end_a,
                                   block_b=bb,side_b=sb,start_b=start_b,end_b=end_b,
                                   reversed=True,node_ids_a=na.copy(),node_ids_b=nb.copy(),
                                   face_ids=np.asarray([g[2] for g in group],dtype=np.int64)))
    boundaries=[]
    for (bi,side,tag,body),items in boundary_units.items():
        items.sort();groups=[]
        for item in items:
            if not groups or item[0] != groups[-1][-1][0]+1:groups.append([])
            groups[-1].append(item)
        for group in groups:
            start,end=group[0][0],group[-1][0]+1
            nodes=_side_nodes(normalized[bi]["node_ids"],side)[start:end+1]
            boundaries.append(dict(block=bi,side=side,start=start,end=end,tag=tag,body=body,
                                   node_ids=nodes.copy(),face_ids=np.asarray([g[1] for g in group],dtype=np.int64)))
    permutation=np.asarray(order,dtype=np.int64)
    old_to_new=np.empty(ncell,dtype=np.int64);old_to_new[permutation]=np.arange(ncell)
    new_faces=mesh.face_cells.copy();valid=new_faces>=0;new_faces[valid]=old_to_new[new_faces[valid]]
    for block in normalized:block["cell_ids"]=old_to_new[block["cell_ids"]]
    mesh.cells=[mesh.cells[k] for k in permutation]
    for key in ("volume","centroid","wall_dist"):
        setattr(mesh,key,np.asarray(getattr(mesh,key))[permutation].copy())
    mesh.face_cells=new_faces
    mesh.structured_blocks=normalized
    mesh.structured_interfaces=interfaces
    mesh.structured_boundaries=boundaries
    mesh.structured_old_to_new_cells=old_to_new
    mesh.cell_block=owner[permutation].copy();mesh.cell_i=ii[permutation].copy();mesh.cell_j=jj[permutation].copy()
    mesh.structured_cell_block=mesh.cell_block;mesh.structured_cell_i=mesh.cell_i;mesh.structured_cell_j=mesh.cell_j
    if hasattr(mesh,"structured_macro_cell_grids"):
        mesh.structured_macro_cell_grids=[old_to_new[g] for g in mesh.structured_macro_cell_grids]
    mesh.structured=True
    mesh.structured_block_count=len(normalized)
    return mesh

"""Reopen Aero2D 3D meshes, re-evaluating the elements in an isolated Gmsh process."""
from pathlib import Path
import numpy as np


def read_mesh():
    import gmsh as g
    with Path("air.msh").open("rb") as f:
        if f.readline().strip()!=b"$MeshFormat" or f.readline().strip()!=b"2.2 0 8":
            raise ValueError("Нужна сетка Aero2D 3D в формате Gmsh ASCII 2.2, в метрах")
    g.initialize([],readConfigFiles=False)
    try:
        g.open("air.msh")
        m = g.model
        groups = {m.getPhysicalName(dim,k):(dim,k) for dim,k in m.getPhysicalGroups()}
        if (len(m.getPhysicalGroups())!=4 or {k:d for k,(d,_) in groups.items()} !=
                dict(air=3,wing=2,farfield=2,symmetryRoot=2)):
            raise ValueError("Нужны группы air, wing, symmetryRoot и farfield")
        ids,xyz,_ = m.mesh.getNodes()
        order = np.argsort(ids)
        points = xyz.reshape(-1,3)[order]
        def index(a):
            return np.searchsorted(ids[order],a).astype(np.int32)
        def surface(name):
            entities = m.getEntitiesForPhysicalGroup(*groups[name])
            return index(np.concatenate([m.mesh.getElementsByType(2,i)[1] for i in entities])).reshape(-1,3)
        skin = surface("wing")
        root = surface("symmetryRoot")
        if not len(skin) or not len(root) or not len(surface("farfield")) or np.abs(points[root,2]).max()>1.e-7:
            raise ValueError("Проверьте границы и симметрию Z = 0")
        if set(m.mesh.getElementTypes(3)) not in ({4},{4,6}):
            raise ValueError("Поддерживаются тетраэдры с возможным слоем призм")
        q,vol = [],[]
        def elements(kind):
            tags,nodes = m.mesh.getElementsByType(kind)
            if len(tags):
                if not (m.mesh.getElementQualities(tags,"minDetJac")>0).all():
                    raise ValueError("Есть вывернутые или вырожденные ячейки")
                q.append(m.mesh.getElementQualities(tags,"minSICN"))
                vol.append(m.mesh.getElementQualities(tags,"volume"))
            return index(nodes).reshape(-1,kind)
        cells,prisms = elements(4),elements(6)
        heights = []
        if len(prisms):
            # Recover complete columns from shared triangular faces, independent of file order.
            lookup = {tuple(sorted(face)):i for i,face in enumerate(prisms[:,:3])}
            face = skin
            idx = []
            while lookup:
                try:
                    row = np.array([lookup.pop(tuple(sorted(f))) for f in face])
                except KeyError:
                    raise ValueError("Нужны полные ряды призм по всей стенке") from None
                idx.extend(row)
                face = prisms[row,3:]
                heights.append(np.median(np.linalg.norm((points[face]-points[skin]).mean(1),axis=1)))
            if len(idx)!=len(prisms):
                raise ValueError("Дублирование призм")
            prisms = prisms[idx]
            q[-1],vol[-1] = q[-1][idx],vol[-1][idx]
            skin = prisms[:len(skin),:3]
        np.savez("preview.npz",points=points,cells=cells,prisms=prisms,wall=skin,
                 heights=heights,quality=np.concatenate(q),volumes=np.concatenate(vol))
    finally:
        g.finalize()


if __name__=="__main__":
    read_mesh()

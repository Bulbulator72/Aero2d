"""Private Gmsh worker. BREP already uses metres. Never share Gmsh state with 2D."""
import sys
import math


def generate(near, far, margin=4., downstream=8., transition=3., layers=0, first=.0008, growth=1.2,
             leading=1., trailing=1., tip=1., wake=0., length=1., width=.06, match=0, cylinder=0):
    import numpy as np
    import gmsh as g
    g.initialize([], readConfigFiles=False)
    try:
        m = g.model
        occ = m.occ
        m.add("halfwing")
        wing, = occ.importShapes("wing.brep")
        from pathlib import Path
        tools = [wing]
        if Path("flap.brep").is_file():
            flap, = occ.importShapes("flap.brep")
            tools.append(flap)
        if any(part[0] != 3 for part in tools):
            raise ValueError("Нужно одно тело")
        occ.synchronize()
        bounds = np.array([m.getBoundingBox(*part) for part in tools])
        x,y,z = bounds[:,:3].min(axis=0)
        X,Y,Z = bounds[:,3:].max(axis=0)
        if len(tools)==2 and (abs(bounds[0,5]-bounds[1,5])>1.e-6 or np.max(np.abs(bounds[:,2]))>1.e-6):
            raise ValueError("Для двух тел нужны общий корень Z=0 и одинаковый полуразмах")
        c = X-x
        if cylinder:
            # Cylinder and wake settings in the UI are physical metres.
            radius = margin
            clearance = radius - .5*math.hypot(X-x,Y-y)
            if clearance<=0 or (wake and length>radius-.5*c):
                raise ValueError("Увеличьте радиус цилиндра для крыла и следа")
            margin = downstream/c
            downstream = clearance/c
        if layers:
            if __package__:
                from .wing_layers import levels, hybrid
            else:
                from wing_layers import levels, hybrid
            heights = levels(layers,first,growth)
            if heights[-1] >= c*min(margin,downstream):
                raise ValueError("Толщина призм превышает отступ до внешней границы")
        if __package__:
            from .wing_refine import validate, size_function, matched_size
        else:
            from wing_refine import validate, size_function, matched_size
        local = validate(leading,trailing,tip,wake,length,width,match)
        if layers and match:
            near = matched_size(near,heights)
            print("Matched surface size",near)
        eps = 1.e-6
        if abs(z)>eps or Z <= eps or c <= eps:
            raise ValueError("Корень должен лежать на Z=0, размах вдоль +Z")
        for part in tools:
            root = [s for s in m.getBoundary([part], oriented=False)
                if m.getType(*s) == "Plane" and abs(m.getBoundingBox(*s)[5]) < eps]
            if len(root) != 1:
                raise ValueError("Нужна одна плоская корневая грань на Z=0")
        box = (x-margin*c,y-margin*c,0,X+downstream*c,Y+margin*c,Z+margin*c)
        lengths = [box[i+3]-box[i] for i in range(3)]
        if cylinder:
            height = Z+margin*c
            outer = occ.addCylinder((X+x)/2,(Y+y)/2,0,0,0,height,radius)
        else:
            outer = occ.addBox(*box[:3], *lengths)
        if len(tools)==2 and occ.getDistance(*tools[0],*tools[1])[0] <= eps:
            raise ValueError("Крыло и закрылок пересекаются или касаются")
        air, _ = occ.cut([(3,outer)], tools)
        occ.synchronize()
        if len(air)!=1 or not 0 < occ.getMass(*air[0]) < (math.pi*radius**2*height if cylinder else math.prod(lengths)):
            raise ValueError("Ошибка вычитания тела из области воздуха")
        m.addPhysicalGroup(3, [air[0][1]], name="air")
        groups = dict(wing=[], symmetryRoot=[], farfield=[])
        for surf in m.getBoundary(air, oriented=False):
            b = m.getBoundingBox(*surf)
            planes = [i for i in range(6) if max(abs(b[j]-box[i]) for j in (i%3,i%3+3)) < eps]
            name = "symmetryRoot" if 2 in planes else "farfield" if planes else "wing"
            if cylinder:
                name = ("symmetryRoot" if abs(b[5])<eps else "farfield"
                        if abs(b[2]-height)<eps or b[5]>Z+eps else "wing")
            groups[name].append(surf[1])
        sym, = groups["symmetryRoot"]
        if len(occ.getCurveLoops(sym)[0]) != 1+len(tools):
            raise ValueError("Корень крыла не вырезан из симметрии")
        for name, ids in groups.items():
            if not ids:
                raise ValueError("Нет границы "+name)
            m.addPhysicalGroup(2, ids, name=name)
        field = m.mesh.field
        dist = field.add("Distance")
        field.setNumbers(dist, "FacesList", groups["wing"])
        field.setNumber(dist, "Sampling", 60)
        size = field.add("Threshold")
        for k,v in dict(InField=dist, SizeMin=near, SizeMax=far, DistMin=near, DistMax=transition*far).items():
            field.setNumber(size,k,v)
        field.setAsBackgroundMesh(size)
        for k,v in dict(MeshSizeExtendFromBoundary=0, MeshSizeFromPoints=0, MeshSizeFromCurvature=0,
                        ElementOrder=1, MshFileVersion=2.2, Binary=0, Optimize=1).items():
            g.option.setNumber("Mesh."+k,v)
        if local:
            rows = np.load("stations.npy")
            callback = size_function(rows,near,leading,trailing,tip,wake,length if cylinder else length*c,width if cylinder else width*c,1/transition)
            m.mesh.setSizeCallback(callback)
        m.mesh.generate(3)
        types, tags, conn = m.mesh.getElements(3)
        if list(types)!=[4] or not len(tags[0]) or not (m.mesh.getElementQualities(tags[0],"minDetJac")>0).all():
            raise ValueError("Нужны линейные тетраэдры с положительным объёмом")

        # Save the actual volume connectivity, not a second display mesh.
        ids, coords, _ = m.mesh.getNodes()
        order = np.argsort(ids)
        ordered = ids[order]
        def index(values):
            return np.searchsorted(ordered, values).astype(np.int32)
        def triangles(name):
            return np.vstack([m.mesh.getElementsByType(2,t)[1].reshape(-1,3)
                              for t in groups[name]])
        wall = triangles("wing")
        if layers:
            hybrid(g, coords.reshape(-1,3)[order],index(conn[0]).reshape(-1,4),
                   index(wall),index(triangles("symmetryRoot")),index(triangles("farfield")),
                   heights,match)
            return
        g.write("air.msh")
        np.savez("preview.npz", points=coords.reshape(-1,3)[order],
                 wall=index(wall).reshape(-1,3), cells=index(conn[0]).reshape(-1,4),
                 quality=m.mesh.getElementQualities(tags[0], "minSICN"),
                 volumes=m.mesh.getElementQualities(tags[0], "volume"))
    finally:
        g.finalize()


if __name__ == "__main__":
    generate(*map(float,sys.argv[1:]))

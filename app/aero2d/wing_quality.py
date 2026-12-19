"""Per-cell diagnostics and boundary ownership for tetrahedra and triangular prisms."""
import numpy as np

# name, lower bound (or negative upper bound), explanation
LIMITS = {
    "Quality":(.3,"Минимальный синус угла на гранях"),
    "Min angle, °":(18,"Минимальный угол на гранях"),
    "Volume change":(-5,"Наибольшее отношение объёмов ячеек с общей гранью"),
    "Non-orthogonality, °":(-60,"Угол нормали и линии центров по вершинам"),
    "Determinant 3×3":(.3,"Отношение минимального углового якобиана к максимальному"),
    "SICN":(0,"Обратная обусловленность Gmsh. У тонких призм значение ниже"),
}


def measure(mesh):
    p,t,r = mesh.points,mesh.cells,mesh.prisms
    n = len(mesh.q)
    mesh.centers = np.vstack([p[t].mean(1),p[r].mean(1)])
    vol,nonorth,det,cosine,acute = np.ones(n),np.zeros(n),np.ones(n),np.zeros(n),np.zeros(n)
    if len(r):
        u,v,w = (p[r[:,3:]]-p[r[:,:3]]).transpose(1,0,2)
        jac = []
        for face in (r[:,:3],r[:,3:]):
            a,b,c = p[face].transpose(1,0,2)
            norm = np.cross(b-a,c-a)
            jac.extend(np.sum(norm*d,axis=1) for d in (u,v,w))
        det[len(t):] = np.min(jac,0)/np.max(jac,0)
    mesh.boundary = {"wing":[],"symmetryRoot":[],"farfield":[]}
    for size in (3,4):
        if size==4 and not len(r):
            break
        if size==3:
            faces = np.vstack([np.delete(t,i,axis=1) for i in range(4)]+[r[:,:3],r[:,3:]])
            owner = np.r_[np.tile(np.arange(len(t)),4),np.tile(np.arange(len(t),n),2)]
        else:
            faces = np.vstack([r[:,ids] for ids in ((0,1,4,3),(1,2,5,4),(2,0,3,5))])
            owner = np.tile(np.arange(len(t),n),3)
        keys = np.sort(faces,axis=1)
        order = np.lexsort(keys.T)
        same = np.all(keys[order[:-1]]==keys[order[1:]],axis=1)
        if (same[:-1]&same[1:]).any():
            raise ValueError("Грань принадлежит более чем двум ячейкам")
        left,right = order[:-1][same],order[1:][same]
        i,j = owner[left],owner[right]
        ratio = mesh.volumes[i]/mesh.volumes[j]
        ratio = np.maximum(ratio,1/ratio)
        xyz = p[faces[left]]
        normal = np.cross(xyz[:,2]-xyz[:,0],xyz[:,-1]-xyz[:,1]) if size==4 else np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0])
        delta = mesh.centers[i]-mesh.centers[j]
        angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(normal,delta),axis=1),
                                      np.abs((normal*delta).sum(1))))
        for side in (i,j):
            np.maximum.at(vol,side,ratio)
            np.maximum.at(nonorth,side,angle)
        for k in range(size):
            vertex = p[faces[:,k]]
            a,b = p[faces[:,k-1]]-vertex,p[faces[:,(k+1)%size]]-vertex
            cos = (a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
            np.maximum.at(cosine,owner,np.abs(cos))
            np.maximum.at(acute,owner,cos)
        outer = order[~(np.r_[same,False]|np.r_[False,same])]
        f = faces[outer]
        xyz = p[f]
        sym = (np.abs(xyz[:,:,2])<1.e-7).all(1)
        skin = np.isin(f,mesh.skin_ids).all(1) & ~sym
        for key,mask in zip(mesh.boundary,(skin,sym,~(skin|sym))):
            if mask.any():
                mesh.boundary[key].append((xyz[mask],owner[outer[mask]]))
    mesh.metrics = dict(zip(LIMITS,(np.sqrt(np.maximum(0,1-cosine**2)),
                                    np.degrees(np.arccos(acute.clip(0,1))),vol,nonorth,det,mesh.q)))
    mesh.metric = "SICN"


def scaled(key,v):
    if key=="Volume change":
        return 1-np.log10(v)
    if key=="Min angle, °":
        return v/60
    if key=="Non-orthogonality, °":
        return 1-v/90
    return v

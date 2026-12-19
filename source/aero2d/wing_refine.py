"""Half-wing edge and wake targets. Coordinates in metres, span along +Z."""
import math

import numpy as np


def stations(triangles):
    """Estimate leading and trailing edges on sections of a private OCCT tessellation."""
    a = triangles.reshape(-1,3)
    b = np.roll(triangles,-1,axis=1).reshape(-1,3)
    root,span = a[:,2].min(),a[:,2].max()
    if not span>max(root,0):
        raise ValueError("Размах должен быть направлен вдоль +Z")
    rows = []
    for z in np.linspace(max(root,0.),span,65):
        hit = (a[:,2]>z) != (b[:,2]>z)
        if z==span:
            hit = (a[:,2]>=z) != (b[:,2]>=z)
        u,v = a[hit],b[hit]
        if not len(u):
            raise ValueError("Не удалось определить кромки полукрыла в сечении Z=%g м" % z)
        xy = u[:,:2]+(v-u)[:,:2]*((z-u[:,2])/(v[:,2]-u[:,2]))[:,None]
        lo,hi = xy[:,0].min(),xy[:,0].max()
        tol = max(1e-8,(hi-lo)*.002)
        def mid_y(x):
            y = xy[np.abs(xy[:,0]-x)<=tol,1]
            return .5*(y.min()+y.max())
        rows.append((z,lo,mid_y(lo),hi,mid_y(hi)))
    return np.array(rows)


def validate(leading, trailing, tip, wake, length, width, match):
    if not all(1<=n<=4 for n in (leading,trailing,tip)):
        raise ValueError("Коэффициенты сгущения от 1 до 4")
    if not (0<=wake<math.inf and 0<length<math.inf and 0<width<math.inf):
        raise ValueError("Укажите неотрицательный шаг следа и положительные длину и полуширину")
    if match not in (0,1):
        raise ValueError("Неверный режим согласования призм")
    return max(leading,trailing,tip)>1 or wake>0


def matched_size(near,heights):
    """Aim for a tetrahedron height of order 12 last rows, with at most 2x refinement."""
    last = heights[-1] - (heights[-2] if len(heights)>1 else 0.)
    return min(near,max(near/2,12*last))


def size_function(rows, near, leading, trailing, tip, wake, length, width, slope):
    """Gmsh callback. Combine the local size envelopes by minimum, never coarsen."""
    span = float(rows[-1,0])
    start = float(rows[0,0])
    rate = (len(rows)-1)/(span-start)
    sections = rows[:,1:].tolist()
    le,te,end = near/leading,near/trailing,near/tip
    radius = near
    def target(dim, tag, x, y, z, lc):
        f = max(0.,min(z,span)-start)*rate
        i = min(int(f),len(sections)-2)
        a,b = sections[i],sections[i+1]
        w = f-i
        lx,ly,tx,ty = (u+w*(v-u) for u,v in zip(a,b))
        dz = max(z-span,0.)
        h = lc
        if leading>1:
            h = min(h,le+slope*max(0.,math.hypot(x-lx,y-ly,dz)-radius))
        if trailing>1:
            h = min(h,te+slope*max(0.,math.hypot(x-tx,y-ty,dz)-radius))
        if tip>1:
            # Combine distance from tip station with existing wall distance field.
            h = min(h,end+max(1.5*(lc-near),0.,slope*(abs(z-span)-radius)))
        if wake>0:
            dx = x-tx
            d = math.hypot(max(0.,-dx,dx-length),max(0.,math.hypot(y-ty,dz)-width))
            h = min(h,wake+slope*d)
        return h
    return target

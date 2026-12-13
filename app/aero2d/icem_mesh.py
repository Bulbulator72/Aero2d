"""Automatic large-block structured meshes, separate from the four old modes.

The name describes a blocking workflow; no ICEM software is called. The
finite-volume equations, iteration controls and turbulence models are retained.
"""
from __future__ import annotations

import numpy as np


def build_icem_mesh(elements, *, chord=1., re=1e6, yplus=1., ratio=1.2,
                    bl_thickness=None, far_radius=50., far_size=8.,
                    surf_ratio=1., wakes=None, wake_size=.01, slot_size=None,
                    verbose=False, growth=.25, wake_block=1., wake_h1_growth=None,
                    layer_count=0):
    from .rans_mesh import ICEM_GENERATION, STRUCTURED_GENERATION
    elements=list(elements)
    if not elements:
        raise ValueError('Blocking: не задан профиль')
    for element in elements:
        x=np.asarray(element.x);y=np.asarray(element.y)
        if x.ndim!=1 or y.shape!=x.shape or len(x)<4 or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('Blocking: некорректные координаты контура')
    for value,name in ((chord,'хорда'),(re,'Re'),(yplus,'y+'),(surf_ratio,'шаг поверхности'),
                       (far_radius,'внешняя граница'),(far_size,'внешний шаг')):
        if not np.isfinite(value) or value<=0:
            raise ValueError('Blocking: '+name+' должен быть конечным положительным числом')
    if not np.isfinite(ratio) or not 1.<ratio<2.:
        raise ValueError('Blocking: рост пристеночного слоя должен быть между 1 и 2')
    params=dict(chord=chord,re=re,yplus=yplus,ratio=ratio,bl_thickness=bl_thickness,
                far_radius=far_radius,far_size=far_size,surf_ratio=surf_ratio,
                wake_size=wake_size,wake_block=wake_block,wake_h1_growth=wake_h1_growth,
                verbose=verbose,slot_size=slot_size)
    if layer_count:
        params['layer_count'] = layer_count
    from .cblock import _closed_wall_needed
    single_sharp=False
    if len(elements)==1:
        x=np.asarray(elements[0].x);y=np.asarray(elements[0].y)
        # Match c_block's contour normalization when selecting C/H vs O.
        # The backend still receives the original supplied geometry.
        if np.hypot(x[0]-x[-1],y[0]-y[-1])<1e-12:x,y=x[:-1],y[:-1]
        if np.sum(x*np.roll(y,-1)-np.roll(x,-1)*y)<0:
            x,y=np.r_[x[:1],x[1:][::-1]],np.r_[y[:1],y[1:][::-1]]
        single_sharp=not _closed_wall_needed(x,y)
    if single_sharp:
        from .icem_single import build_single_icem
        mesh=build_single_icem(elements[0],**params)
    else:
        from .icem_multi import build_multi_icem
        mesh=build_multi_icem(elements,wakes=wakes,growth=growth,**params)
    from .icem_quality import repair_icem_mesh
    mesh=repair_icem_mesh(mesh,elements,single_sharp=single_sharp)
    mesh.icem=True
    mesh.icem_generation=ICEM_GENERATION
    mesh.structured=True
    mesh.structured_generation=STRUCTURED_GENERATION
    mesh.all_quad=True
    mesh.quality_singular_points=[]
    mesh.generator='Автоматический blocking ICEM2: Quality ≥ 0,5 во всех ячейках (опытный)'
    mesh.icem_elements=len(elements)
    mesh.icem_topology='C/H' if single_sharp else 'криволинейный многоблочный каркас'
    return mesh

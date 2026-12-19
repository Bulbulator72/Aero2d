"""Rendering helpers for cell edges and masked OpenFOAM streamlines."""
from __future__ import annotations

import numpy as np


def mesh_style(layer, enabled):
    layer.set_edgecolor((0.08,0.12,0.19,.40) if enabled else "none")
    layer.set_linewidth(.23 if enabled else 0.)
    layer.set_antialiased(bool(enabled))


def cell_grid(polygons, box):
    """Rasterize exact cell coverage into a small indexed grid.

    No Delaunay interpolation across the solid elements or outside the mesh.
    Index 0 is background and becomes masked before stream integration.
    """
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import PolyCollection

    x0,x1,y0,y1=box
    if not (x1>x0 and y1>y0 and polygons and len(polygons)<2**24-1):
        return None
    dx,dy=x1-x0,y1-y0
    nx=max(72,round(244*dx/max(dx,dy)))
    ny=max(72,round(244*dy/max(dx,dy)))
    dpi=100
    fig=Figure(figsize=(nx/dpi,ny/dpi),dpi=dpi,facecolor="black")
    canvas=FigureCanvasAgg(fig)
    ax=fig.add_axes((0,0,1,1),facecolor="black")
    ax.set_axis_off()
    ax.set(xlim=(x0,x1),ylim=(y0,y1))
    ids=np.arange(1,len(polygons)+1,dtype=np.uint32)
    rgb=np.column_stack([ids&255,(ids>>8)&255,(ids>>16)&255])/255.
    ax.add_collection(PolyCollection(polygons,facecolors=rgb,edgecolors="none",
                                    linewidths=0.,antialiaseds=False))
    canvas.draw()
    p=np.asarray(canvas.buffer_rgba())[::-1,:,:3].astype(np.uint32)
    index=(p[:,:,0]+256*p[:,:,1]+65536*p[:,:,2]).astype(np.int32)
    height,width=index.shape
    x=x0+(np.arange(width)+.5)*dx/width
    y=y0+(np.arange(height)+.5)*dy/height
    return x,y,index


def draw_streamlines(ax, mapping, vectors, *, dark):
    if mapping is None or vectors is None or not len(vectors):
        return []
    x,y,index=mapping
    present=(index>0)&(index<=len(vectors))
    if not present.any():
        return []
    row=np.maximum(0,np.minimum(index-1,len(vectors)-1))
    uv=np.asarray(vectors)[row]
    mask=~present | ~np.isfinite(uv).all(axis=2)
    if mask.all() or not np.any(abs(uv[~mask])>1.e-12):
        return []
    u,v=(np.ma.array(uv[:,:,i],mask=mask) for i in range(2))
    before=set(ax.patches)
    lines=ax.streamplot(x,y,u,v,density=1.05,color="#edf6fe" if dark else "#172536",
                        linewidth=.59,arrowsize=.68,minlength=.045,maxlength=3.,
                        integration_direction="both",zorder=4)
    artists=[lines.lines,*[p for p in ax.patches if p not in before]]
    for p in artists:
        p.set_alpha(.76)
    return artists

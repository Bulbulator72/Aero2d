"""Orthographic wing view. CPU rasterization keeps Tk independent of OpenGL drivers."""
import math
import tkinter as tk

import numpy as np
from PIL import Image, ImageDraw, ImageTk

from .wing_quality import scaled

TIP = "Торец"
SYM,DOMAIN = "Симметрия", "Область"
BG = "#101e2d"
TEXT = "#dbeafa"
MUTED = "#97adbf"
SCALE = np.array([[223,68,76],[249,155,64],[245,216,98],[77,202,166],[25,153,146]])
MODEL, WALL, SLICE = "Модель", "Поверхность", "Сечение"


def colors(q):
    return np.stack([np.interp(q, np.linspace(0,1,len(SCALE)), channel)
                     for channel in SCALE.T], axis=-1).astype(np.uint8)


class Volume:
    """Keep element quality attached to its original volume cell across cuts."""
    def __init__(self, path):
        from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkUnstructuredGrid, VTK_TETRA, VTK_WEDGE, VTK_HEXAHEDRON

        with np.load(path) as data:
            self.twist = data["twist"] if "twist" in data else (1.,0.)
            self.points, self.cells = data["points"], data["cells"]
            self.skin_ids = data["wall"]
            self.wall = self.points[self.skin_ids]
            self.prisms = data["prisms"] if "prisms" in data else np.empty((0,6),int)
            self.heights = data["heights"] if "heights" in data else np.empty(0)
            self.q, self.volumes = data["quality"], data["volumes"]
        self.swept = self.cells.shape[1]==8
        if (not np.isfinite(self.q).all() or not np.isfinite(self.volumes).all()
                or self.volumes.min() <= 0 or len(self.q) != len(self.volumes)
                or len(self.q) != len(self.cells)+len(self.prisms)
                or (not self.swept and len(self.prisms) != len(self.heights)*len(self.wall))):
            raise ValueError("Неверные данные объёмной сетки")
        k = self.q.argmin()
        self.worst_prism = k >= len(self.cells)
        cell = self.prisms[k-len(self.cells)] if self.worst_prism else self.cells[k]
        self.worst = self.points[cell].mean(axis=0)
        if len(self.prisms) and not self.swept:
            from .wing_layers import adjacent
            _,neighbors = adjacent(self.points,self.cells,self.prisms[-len(self.wall):,3:])
            ratio = self.volumes[neighbors]/self.volumes[-len(self.wall):]
            self.jump = np.maximum(ratio,1/ratio)
            a,b,c = self.wall.transpose(1,0,2)
            normals = np.cross(b-a,c-a)
            top = self.points[self.prisms[:len(self.wall),3:]]
            self.first = (normals*(top-self.wall).mean(axis=1)).sum(axis=1)/np.linalg.norm(normals,axis=1)
            if not np.all(self.first>0):
                raise ValueError("Неверное направление призм у стенки")
        self.span = self.wall[:,:,2].max()
        end = self.wall[self.wall[:,:,2]==self.span]
        self.mid_x,self.mid_y = ((end.min(0)+end.max(0))/2)[:2]
        from .wing_quality import measure
        measure(self)
        self.grid = vtkUnstructuredGrid()
        points = vtkPoints()
        points.SetData(numpy_to_vtk(self.points, deep=True))
        self.grid.SetPoints(points)
        cells = vtkCellArray()
        counts = [len(self.cells),len(self.prisms)]
        sizes = np.repeat([self.cells.shape[1],6],counts)
        offsets = np.r_[0,np.cumsum(sizes)].astype(np.int64)
        ids = np.concatenate((self.cells.ravel(),self.prisms.ravel())).astype(np.int64)
        cells.SetData(numpy_to_vtkIdTypeArray(offsets,deep=True),numpy_to_vtkIdTypeArray(ids,deep=True))
        types = np.repeat([VTK_HEXAHEDRON if self.swept else VTK_TETRA,VTK_WEDGE],counts).astype(np.uint8)
        self.grid.SetCells(numpy_to_vtk(types, deep=True), cells)
        self.grid.GetCellData().SetScalars(numpy_to_vtk(self.q, deep=True))

    def section_rotation(self,z):
        ratio,angle = self.twist
        t = z/self.span
        return np.degrees(np.arctan2(t*ratio*np.sin(angle),1-t+t*ratio*np.cos(angle)))

    def wall_cut(self,z):
        tri = self.wall
        a,b = tri.reshape(-1,3), np.roll(tri,-1,axis=1).reshape(-1,3)
        hit = (a[:,2]>z) != (b[:,2]>z)
        if not hit.any():
            return None
        a,b = a[hit],b[hit]
        xy = a[:,:2]+(b-a)[:,:2]*((z-a[:,2])/(b[:,2]-a[:,2]))[:,None]
        return xy

    def layer_focus(self,z):
        """Intersect the actual upper skin at mid-chord, including swept sections."""
        xy = self.wall_cut(z)
        if xy is None:
            return None
        # Two edge crossings per triangle, including coincident vertex hits.
        u,v = xy[::2],xy[1::2]
        x = .5*(xy[:,0].min()+xy[:,0].max())
        hit = (u[:,0]>x) != (v[:,0]>x)
        if not hit.any():
            return None
        u,v = u[hit],v[hit]
        y = u[:,1]+(v[:,1]-u[:,1])*(x-u[:,0])/(v[:,0]-u[:,0])
        return np.array([x,y.max()+.5*self.heights[-1],z])

    def select_metric(self,key):
        from vtkmodules.util.numpy_support import numpy_to_vtk
        self.metric = key
        self.grid.GetCellData().SetScalars(numpy_to_vtk(self.metrics[key],deep=True))

    def section(self, z):
        return cut_plane(self.grid,z)


def cut_plane(grid,z,scalar=None,*,along_x=False):
    from vtkmodules.vtkCommonDataModel import vtkPlane
    from vtkmodules.vtkFiltersCore import vtkCutter
    from vtkmodules.util.numpy_support import vtk_to_numpy

    plane = vtkPlane()
    if along_x:
        plane.SetNormal(1,0,0)
        plane.SetOrigin(z,0,0)
    else:
        plane.SetNormal(0,0,1)
        plane.SetOrigin(0,0,z)
    cut = vtkCutter()
    cut.SetInputData(grid)
    cut.SetCutFunction(plane)
    cut.GenerateTrianglesOff()
    cut.Update()
    result = cut.GetOutput()
    if not result.GetNumberOfCells():
        return []
    points = vtk_to_numpy(result.GetPoints().GetData())
    faces = result.GetPolys()
    indices = vtk_to_numpy(faces.GetConnectivityArray())
    offsets = vtk_to_numpy(faces.GetOffsetsArray())
    data = result.GetCellData()
    quality = vtk_to_numpy(data.GetArray(scalar) if scalar else data.GetScalars())
    groups = []
    for n in range(3,max(5,int(np.diff(offsets).max()))+1):
        ids = np.flatnonzero(np.diff(offsets)==n)
        if n>=5 and not len(ids):
            continue
        vertices = indices[offsets[ids,None] + np.arange(n)]
        groups.append((points[vertices], quality[ids]))
    return groups


def rotation(yaw, pitch):
    a,b = map(math.radians, (yaw,pitch))
    right = np.array([math.cos(a),0,math.sin(a)])
    front = np.array([-math.sin(a)*math.cos(b),math.sin(b),math.cos(a)*math.cos(b)])
    return np.array([right,np.cross(right,front),front]).T


class View(tk.Canvas):
    def __init__(self, parent):
        super().__init__(parent, bg=BG, highlightthickness=0, width=500,height=400)
        self.foam_mask = None
        self.model = self.mesh = self.pending = self.image = None
        self.mode = MODEL
        self.whole = False
        self.zoom = 1.
        self.pan = np.zeros(2)
        self.yaw, self.pitch = 122, 29
        self.z = 0.
        self.cut = []
        self.anchor = self.marker = None
        self.bind("<Configure>", self.schedule)
        for n in (1,2,3):
            self.bind(f"<ButtonPress-{n}>",self.start)
            self.bind(f"<B{n}-Motion>",self.drag)
        self.bind("<MouseWheel>",self.wheel)
        self.bind("<Button-4>",self.wheel)
        self.bind("<Button-5>",self.wheel)
        self.bind("<Double-Button-1>",lambda e:self.fit())

    def start(self,e):
        self.cursor = (e.x,e.y)
        self.orbit = e.num == 1 and self.mode not in (SLICE,SYM,TIP)

    def drag(self,e):
        if not hasattr(self,"cursor"):
            return
        dx,dy = e.x-self.cursor[0], e.y-self.cursor[1]
        self.cursor = (e.x,e.y)
        if self.orbit and self.mode not in (SLICE,SYM,TIP):
            self.yaw += dx*.45
            self.pitch = np.clip(self.pitch+dy*.45,-90,90)
        else:
            self.pan += [dx,dy]
        self.schedule()

    def wheel(self,e):
        zoom = np.clip(self.zoom * (1.2 if e.num==4 or e.delta>0 else 1/1.2),.02,3000)
        mouse = np.array([e.x,e.y])-self.center()
        self.pan = mouse+(self.pan-mouse)*zoom/self.zoom
        self.zoom = zoom
        self.schedule()

    def center(self):
        return np.array([self.winfo_width(),self.winfo_height()])*.5

    def fit(self, whole=False):
        self.zoom = 1.
        self.pan[:] = 0
        self.whole = self.mode==DOMAIN or (whole and self.mode in (SLICE,SYM,TIP))
        self.anchor = self.marker = None
        self.schedule()

    def show(self,mode):
        if mode!=MODEL and self.mesh is None:
            return
        reset = (self.mode in (SLICE,SYM,TIP)) != (mode in (SLICE,SYM,TIP)) or DOMAIN in (mode,self.mode) or SYM in (mode,self.mode) or TIP in (mode,self.mode)
        self.mode = mode
        if reset:
            self.fit()
        self.schedule()

    def set_model(self,triangles):
        self.model = triangles
        self.closed = False
        self.mesh = None
        self.cut = []
        self.mode = MODEL
        self.yaw, self.pitch = 122,29
        self.fit()

    def slice_at(self,z):
        self.z = z
        self.cut = self.mesh.section(z)
        self.anchor = self.marker = None
        self.show(SLICE)

    def schedule(self,event=None):
        if self.pending is None:
            self.pending = self.after(16,self.draw)

    def destroy(self):
        if self.pending is not None:
            self.after_cancel(self.pending)
        super().destroy()

    def draw(self):
        self.pending = None
        self.delete("all")
        w,h = self.winfo_width(),self.winfo_height()
        if min(w,h)<10:
            return
        if self.model is None:
            self.create_text(w/2,h/2-14,text="Откройте полукрыло в формате STEP",fill=TEXT,
                             font=("Segoe UI",15,"bold"))
            self.create_text(w/2,h/2+21,text="Корень на Z = 0   ·   Размах вдоль +Z   ·   Хорда вдоль X",fill=MUTED)
            return
        section = self.mode in (SLICE,SYM,TIP)
        R = rotation(90 if self.mode==TIP else 0,0) if section else rotation(self.yaw,self.pitch)
        ref = self.mesh.points if self.whole else self.model.reshape(-1,3)
        xy = ref @ R[:,:2]
        mid = (xy.min(0)+xy.max(0))/2
        scale = np.min([w*.86,h*.76]/np.maximum(np.ptp(xy,axis=0),1e-10))*self.zoom
        if self.anchor is not None:
            mid = self.anchor @ R[:,:2]
        elif self.marker is not None:
            mid = self.marker @ R[:,:2]
        center = self.center()+self.pan
        image = Image.new("RGB",(2*w,2*h),BG)
        pen = ImageDraw.Draw(image)
        spacing = 10**math.ceil(math.log10(42/scale))
        if spacing*scale > 180:
            spacing /= 4
        step = spacing*scale*2
        for axis,size in enumerate((w,h)):
            for tick in np.arange(((center-mid*scale)*2)[axis]%step,2*size,step):
                pen.line((tick,0,tick,2*h) if not axis else (0,tick,2*w,tick),fill="#1c2d40")
        self.draw_scene(pen,R,mid,center,scale,w,h)
        self.image = ImageTk.PhotoImage(image.resize((w,h),Image.Resampling.LANCZOS),master=self)
        self.create_image(0,0,image=self.image,anchor="nw")
        if self.marker is not None:
            self.create_oval(center[0]-10,center[1]-10,center[0]+10,center[1]+10,outline="white",width=2)
        self.legend()
        if self.mode==SLICE and isinstance(self.mesh,Volume) and self.mesh.twist[1] and 0<=self.z<=self.mesh.span:
            angle = self.mesh.section_rotation(self.z)
            self.create_rectangle(w-247,7,w-7,37,fill=BG,outline="#385169")
            self.create_text(w-17,22,text=f"Поворот от корня {angle:+.2f}°",anchor="e",fill=TEXT)
        if section:
            self.create_rectangle(7,h-107,106,h-6,fill=BG,outline="#385169")
            self.create_rectangle(w-40-spacing*scale,h-58,w-9,h-13,fill=BG,outline="#385169")
        for axis,color,name in zip(R,("#ff8585","#70e2ae","#78baff"),"XYZ"):
            if section and name==("X" if self.mode==TIP else "Z"):
                continue
            start = np.array([54,h-53])
            self.create_line(*start,*(start+axis[:2]*33),fill=color,width=2,arrow="last")
            self.create_text(*(start+axis[:2]*44),text=name,fill=color)
        self.create_line(w-24-spacing*scale,h-28,w-24,h-28,fill=TEXT,width=2)
        self.create_text(w-24,h-42,text=f"{spacing:g} м",anchor="e",fill=TEXT)

    def set_foam_mask(self,mask):
        from vtkmodules.util.numpy_support import numpy_to_vtk
        if self.mesh is not None and (mask is not None or self.foam_mask is not None):
            data = self.mesh.grid.GetCellData()
            data.RemoveArray("foamSmall")
            if mask is not None:
                array = numpy_to_vtk(mask.astype(np.uint8),deep=True)
                array.SetName("foamSmall")
                data.AddArray(array)
        self.foam_mask = mask
        self.schedule()

    def draw_marked(self,pen,R,mid,center,scale,w,h):
        mesh = self.mesh
        if self.mode in (SLICE,TIP):
            tip = self.mode==TIP
            groups = cut_plane(mesh.grid,mesh.mid_x if tip else self.z,"foamSmall",along_x=tip)
        else:
            key = "wing" if self.mode==WALL else "symmetryRoot"
            groups = [(p,self.foam_mask[i]) for p,i in mesh.boundary[key]]
        for faces,bad in groups:
            rgb = np.tile([86,122,147],(len(faces),1))
            self.paint(pen,faces,rgb,R,mid,center,scale,w,h,True)
            marked = faces[bad.astype(bool)]
            # Keep thin flagged slivers visible even below one pixel.
            self.paint(pen,marked,np.tile([255,76,108],(len(marked),1)),R,mid,center,scale,w,h,False)
        if self.mode in (SYM,SLICE,TIP):
            # Draw the wall intersection last, including the vertical tip cap.
            axis = 0 if self.mode==TIP else 2
            level = mesh.mid_x if axis==0 else self.z if self.mode==SLICE else 0.
            a,b = mesh.wall.reshape(-1,3),np.roll(mesh.wall,-1,axis=1).reshape(-1,3)
            hit = (a[:,axis]>level)!=(b[:,axis]>level)
            a,b = a[hit],b[hit]
            xy = a+(b-a)*((level-a[:,axis])/(b[:,axis]-a[:,axis]))[:,None]
            for line in (((xy@R[:,:2]-mid)*scale+center)*2).reshape(-1,4):
                pen.line(line.tolist(),fill="#ffdc84",width=4)

    def draw_scene(self,pen,R,mid,center,scale,w,h):
        if self.mode==DOMAIN:
            for faces,_ in self.mesh.boundary["symmetryRoot"]:
                self.paint(pen,faces,np.tile([49,132,150],(len(faces),1)),R,mid,center,scale,w,h,True)
            for faces,_ in self.mesh.boundary["farfield"]:
                for poly in ((faces@R[:,:2]-mid)*scale+center)*2:
                    pen.polygon(poly.ravel().tolist(),outline="#58778d")
            if self.foam_mask is not None:
                xy = ((self.mesh.centers[self.foam_mask]@R[:,:2]-mid)*scale+center)*2
                for x,y in xy:
                    pen.ellipse((x-2,y-2,x+2,y+2),fill="#ff4c6c")
            # Draw actual boundary polygons, not the triangulated CAD skin.
            # Sort triangles and quads together so the tip does not show through.
            projected = [faces @ R for faces, _ in self.mesh.boundary["wing"]]
            depth = np.concatenate([p[:, :, 2].mean(1) for p in projected])
            polygons = [face for p in projected for face in ((p[:, :, :2]-mid)*scale+center)*2]
            for i in np.argsort(depth):
                pen.polygon(polygons[i].ravel().tolist(), fill="#ffc65d", outline="#503719")
        elif self.foam_mask is not None and self.mode!=MODEL:
            self.draw_marked(pen,R,mid,center,scale,w,h)
        elif self.mode in (WALL,SLICE,SYM,TIP):
            if self.mode in (SLICE,TIP):
                groups = self.cut
            else:
                key = "wing" if self.mode==WALL else "symmetryRoot"
                groups = [(p,self.mesh.metrics[self.mesh.metric][i]) for p,i in self.mesh.boundary[key]]
            for polys,q in groups:
                self.paint(pen,polys,colors(scaled(self.mesh.metric,q)),R,mid,center,scale,w,h,True)
        else:
            faces = self.model if self.mode==MODEL else self.mesh.wall
            normals = np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0])
            normals /= np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-20)
            if self.mode==MODEL and self.closed:
                front = normals @ R[:,2] > 0
                faces,normals = faces[front],normals[front]
            light = np.abs(normals @ R @ np.array([-.31,-.64,.70]))
            shade = (.48+.52*light[:,None])*[134,212,246]
            self.paint(pen,faces,shade.astype(np.uint8),R,mid,center,scale,w,h,self.mode==WALL)

    def legend(self):
        if self.foam_mask is not None and self.mode!=MODEL:
            title = {SLICE:f"Z = {self.z:.4g} м",SYM:"Z = 0 м",TIP:f"X = {self.mesh.mid_x:.4g} м",
                     DOMAIN:"Проекция центров",WALL:"У стенки"}[self.mode]
            self.create_rectangle(7,7,315,66,fill=BG,outline="#385169")
            self.create_text(17,23,text=title+"  ·  OpenFOAM",anchor="w",fill=TEXT)
            self.create_rectangle(18,42,30,54,fill="#ff4c6c",outline="")
            self.create_text(39,48,text="Малый определитель  < 0,001",anchor="w",fill=TEXT)
            return
        if self.mode==DOMAIN:
            self.create_text(16,16,text="Бирюзовый — симметрия Z = 0   ·   Жёлтый — крыло",anchor="nw",fill=TEXT)
        elif self.mode in (WALL,SYM,SLICE,TIP):
            key = self.mesh.metric
            title = (f"X = {self.mesh.mid_x:.4g} м" if self.mode==TIP else "Z = 0 м" if self.mode==SYM else f"Z = {self.z:.4g} м" if self.mode==SLICE else "Крыло")
            self.create_rectangle(7,7,277,78,fill=BG,outline="#385169")
            self.create_text(16,16,text=f"{title}   ·   {key}",anchor="nw",fill=TEXT)
            for i,rgb in enumerate(colors(np.linspace(0,1,100))):
                self.create_rectangle(32+2*i,42,34+2*i,51,fill="#%02x%02x%02x"%tuple(rgb),outline="")
            labels = {"Volume change":["≥10","3,16","1"],"Non-orthogonality, °":["90","45","0"],
                      "Min angle, °":["0","30","≥60"]}.get(key,["0","0,5","1"])
            for i,label in enumerate(labels):
                self.create_text(32+i*100,63,text=label,fill=TEXT)

    @staticmethod
    def paint(pen,faces,rgb,R,mid,center,scale,w,h,edges):
        projected = faces @ R
        xy = ((projected[:,:,:2]-mid)*scale+center)*2
        visible = ((xy.max(1)>=0)&(xy.min(1)<[2*w,2*h])).all(1)
        ids = np.flatnonzero(visible)
        ids = ids[np.argsort(projected[ids,:,2].mean(1))]
        for i in ids:
            color = tuple(rgb[i])
            pen.polygon(xy[i].ravel().tolist(),fill=color,outline="#142638" if edges else color,width=1)

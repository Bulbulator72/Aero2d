"""Quality table and distribution for the 3D mesh workspace."""
import tkinter as tk
from tkinter import ttk
import numpy as np
from .wing_quality import LIMITS,scaled
from .wing_view import colors,TEXT,MUTED,BG


class QualityPanel(tk.Frame):
    def __init__(self,parent,change,worst):
        super().__init__(parent,bg=BG)
        self.change = change
        self.chart = tk.Canvas(self,bg=BG,width=170,height=120,highlightthickness=0)
        self.chart.pack(side="right",fill="y",padx=4)
        self.note = tk.Label(self,bg=BG,fg=MUTED,anchor="w")
        self.note.pack(side="bottom",fill="x")
        tree = self.tree = ttk.Treeview(self,columns=("name","worst","limit","count","where"),
                                       show="headings",height=6,selectmode="browse")
        for col,name,w in zip(tree["columns"],("Показатель","Худшее","Ориентир","За нормой","X, Y, Z   ·   м"),(148,68,72,76,156)):
            tree.heading(col,text=name)
            tree.column(col,width=w,minwidth=38,anchor="center")
        tree.pack(fill="both",expand=True)
        tree.bind("<<TreeviewSelect>>",self.select)
        tree.bind("<Double-Button-1>",lambda e:worst())
        self.mesh = None

    def load(self,mesh):
        self.mesh = mesh
        self.tree.delete(*self.tree.get_children())
        if mesh is None:
            self.pack_forget()
            return
        for key,(limit,_) in LIMITS.items():
            v = mesh.metrics[key]
            i = v.argmin() if limit>=0 else v.argmax()
            count = (v<limit if limit>=0 else v>-limit).sum()
            norm = ("≥ " if limit>=0 else "≤ ")+str(abs(limit))
            pos = "  ".join(f"{n:.4g}" for n in mesh.centers[i])
            self.tree.insert("","end",iid=key,values=(key,f"{v[i]:.4g}",norm,count,pos))
        self.tree.selection_set(mesh.metric)

    def select(self,event=None):
        if self.mesh is None or not self.tree.selection():
            return
        key = self.tree.selection()[0]
        self.note.configure(text=LIMITS[key][1]+"   ·   Двойной щелчок — к худшей")
        canvas = self.chart
        canvas.delete("all")
        counts,x = np.histogram(self.mesh.metrics[key],bins=18)
        for i,col in enumerate(colors(scaled(key,(x[1:]+x[:-1])/2))):
            h = 88*np.log1p(counts[i])/np.log1p(counts.max())
            canvas.create_rectangle(4+9*i,111-h,12+9*i,111,fill="#%02x%02x%02x"%tuple(col),outline="")
        canvas.create_text(84,11,text="Число ячеек · лог.",fill=TEXT)
        for i in (0,-1):
            canvas.create_text(4 if not i else 165,124,text=f"{x[i]:.3g}",anchor="w" if not i else "e",fill=TEXT)
        self.change(key)

"""Tk-only live charts. Keep numerical data in the original solver log."""
import math
import tkinter as tk

COLORS = {"Ux":"#61dfc7","Uy":"#65afff","Uz":"#ce9af9","p":"#ffc960",
          "k":"#ff8b89","omega":"#b3df76","Cl":"#61dfc7","Cd":"#ffc960"}


class Charts(tk.Canvas):
    def __init__(self,parent):
        super().__init__(parent,bg="#101e2d",highlightthickness=0)
        self.rows = []
        self.pending = False
        self.bind("<Configure>",self.schedule)

    def schedule(self,*_):
        if not self.pending:
            self.pending = True
            self.after(160,self.redraw)

    def redraw(self):
        self.pending = False
        self.delete("all")
        w,h = self.winfo_width(),self.winfo_height()
        if not self.rows or w<200 or h<180:
            self.create_text(w/2,h/2,text="Ожидание итераций simpleFoam",fill="#acbfd0")
            return
        self.chart(0,0,w,h*.58,"Начальные невязки · log₁₀",tuple(COLORS)[:6],True)
        self.chart(0,h*.59,w/2,h*.41,"Подъёмная сила",("Cl",))
        self.chart(w/2,h*.59,w/2,h*.41,"Сопротивление",("Cd",))

    def chart(self,x,y,w,h,title,keys,log=False):
        left,right,top,bottom = x+76,x+w-24,y+55,y+h-30
        def text(a,b,s,color="#b7c8dd",anchor="w"):
            self.create_text(a,b,text=s,fill=color,anchor=anchor,font=("Segoe UI",10))
        text(x+16,y+14,title,"#ffffff")
        n = len(self.rows)
        step = max(1,n//max(1,int(w)))
        rows = self.rows[:-1:step]+self.rows[-1:]
        series = {}
        for j,key in enumerate(keys):
            pts = [(row["Time"],row[key]) for row in rows if key in row and math.isfinite(row[key])]
            if pts:
                text(x+16+j*(w-20)/len(keys),y+36,f"{key}  {pts[-1][1]:.3g}",COLORS[key])
                series[key] = [(t,math.log10(max(v,1.e-16)) if log else v) for t,v in pts]
        values = [v for line in series.values() for _,v in line]
        if not values or top>=bottom:
            return
        lo,hi = min(values),max(values)
        if log:
            lo,hi = min(-4,math.floor(lo)),max(0,math.ceil(hi))
        else:
            pad = max(.0001,.05*(hi-lo))
            lo,hi = lo-pad,hi+pad
        def sy(v):
            return bottom-(v-lo)/(hi-lo)*(bottom-top)
        end = max(2,self.rows[-1]["Time"])
        def sx(t):
            return left+(t-1)*(right-left)/(end-1)
        ticks = max(1,min(6,int((bottom-top)/35)))
        for i in range(ticks+1):
            v = lo+i*(hi-lo)/ticks
            self.create_line(left,sy(v),right,sy(v),fill="#2a3c4f")
            text(left-7,sy(v),f"{10**v:.1g}" if log else f"{v:.4g}",anchor="e")
        for t in sorted({round(1+(end-1)*i/4) for i in range(5)}):
            text(sx(t),bottom+14,str(t),anchor="center")
        for key,pts in series.items():
            line = [(sx(t),sy(v)) for t,v in pts]
            if len(line)>1:
                self.create_line(line,fill=COLORS[key],width=1.6)
            a,b = line[-1]
            self.create_oval(a-2,b-2,a+2,b+2,fill=COLORS[key],outline="")

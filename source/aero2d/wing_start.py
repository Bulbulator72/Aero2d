"""Small startup chooser. A 3D-only session never initializes the 2D project."""
import tkinter as tk

from . import __version__


def chooser(root, open_2d, open_3d):
    root.title("Aero2D  ·  Новый расчёт")
    root.configure(bg="#101e2d")
    root.resizable(False,False)
    box = tk.Frame(root,bg="#101e2d",padx=32,pady=26)
    box.pack()
    tk.Label(box,text="Aero2D",fg="#65d6c6",bg="#101e2d",font=("Segoe UI",15,"bold")).pack(anchor="w")
    tk.Label(box,text="Выберите тип расчёта",bg="#101e2d",fg="#edf4ff",
             font=("Segoe UI",21,"bold")).pack(anchor="w",pady=(4,20))
    cards = tk.Frame(box,bg="#101e2d")
    cards.pack()
    for i,(name,subtitle,action) in enumerate((
        ("2D   Профиль","Поляры, механизация и RANS",open_2d),
        ("3D   Полукрыло","STEP и OpenFOAM  ·  эксперимент",open_3d))):
        card = tk.Canvas(cards,bg="#1b3046",width=290,height=180,highlightthickness=2,
                         highlightbackground="#30465b",highlightcolor="#67dcca",takefocus=True,cursor="hand2")
        card.pack(side="left",padx=(14*i,0))
        if i:
            card.create_polygon(26,83,166,19,257,32,158,96,fill="#4986aa",outline="#94e9ed")
            for j in range(1,7):
                t=j/7
                card.create_line(26+140*t,83-64*t,158+99*t,96-64*t,fill="#87ccdf")
            card.create_polygon(26,83,51,70,158,96,50,87,fill="#69d9ce")
        else:
            card.create_line(16,70,268,70,dash=(4,4),fill="#8ca7c4")
            card.create_polygon(25,65,28,50,70,33,145,36,258,70,144,61,73,71,35,74,
                                smooth=True,fill="#6ed9ce",outline="#bff7f2")
        card.create_text(20,119,text=name,anchor="w",fill="white",font=("Segoe UI",15,"bold"))
        card.create_text(20,150,text=subtitle,anchor="w",fill="#bbd0e6",font=("Segoe UI",10))
        card.bind("<Enter>",lambda e:e.widget.configure(bg="#24435c",highlightbackground="#67dcca"))
        card.bind("<Leave>",lambda e:e.widget.configure(bg="#1b3046",highlightbackground="#30465b"))
        for event in ("<Button-1>","<Return>","<space>"):
            card.bind(event,lambda e,fn=action:fn())
    tk.Label(box,text=f"Версия {__version__}     ·     1 — 2D       2 — 3D",bg="#101e2d",fg="#9bb3ca").pack(anchor="w",pady=(18,0))
    root.bind("1",lambda e:open_2d())
    root.bind("2",lambda e:open_3d())
    root.update_idletasks()
    root.geometry(f"+{max(0,(root.winfo_screenwidth()-root.winfo_reqwidth())//2)}+{max(0,(root.winfo_screenheight()-root.winfo_reqheight())//2)}")


def launch(app_class):
    from .gui_wing import WingWindow
    root = tk.Tk()
    root.SETTINGS = app_class.SETTINGS
    use_2d = False

    def profile():
        nonlocal use_2d
        use_2d = True
        root.destroy()

    def wing():
        root.withdraw()
        win = WingWindow(root)
        win.on_close = root.deiconify
    chooser(root,profile,wing)
    root.mainloop()
    if use_2d:
        app_class().mainloop()

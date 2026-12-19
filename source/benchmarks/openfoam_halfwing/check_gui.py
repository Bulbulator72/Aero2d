"""Linux: WING_FOAM=/path/to/etc/bashrc xvfb-run -a python -m benchmarks.openfoam_halfwing.check_gui OUT"""
import tkinter as tk
from tkinter import ttk
from pathlib import Path
import sys
import time
from tempfile import TemporaryDirectory
from aero2d.gui import App
from aero2d.gui_wing import WingWindow


def check(root):
    with TemporaryDirectory() as temp:
        App.SETTINGS = str(Path(temp)/"gui.json")
        App.AUTOSAVE = str(Path(temp)/"autosave.a2d")
        app = App()
        win = WingWindow(app)
        errors = []
        app.report_callback_exception = lambda exc,v,t: errors.append(v)
        def wait():
            start = time.monotonic()
            while win.busy and time.monotonic()-start < 300:
                app.update()
                time.sleep(.02)
                assert not errors,errors
            assert not win.busy
        try:
            win.load(Path(__file__).with_name("wing_open.step"))
            wait()
            assert not win.ready and win.loop.current() == 0
            win.preview()
            wait()
            popup, = [w for w in win.winfo_children() if isinstance(w,tk.Toplevel)]
            apply, = [w for w in popup.winfo_children() if isinstance(w,ttk.Button) and w["text"]=="Применить"]
            assert not win.ready
            apply.invoke()
            wait()
            assert win.ready
            win.load(Path(__file__).with_name("wing_mm.step"))
            wait()
            assert win.ready
            win.mesh(root)
            wait()
            case = win.case
            assert case
            assert len(win.view.mesh.prisms) == 10*len(win.view.mesh.wall) > 0
            assert (case/"log.checkMesh.full").exists()
            win.focus_layer()
            win.view.draw()
            assert win.view.anchor is not None
            win.solve()
            wait()
            from aero2d.gui_wing_results import ResultsWindow
            view, = [w for w in win.winfo_children() if isinstance(w,ResultsWindow)]
            assert view.view.mesh.step==40 and len(view.view.mesh.speed)==len(win.view.mesh.q)
            assert view.view.mesh.yplus is not None
            view.destroy()
            assert (case/"wing.foam").exists()
            assert "y⁺ крыла" in win.result["text"]
            assert "Cl =" in win.log.get("1.0","end")
            return case
        finally:
            print(win.log.get("1.0","end"))
            app.destroy()


if __name__ == "__main__":
    print(check(Path(sys.argv[1])))

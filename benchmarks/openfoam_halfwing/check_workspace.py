"""Exercise both startup routes, a real STEP and mesh preview without OpenFOAM."""
import argparse
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


def check(app_dir):
    import numpy as np
    sys.path.insert(0,str(app_dir.resolve()))
    from aero2d import gui, wing_start
    from aero2d.gui_wing import WingWindow
    from aero2d.gui_wing_results import ResultsWindow, PRESSURE, SPEED, STREAM, YPLUS
    from aero2d.wing_view import MODEL, WALL, SLICE, DOMAIN, SYM, TIP
    assert Path(gui.__file__).resolve().parent == app_dir.resolve()/"aero2d"
    real = wing_start.chooser
    errors, visited = [], []

    def step(root, app2d, app3d):
        real(root,app2d,app3d)
        def fail(exc, value, tb):
            errors.append(value)
            root.quit()
        root.report_callback_exception = fail
        def enter():
            root.update_idletasks()
            cards = root.winfo_children()[0].winfo_children()[2].winfo_children()
            cards[1].event_generate("<Button-1>",x=60,y=60)
            win, = [w for w in root.winfo_children() if isinstance(w,WingWindow)]
            assert root.state()=="withdrawn"
            win.load(ROOT/"benchmarks/openfoam_halfwing/wing_mm.step")
            root.after(100,wait,win,0,cards)
        def wait(win,n,cards):
            if win.busy:
                root.after(100,wait,win,n,cards)
                return
            if n==0:
                assert win.ready and len(win.view.model)>0 and win.view.mode==MODEL
                visited.append("STEP")
                win.view.draw()
                from aero2d.wing_run import History
                win.tab(2)
                old_geometry = win.geometry()
                win.geometry("920x620")
                win.update_idletasks()
                assert win.solve_btn.winfo_ismapped() and win.solve_btn["state"]=="disabled"
                y = win.solve_btn.winfo_rooty()
                win.scroller.yview_moveto(1)
                win.update_idletasks()
                assert win.solve_btn.winfo_rooty()==y
                win.geometry(old_geometry)
                win.values["mach"].set("0,15")
                assert win.conditions()[0].flow(1)[0]==51
                win.values["algorithm"].set("SIMPLEC")
                win.values["model"].set("Spalart–Allmaras (SA)")
                win.values["initialization"].set("Потенциальное поле")
                opts = win.conditions()[0]
                assert (opts.algorithm,opts.model,opts.initialization)==("SIMPLEC","SpalartAllmaras","potential")
                for key,choices in win.choice_keys.items():
                    win.values[key].set(next(iter(choices)))
                win.tab(3)
                win.update_idletasks()
                History(win.charts.rows.append).feed((ROOT/"benchmarks/openfoam_halfwing/result/log.simpleFoam").read_text()+"\n")
                win.charts.redraw()
                assert len(win.charts.rows)==40 and len(win.charts.find_all())>20
                win.polar_rows.extend([dict(α=0,Cl=.1,Cd=.01,status="limit"),
                                       dict(α=3,Cl=.4,Cd=.02,status="converged")])
                win.plot(True)
                win.update_idletasks()
                assert len(win.polar_plot.find_all())>20
                win.plot(False)
                win.tab(1)
                print("Residual charts and polar OK",flush=True)
                win.values["profile"].set("missing-OpenFOAM")
                with patch("aero2d.gui_wing.filedialog.askdirectory",return_value=work) as pick:
                    win.builder.current(1)
                    win.choose_builder()
                    win.build()
                    pick.assert_called_once()
                assert win.case_root==Path(work).resolve()
            elif n==1:
                assert win.view.mode==WALL and win.case is None
                assert len(win.view.mesh.q)>0 and "SICN" in win.quality["text"]
                win.view.draw()
                mesh = win.view.mesh
                assert len(mesh.prisms) == 10*len(mesh.wall) > 0
                print("Prisms",len(mesh.prisms),"tets",len(mesh.cells),"first",mesh.first.min(),mesh.first.max(),flush=True)
                visited.append("Gmsh")
                win.switch(SLICE)
                win.view.draw()
                assert len(win.view.cut)>0
                win.worst()
            elif n==2:
                q = min(v.min() for _,v in win.view.cut if len(v))
                print("Worst cell",win.view.marker,"Z",win.view.z,"q",q,"min",win.view.mesh.q.min(),flush=True)
                assert win.view.marker is not None
                assert q == win.view.mesh.q.min()
                win.slider.set(45)
                assert win.view.marker is None and abs(win.view.z-.45*win.view.mesh.span)<1.e-9
                visited.append("VTK")
                win.focus_layer()
                win.view.draw()
                assert win.view.anchor is not None and win.view.zoom>1
                win.original = win.view.mesh
                win.refinement(True)
                assert win.view.mesh is None
                with patch("aero2d.gui_wing.filedialog.askdirectory",side_effect=AssertionError):
                    win.build()
            elif n==3:
                mesh = win.view.mesh
                assert mesh is not None,win.log.get("1.0","end")[-900:]
                assert len(mesh.q)>len(win.original.q) and len(mesh.heights)==10
                print("Local refinement",len(mesh.q),"volume jump",mesh.jump.max(),flush=True)
                win.metric_changed("Volume change")
                for mode in (DOMAIN,SYM):
                    win.switch(mode)
                    win.view.draw()
                    assert win.view.mode==mode
                win.metric_changed("SICN")
                assert mesh.jump.max() < win.original.jump.max()
                win.switch(SLICE)
                win.focus_wake()
                win.view.draw()
                assert win.view.anchor[0]>1
                win.refinement(False)
                assert win.number("leading")==1 and win.number("wake")==0 and not win.number("match")
                assert win.view.mesh is None and win.case is None
                win.values["layers"].set("0")
                assert "Только тетраэдры" in win.thickness["text"]
                assert win.view.mesh is None and win.view.mode == MODEL
                win.load(ROOT/"benchmarks/openfoam_halfwing/wing_twisted.step")
            elif n==4:
                assert win.ready
                with patch("aero2d.gui_wing.filedialog.askdirectory",side_effect=AssertionError):
                    win.values["cb_rows"].set("10")
                    win.values["cb_first"].set("0,15")
                    win.values["cb_growth"].set("1.2")
                    win.builder.current(0)
                    win.choose_builder()
                    win.cb_choice.current(7)
                    win.mode_changed()
                    win.demo_cblock(True)
            elif n==5:
                mesh = win.view.mesh
                assert mesh is not None and mesh.swept,win.log.get("1.0","end")[-900:]
                with np.load(win.folder/"cblock.npz") as params:
                    assert params["rows"]==10 and params["compact"] and params["relax_tip"] and params["grade_span"] and params["thin_tail"] and params["match_section"] and params["match_cap"]
                    assert abs(params["z"][25]-params["z"][24]-.0015)<1.e-7
                assert win.view.mode==SYM and len(mesh.cells)>0 and len(mesh.prisms)>0
                assert len(mesh.boundary["wing"])==2 and mesh.volumes.min()>0
                assert abs(mesh.section_rotation(mesh.span)-4)<1.e-5
                assert abs(mesh.section_rotation(mesh.span/2)-1.647)<.001
                assert abs(win.number("area")-1.69829526)<1.e-5
                assert abs(win.number("chord")-.85808067)<1.e-5
                win.switch(TIP)
                assert win.view.cut and win.view.mode==TIP
                assert all(abs(f[:,:,0]-mesh.mid_x).max()<1.e-6 for f,_ in win.view.cut if len(f))
                win.view.draw()
                win.switch(SLICE)
                win.view.draw()
                assert win.view.cut
                print("C-block STEP OK",len(mesh.cells),len(mesh.prisms),flush=True)
                assert win.case is None and win.folder.parent==Path(work).resolve()
                # No OpenFOAM in this job. Simulate a passed check for the button regression.
                win.case = win.folder
                win.refresh()
                solve = win.solve_btn
                assert solve["state"]=="normal" and win.generator.winfo_manager()
                # No polyMesh in this job. Exercise rendering with an explicit synthetic mask.
                from aero2d import wing_determinants as det
                mask = np.arange(len(mesh.centers))%17==0
                counts = det.summarize(mesh,mask,mesh.span+.04)
                with patch.object(det,"load",return_value=(mask,*counts)), \
                     patch.object(win,"run",side_effect=lambda work,done:done(work())):
                    win.map_button.invoke()
                assert win.view.foam_mask is mask and win.case==win.folder
                for mode in (DOMAIN,SLICE,TIP,SYM,WALL):
                    win.switch(mode)
                    win.view.draw()
                print("Synthetic OpenFOAM overlay OK",flush=True)
                win.cb_choice.current(1)
                win.mode_changed()
                assert win.view.foam_mask is None and not win.map_on.get()
                assert win.case is win.folder is None and solve["state"]=="disabled"
                assert "перестройте сетку" in win.check_text["text"]
                reopened = WingWindow(root)
                assert reopened.case_root==Path(work).resolve()
                reopened.destroy()
                print("Case folder and stale mesh guard OK",flush=True)
                win.load(ROOT/"benchmarks/openfoam_halfwing/wing_flap.step",paired=True)
            elif n==6:
                assert win.ready and win.paired and win.builder.current()==1
                win.tab(1)
                win.builder.current(0)
                win.choose_builder()
                for key,value in dict(span_count="32",cb_rows="8",cb_growth="1.3",cb_first="0.2",gap_mm="3").items():
                    win.values[key].set(value)
                win.demo_cblock(True)
            elif n==7:
                mesh = win.view.mesh
                assert mesh is not None and mesh.swept,win.log.get("1.0","end")[-900:]
                with np.load(win.folder/"cblock.npz") as data:
                    assert data["flap"]>0 and data["wing"]>0 and mesh.volumes.min()>0
                win.switch(SLICE)
                win.slide(50)
                win.view.draw()
                print("C-block flap OK",len(mesh.q),flush=True)
                win.values["gap_mm"].set("4")
                assert win.folder is None and win.case is None
                win.show_results(win.demo_file)
            else:
                result, = [w for w in win.winfo_children() if isinstance(w,ResultsWindow)]
                result.update_idletasks()
                data = result.view.mesh
                assert len(data.speed)==121956 and data.step==40
                for field in (PRESSURE,SPEED,STREAM,YPLUS):
                    result.tabs[field].invoke()
                    result.update_idletasks()
                    result.view.draw()
                    assert result.view.field==field and result.view.image
                    if field==SPEED:
                        result.slide(75.)
                        result.update_fields(data)
                        assert abs(result.view.z-1.5)<1.e-6 and len(result.view.cut)>0
                    elif field==STREAM:
                        assert len(data.lines)>1000 and data.arrows.any()
                    else:
                        assert result.view.probe(*result.view.center()) is not None
                print("Fields OK",len(data.pressure),len(data.speed),len(data.lines),data.yplus.min(),data.yplus.max(),flush=True)
                result.destroy()
                win.close()
                root.update_idletasks()
                cards[0].event_generate("<Button-1>",x=60,y=60)
                return
            root.after(150,wait,win,n+1,cards)
        root.after(100,enter)
        root.after(120000,root.quit)

    class TestApp(gui.App):
        def mainloop(self):
            self.update_idletasks()
            assert self.mesh_brush
            visited.append("2D")
            self.destroy()

    with tempfile.TemporaryDirectory(dir=".") as work:
        TestApp.SETTINGS = str(Path(work)/"settings.json")
        TestApp.AUTOSAVE = str(Path(work)/"autosave.a2d")
        wing_start.chooser = step
        try:
            wing_start.launch(TestApp)
        finally:
            wing_start.chooser = real
    if errors:
        raise errors[0]
    assert visited==["STEP","Gmsh","VTK","2D"], visited
    print("Workspace OK",visited)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--app",type=Path,default=ROOT)
    check(parser.parse_args().app)

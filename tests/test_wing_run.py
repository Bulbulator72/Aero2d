import os
from pathlib import Path
from threading import Event

import pytest

from aero2d import wing_run as run

DATA = Path(__file__).resolve().parents[1]/"benchmarks/openfoam_halfwing"


def test_re_mach():
    assert run.Conditions().flow(1.) == pytest.approx((1,1e-6,1.5e-6,1e-7,15))
    speed,nu,k,nut,omega = run.Conditions(mach=.15,re=3e6,tu=5,ratio=.05).flow(.5)
    assert speed == 51 and speed*.5/nu == pytest.approx(3e6)
    assert k == pytest.approx(1.5*(51*.05)**2)
    assert k/omega/nu == pytest.approx(.05)


@pytest.mark.parametrize("bad",[dict(re=0),dict(mach=.31),dict(tu=-1),dict(ratio=0),
                                 dict(steps=1.5),dict(steps=12,interval=5),dict(interval=-1)])
def test_bad_flow(bad):
    with pytest.raises(ValueError):
        run.Conditions(**bad).flow(1)


def test_angles():
    assert run.angles(1,0,-.5)==[1,.5,0]
    assert run.angles(0,.3,.1)==pytest.approx([0,.1,.2,.3])
    for args in [(0,1,-1),(0,1,.3),(0,1,0),(0,90,1)]:
        with pytest.raises(ValueError):
            run.angles(*args)


def test_incremental_history():
    rows = []
    parser = run.History(rows.append)
    raw = (DATA/"result/log.simpleFoam").read_text()
    for i in range(0,len(raw),13):
        parser.feed(raw[i:i+13])
    parser.feed("\n")
    assert len(rows)==40
    assert rows[0]["p"]==1
    assert rows[0]["Cl"]==pytest.approx(1.3541134)
    assert rows[-1]["Time"]==40
    assert set(rows[-1])=={"Time","Ux","Uy","Uz","p","omega","k","Cl","Cd"}


@pytest.mark.skipif(not os.getenv("WING_FOAM"), reason="requires OpenFOAM v2312")
def test_polar(tmp_path):
    from aero2d import wing_cad, wing_foam as fo
    from aero2d.wing_results import Results
    profile = os.environ["WING_FOAM"]
    case = fo.build(wing_cad.load(DATA/"wing_mm.step").bodies[0],tmp_path,profile=profile)
    history,fields = [],[]
    def snapshot(path,t,angle,row):
        fields.append(Results(path/"wing.foam",at=t).step)
    runs = run.polar(case,profile,[0,4],1.,2.,run.Conditions(re=3e6,mach=.15,steps=8,interval=4),
                     print,lambda a,r:history.append(r),snapshot,Event())
    assert len(history)==16 and fields==[4,8,4,8]
    assert not (case/"log.simpleFoam").exists()
    assert runs[0][2]!=runs[1][2]
    for angle,row,path in runs:
        assert row["Time"]==8
        assert "magUInf 51" in (path/"system/controlDict").read_text()
        assert "1.7e-05" in (path/"constant/transportProperties").read_text()
        assert len((path.parent/"polar.csv").read_text().splitlines())==3


def test_six_residuals_and_force_window(tmp_path):
    from aero2d.openfoam_stop import ResidualStop
    fields = ("Ux","Uy","Uz","p","k","omega")
    monitor = ResidualStop(tmp_path,"simpleFoam",1.e-3,3,.001,.0001,fields=fields)
    coeff = tmp_path/"postProcessing/aeroCoeffs/0"
    coeff.mkdir(parents=True)
    with (tmp_path/"log.simpleFoam").open("w") as stream, (coeff/"coefficient.dat").open("w") as forces:
        forces.write("# Time Cl Cd\n")
        for t in range(1,9):
            stream.write(f"Time = {t}\n")
            for key in fields:
                v = .1 if key=="Uz" and t==3 else .0001
                stream.write(f"Solving for {key}, Initial residual = {v}, Final residual = 0, No Iterations 1\n")
            stream.write("ExecutionTime = 1 s\n")
            forces.write(f"{t} 0.2 {0.01 if t==5 else 0.02}\n")
            stream.flush()
            forces.flush()
            monitor.poll()
            assert monitor.hit==(8 if t==8 else None)


@pytest.mark.parametrize("opts",[dict(processes=3),dict(auto=True,hold=1),
                                 dict(auto=True,cd_range=0),dict(auto=True,threshold=1)])
def test_bad_controls(opts):
    with pytest.raises(ValueError):
        run.Conditions(**opts).flow(1.)


@pytest.mark.skipif(not os.getenv("WING_FOAM"),reason="requires OpenFOAM v2312")
def test_pause_warm_stop(tmp_path):
    from aero2d import wing_cad, wing_foam as fo
    profile = os.environ["WING_FOAM"]
    case = fo.build(wing_cad.load(DATA/"wing_mm.step").bodies[0],tmp_path,profile=profile)
    controls = run.Controls()
    checkpoints = []
    def report(text):
        if text.startswith("Пауза ·"):
            controls.pause.clear()
    def update(angle,row):
        if angle==0 and row["Time"]==2:
            controls.pause.set()
        if angle==4 and row["Time"]==4:
            controls.stop.set()
    options = run.Conditions(steps=80,processes=int(os.getenv("WING_MPI","1")),warm=True)
    runs = run.polar(case,profile,[0,4,8],1.,2.,options,report,update,
                     lambda p,t,a,r:checkpoints.append(t),Event(),controls)
    assert len(runs)==2 and len(checkpoints)==3
    assert 0<checkpoints[0]<80 and checkpoints[1]==80
    assert runs[-1][1]["status"]=="stopped"
    last = runs[-1][2]
    folder,angle,chord,area,saved = run.saved_point(last/"wing.foam")
    assert folder.name==str(checkpoints[-1]) and angle==4 and saved==options
    u = (last/"0/U").read_text()
    assert "freestreamValue uniform (0.997" in u
    def internal(path):
        return path.read_text().split("internalField",1)[1].split(";",1)[0].strip()
    for name in ("U","p","k","omega","nut"):
        assert internal(last/"0"/name)==internal(runs[0][2]/"80"/name)
    assert internal(last/"0/U").startswith("nonuniform")


@pytest.mark.parametrize("options",[
    dict(algorithm="PIMPLE"),dict(model="SpalartAllmarasRC"),
    dict(initialization="unknown"),dict(model="SpalartAllmaras",sa_ratio=0),
])
def test_invalid_solver_choices(options):
    with pytest.raises(ValueError):
        run.Conditions(**options).flow(1.)


@pytest.mark.skipif(not os.environ.get("WING_FOAM"),reason="requires OpenFOAM v2312")
def test_actual_solver_choices(tmp_path):
    from dataclasses import replace
    import json
    import re
    from aero2d import wing_cad, wing_foam as fo
    from aero2d.wing_results import Results
    profile=os.environ["WING_FOAM"]
    mesh=fo.build(wing_cad.load(DATA/"wing_mm.step").bodies[0],tmp_path,profile=profile)
    base=run.Conditions(re=3e6,mach=.15,steps=8,interval=4)
    def one(settings, angles=(4.,), source=mesh, seed=None):
        progress=[]
        def snapshot(path,t,angle,row):
            assert Results(path/"wing.foam",at=t).step==t
        out=run.polar(source,profile,list(angles),1.,2.,settings,print,
                      lambda angle,row:progress.append(row),snapshot,Event(),initial=seed)
        return out,progress
    for options in (base, replace(base,algorithm="SIMPLEC"),
                    replace(base,model="SpalartAllmaras"),
                    replace(base,initialization="potential")):
        (out,),progress=one(options)
        angle,stats,path=out
        assert stats["Time"]==8 and len(progress)==8
        d=json.loads((path.parent/"conditions.json").read_text())
        for key in ("algorithm","model","initialization"):
            assert d[key]==getattr(options,key)
        assert fo.bridge.read_simplec(path)==(options.algorithm=="SIMPLEC")
        assert set(progress[-1])=={"Time","Cl","Cd",*run.residual_fields(options.model)}
        log=(path/"log.simpleFoam").read_text()
        assert f"Selecting RAS turbulence model {options.model}" in log
        assert all((path/"8"/name).is_file() for name in run.saved_fields(options.model))
        assert (path/"0/nuTilda").exists()==(options.model=="SpalartAllmaras")
        seeded = re.search(r"internalField\s+nonuniform",(path/"0/U").read_text()) is not None
        assert seeded==(options.initialization=="potential")
        assert (path/"log.potentialFoam").exists()==(options.initialization=="potential")
        if options.initialization=="potential":
            assert "Solving for Phi" in (path/"log.potentialFoam").read_text()
            assert "type noSlip;" in (path/"0/U").read_text()
    # Run an actual SA residual/force window and use its fields for both kinds of restart.
    opts=replace(base,model="SpalartAllmaras",initialization="potential",warm=True,
                 steps=48,interval=0,auto=True,threshold=.95,hold=2,cl_range=1.,cd_range=1.)
    series,_=one(opts,(0.,4.))
    _,first,p0=series[0]
    _,final,p1=series[1]
    assert first["status"]=="converged" and first["hit"]<opts.steps
    assert not (p1/"log.potentialFoam").exists()
    count=int(re.search(r"\bcells:\s+(\d+)", (p1/"log.checkMesh").read_text())[1])
    assert run.internal_field(p1/"0/nuTilda", count, 1).split("Field",1)[1].strip()==run.internal_field(
        p0/str(int(first["Time"]))/"nuTilda", count, 1).split("Field",1)[1].strip()
    seed,angle,_chord,_area,saved=run.saved_point(p1/"wing.foam")
    (resumed,),_=one(replace(saved,steps=4,auto=False),(angle,),p1,seed)
    assert resumed[1]["Time"]==4
    assert not (resumed[2]/"log.potentialFoam").exists()
    assert resumed[2].parent!=p1.parent

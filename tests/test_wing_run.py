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

"""New blocking mode is isolated from existing generators and solver controls."""
import sys
from types import SimpleNamespace,ModuleType

import pytest

from aero2d.geometry import naca4
from aero2d.rans_mesh import MeshOptions,build_mesh
from aero2d.icem_mesh import build_icem_mesh


def fake_backend(monkeypatch,name,function,record):
    monkeypatch.setattr('aero2d.icem_quality.repair_icem_mesh',lambda mesh,*args,**kwargs:mesh)
    module=ModuleType(name)
    def call(*args,**kwargs):
        record.append((args,kwargs))
        return SimpleNamespace(structured_blocks=[dict()],structured_interfaces=[])
    setattr(module,function,call)
    monkeypatch.setitem(sys.modules,name,module)


@pytest.mark.parametrize('field,value',[('chord',0.),('chord',float('nan')),('re',-1.),
    ('yplus',0.),('ratio',1.),('ratio',2.),('far_radius',float('inf')),('far_size',0.)])
def test_invalid_parameters_fail_before_any_geometry_work(field,value):
    with pytest.raises(ValueError,match='Blocking:'):
        build_icem_mesh([naca4('0012',20)],**{field:value})


def test_empty_geometry_rejected():
    with pytest.raises(ValueError,match='не задан профиль'):build_icem_mesh([])


@pytest.mark.parametrize('mode',['all_quad','structured'])
def test_conflicting_generator_modes_fail(mode):
    with pytest.raises(ValueError,match='выберите один генератор'):
        build_mesh([naca4('0012',20)],icem=True,**{mode:True})


def test_single_body_dispatch_preserves_named_physical_inputs(monkeypatch):
    calls=[]
    fake_backend(monkeypatch,'aero2d.icem_single','build_single_icem',calls)
    af=naca4('2412',20)
    mesh=build_mesh([af],icem=True,chord=2.,re=3e6,yplus=.7,ratio=1.15,
                    bl_thickness=.008,slot_size=.002,far_radius=75.,wake_block=1.2)
    assert calls[0][0][0] is af
    p=calls[0][1]
    assert p['chord']==2. and p['re']==3e6 and p['yplus']==.7
    assert p['slot_size']==.002 and p['far_radius']==75. and p['wake_block']==1.2
    assert mesh.icem and mesh.icem_generation==2 and mesh.structured and mesh.all_quad
    assert mesh.icem_elements==1 and mesh.quality_singular_points==[]


def test_multi_body_dispatch_keeps_gap_and_wake_parameters(monkeypatch):
    calls=[]
    fake_backend(monkeypatch,'aero2d.icem_multi','build_multi_icem',calls)
    af=naca4('0012',20);wake=[([1.,2.],[0.,.1])]
    m=build_icem_mesh([af,af],slot_size=.001,wakes=wake,growth=.15)
    assert calls[0][1]['slot_size']==.001 and calls[0][1]['wakes'] is wake
    assert calls[0][1]['growth']==.15
    assert m.icem_elements==2


@pytest.mark.parametrize('clockwise',[False,True])
@pytest.mark.parametrize('duplicate_closure',[False,True])
def test_blunt_closed_contour_selects_o_backend_for_both_orientations(monkeypatch,clockwise,duplicate_closure):
    import numpy as np
    from aero2d.geometry import Airfoil
    calls=[]
    fake_backend(monkeypatch,'aero2d.icem_multi','build_multi_icem',calls)
    p=np.array([[1.,-.1],[1.,.1],[0.,.1],[0.,-.1]])
    if clockwise:p=p[::-1]
    if duplicate_closure:p=np.vstack((p,p[:1]))
    af=Airfoil(p[:,0],p[:,1],'finite base')
    m=build_icem_mesh([af])
    assert calls[0][0][0][0] is af
    assert m.icem and m.icem_elements==1 and m.icem_topology!='C/H'


def test_mesh_for_passes_only_selected_flag(monkeypatch):
    from aero2d import rans,rans_mesh
    seen=[]
    def backend(*args,**kwargs):
        seen.append(kwargs);return SimpleNamespace()
    monkeypatch.setattr(rans_mesh,'build_mesh',backend)
    rans.mesh_for([naca4('0012',20)],0.,1e6,opts=MeshOptions(icem=True,wake_refine=False))
    assert seen[0]['icem'] is True
    assert not seen[0].get('structured') and not seen[0].get('all_quad')


def test_auxiliary_coarse_grid_keeps_existing_hybrid_engine():
    from aero2d.rans import coarse_options
    o=coarse_options([naca4('0012',20)],MeshOptions(icem=True))
    assert not o.icem and not o.structured and not o.all_quad and not o.cblock


def test_icem_uses_requested_wake_block_size_without_computing_unused_streamlines(monkeypatch):
    from aero2d import rans,rans_mesh
    seen=[]
    def backend(*args,**kwargs):
        seen.append(kwargs);return SimpleNamespace()
    def unused(*args,**kwargs):
        raise AssertionError('ICEM outer topology does not consume inviscid streamlines')
    monkeypatch.setattr(rans_mesh,'build_mesh',backend)
    monkeypatch.setattr(rans,'wake_lines',unused)
    af=naca4('0012',20)
    opts=MeshOptions(icem=True,wake_size=.03,wake_length=.7,wake_alphas=(0.,8.))
    rans.mesh_for([af,af],0.,1e6,opts=opts)
    assert seen[0]['wake_size']==.03 and seen[0]['wake_block']==.7
    assert 'wakes' not in seen[0]


def test_existing_multi_engine_still_computes_requested_streamlines(monkeypatch):
    from aero2d import rans,rans_mesh
    calls=[]
    monkeypatch.setattr(rans_mesh,'build_mesh',lambda *args,**kwargs:SimpleNamespace())
    monkeypatch.setattr(rans,'wake_lines',lambda *args,**kwargs:calls.append(args[1]) or [])
    af=naca4('0012',20)
    rans.mesh_for([af,af],0.,1e6,opts=MeshOptions(wake_alphas=(0.,8.)))
    assert calls==[0.,8.]


@pytest.mark.parametrize("mode", ["all_quad", "structured", "icem"])
def test_ogrid_cannot_be_combined_with_another_generator(mode):
    with pytest.raises(ValueError, match="выберите один генератор"):
        build_mesh([naca4("0012", 20)], ogrid=True, **{mode: True})


def test_ogrid_preserves_multi_coordinates_and_uses_its_own_default_size(monkeypatch):
    from aero2d import rans

    calls = []
    fake_backend(monkeypatch, "aero2d.icem_ogrid", "build_ogrid_mesh", calls)
    elements = [naca4("0012", 20), naca4("2412", 20)]
    default = MeshOptions(ogrid=True, wake_size=.03, wake_length=.7)
    explicit = MeshOptions(ogrid=True, near_size=.003, wake_refine=False)
    for opts in (default, explicit):
        rans.mesh_for(elements, 0., 1e6, chord=2., opts=opts)
    assert calls[0][0][0] is elements and calls[1][0][0] is elements
    assert calls[0][1]["slot_size"] == .02
    assert calls[0][1]["wakes"] is None
    assert calls[0][1]["wake_size"] == .03 and calls[0][1]["wake_block"] == .7
    assert calls[1][1]["slot_size"] == .006 and calls[1][1]["wake_block"] == 0.
    with pytest.raises(ValueError, match="точек на сторону"):
        rans.mesh_for(elements, 0., 1e6, opts=MeshOptions(ogrid=True, n_surface=60))
    assert not rans.coarse_options(elements, default).ogrid

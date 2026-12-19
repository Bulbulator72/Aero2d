"""Refinement targets and transition smoothing independent of CAD and Gmsh."""
import numpy as np
import pytest

from aero2d import wing_refine as ref
from aero2d.wing_layers import levels, relax_interface


def swept():
    # Rectangular sections with sweep, dihedral and taper. No edge on the nose is required.
    root = np.array([[0,-.05,0],[1,-.05,0],[1,.05,0],[0,.05,0]])
    tip = root*[.7,1,1]+[.6,.3,2]
    faces = []
    for i in range(4):
        faces.extend([[root[i-1],root[i],tip[i]],[root[i-1],tip[i],tip[i-1]]])
    return np.array(faces)


def test_targets_track_swept_chord_and_tip():
    rows = ref.stations(swept())
    np.testing.assert_allclose(rows[32],[1,.3,.15,1.15,.15])
    f = ref.size_function(rows,.06,2,3,1.5,0,1,.05,1/3)
    assert f(2,1,.3,.15,1,.06)==pytest.approx(.03)
    assert f(2,1,1.15,.15,1,.06)==pytest.approx(.02)
    assert f(2,1,.7,.15,1,.06)==.06
    assert f(2,1,.9,.3,2,.06)==pytest.approx(.04)
    assert f(3,1,.9,6,2,1.)==1.
    assert f(2,1,.3,.15,1,.01)==.01


def test_wake_blends_at_ends_and_sides():
    f = ref.size_function(ref.stations(swept()),.06,1,1,1,.04,1,.05,1/3)
    assert f(3,1,1.8,.15,1,.4)==.04
    assert f(3,1,1.8,.26,1,.4)==pytest.approx(.06)
    assert f(3,1,2.21,.15,1,.4)==pytest.approx(.06)
    assert f(3,1,1.8,0.,1,.4)>.04
    assert f(3,1,1.8,.3,2.2,.4)>.04
    assert f(3,1,7,.15,1,1.)==1.


def test_defaults_and_matching():
    assert not ref.validate(1,1,1,0,1,.06,0)
    assert ref.validate(1,1,1,.05,1,.06,1)
    assert ref.matched_size(.06,levels(1,.0001,1)) == .03
    assert ref.matched_size(.06,levels(1,.008,1)) == .06
    assert ref.matched_size(.06,levels(10,.0008,1.2)) == pytest.approx(.04953389138)
    for i,v in enumerate([.9,5,np.nan,-1,0,np.inf,2]):
        args = [1,1,1,0,1,.06,0]
        args[i] = v
        with pytest.raises(ValueError):
            ref.validate(*args)


def test_relaxation_keeps_cap_far_and_root_fixed_in_normal_direction():
    x = np.array([[0.,0.,0.],[1,0,0],[0,0,1],[.2,.001,0],[2.,2.,2.]])
    original = x.copy()
    cap = np.array([[0,1,2]])
    relax_interface(x,np.array([[0,1,2,3],[1,2,3,4]]),cap,np.array([0,1,3]),np.array([4]))
    np.testing.assert_array_equal(x[[0,1,2,4]],original[[0,1,2,4]])
    assert x[3,2]==0 and x[3,1]<0

"""Upper skin direction, signed local shear, zero crossings and unavailable data."""
import json
from pathlib import Path

import numpy as np
import pytest

from aero2d import core, rans
from aero2d.geometry import Airfoil
from aero2d.multi import load_multi
from aero2d.rans_mesh import _connectivity
from aero2d.separation import flap_separation, separation_text


def _case(shear, angle=0., scale=1., blunt=False):
    # A homothetic ring of quads. Distinct states at each wall face make
    # prescribed positive and negative shear values analytically predictable.
    count = len(shear)
    x = np.linspace(0., 1., count + 1)
    y = .2 * x * (1 - x) + (.01 * x if blunt else 0.)
    upper = np.column_stack((x, y))
    lower = upper[::-1] * [1., -1.]
    skin = np.vstack((upper, lower[0 if blunt else 1:-1]))
    angle = np.radians(angle)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])

    def place(xy):
        return (xy @ rot + [1.01, -.33]) * scale

    points = place(np.vstack((skin, 2 * skin - [.5, 0.])))
    n = len(skin)
    cells = [[i, (i+1) % n, (i+1) % n+n, i+n] for i in range(n)]
    walls = {tuple(sorted(c[:2])): 1 for c in cells}
    far = {tuple(sorted(c[2:])) for c in cells}
    mesh = _connectivity(points, cells, walls, far, [])
    wall = np.flatnonzero(mesh.face_tag == 1)
    idx = mesh.face_cells[wall, 0]
    normal = mesh.face_normal[wall]
    tangent = np.column_stack((-normal[:, 1], normal[:, 0]))
    dn = np.einsum("ij,ij->i", mesh.face_center[wall] - mesh.centroid[idx], normal)
    # Force lower skin shear to be negative in solver coordinates. Add a
    # large normal component so even the global ux sign cannot be used.
    desired = np.r_[shear, -np.ones(n-count)]
    velocity = tangent * (desired[idx] * dn / scale)[:, None] + .23 * normal
    state = np.zeros((n, 6))
    state[idx, 0] = 1.
    state[idx, 1:3] = velocity
    state[idx, 3] = 1. / (rans.GAM * (rans.GAM - 1)) + .5 * (velocity**2).sum(axis=1)
    body = Airfoil(*place(np.vstack((upper[::-1], lower[-2::-1]))).T)
    alpha = np.array([4.])
    return core.Polar("test", "rans", .2, alpha, alpha, alpha, alpha, np.array([True]), re=1e6,
                      field_ctx=dict(mesh=mesh, elements=[None, body], states=[state]))


@pytest.mark.parametrize("scale,angle,blunt", [(1., 0., False), (1000., 38., True), (.002, -30., False)])
def test_deflected_local_chord_and_interpolated_crossings(scale, angle, blunt, tmp_path):
    p = _case([1., 1., 3., -1., -1., -1., 1., 1., 1., 1.], angle, scale, blunt)
    m = p.field_ctx["mesh"]
    order = np.random.default_rng(42).permutation(len(m.face_body))
    for k in ("face_nodes", "face_cells", "face_center", "face_tag", "face_body", "face_area", "face_normal"):
        setattr(m, k, getattr(m, k)[order])
    path = str(tmp_path / 'flap.a2d')
    core.save_session([p], path)
    restored, = core.load_session(path)
    result = flap_separation(restored)
    json.dumps(result, allow_nan=False)
    assert result["status"] == "separated"
    assert result["body"] == 1 and result["chord"] == pytest.approx(scale)
    assert result["start"] == pytest.approx(.325)
    assert result["end"] == pytest.approx(.6)
    assert result["length"] == pytest.approx(.275)
    assert result["length_arc"] > result["length"]
    assert result["reattached"] and "0.3250" in separation_text(result)


def test_largest_zone_extends_to_te_and_total_excludes_attached_interval():
    p = _case([1., 0., -1., -1., 1., 1., -1., -1., -1., -1.])
    result = flap_separation(p, body=1)
    assert result["status"] == "separated"
    assert not result["reattached"] and result["end"] == 1.
    assert result["start"] == pytest.approx(.6)
    assert result["length"] == pytest.approx(.4)
    assert result["total_length"] == pytest.approx(.65)
    a, b = result["zones"]
    assert a["reattached"] and a["start"] == pytest.approx(.15)
    assert b["start"] == result["start"]
    assert "до кромки" in separation_text(result)


@pytest.mark.parametrize("signs", [[1., -1., 1., 1., 1.], [-1., -1., 1., 1., 1.], [-1.] * 10])
def test_unresolved_or_stagnation_is_not_counted_as_detachment(signs):
    result = flap_separation(_case(signs))
    assert result["status"] == "unresolved"
    assert result["length"] is None and not result["zones"]


def test_attached_absent_missing_and_invalid_do_not_masquerade_as_each_other():
    p = _case([1.] * 10)
    r = flap_separation(p)
    assert r["status"] == "attached" and r["start"] is None and r["length"] == 0.
    p.field_ctx["states"][0][:, 0] = 0.
    assert flap_separation(p)["status"] == "unresolved"
    p.field_ctx["states"][0] = None
    r = flap_separation(p)
    assert r["status"] == "unavailable" and r["length"] is None
    p.field_ctx["elements"] = p.field_ctx["elements"][1:]
    assert "закрылка" in separation_text(flap_separation(p))


def test_real_nlr7301_flap_from_source_contour():
    elements = load_multi(Path(__file__).resolve().parents[1] / "examples" / "nlr7301_gap26.dat")
    # Use the actual wall edges, orient clockwise as a RANS hole. Construct
    # face data only, with one synthetic adjacent cell per boundary edge.
    from types import SimpleNamespace
    nodes = elements[1].coords()[:-1][::-1].copy()
    count = len(nodes)
    idx = np.arange(count)
    vector = np.roll(nodes, -1, axis=0) - nodes
    size = np.linalg.norm(vector, axis=1)
    t = vector / size[:, None]
    n = np.column_stack((t[:, 1], -t[:, 0]))
    center = nodes + .5 * vector
    mesh = SimpleNamespace(nodes=nodes, face_nodes=np.column_stack((idx, np.roll(idx, -1))),
                           face_cells=np.column_stack((idx, -np.ones(count, int))), n_cells=count,
                           face_tag=np.ones(count), face_body=np.ones(count), face_area=size,
                           face_normal=n, face_center=center, centroid=center - n * 1e-5)
    te = nodes[-1]
    le = nodes[np.argmax(np.linalg.norm(nodes - te, axis=1))]
    xi = (center - le) @ (te - le) / np.dot(te - le, te - le)
    state = np.zeros((count, 5))
    state[:, 0], state[:, 3] = 1., 2.
    state[:, 1:3] = t * (.1 * (.68 - xi))[:, None]
    p = SimpleNamespace(field_ctx=dict(elements=elements, mesh=mesh, states=[state]), method="rans")
    result = flap_separation(p)
    assert result["start"] == pytest.approx(.68, abs=1e-5)
    assert result["length"] == pytest.approx(.32, abs=1e-5)

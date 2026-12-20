"""Synthetic NACA 0012. Flat tip and finite trailing edge for coarse tetrahedra."""
from math import cos, pi, sqrt
from pathlib import Path

from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire, BRepBuilderAPI_MakeFace
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.GeomAPI import GeomAPI_Interpolate
from OCP.gp import gp_Pnt, gp_Vec
from OCP.TColgp import TColgp_HArray1OfPnt
from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
from OCP.Interface import Interface_Static


def profile_wire():
    # Coordinates in mm. Add a quadratic wedge of total thickness 20 mm at TE.
    p = TColgp_HArray1OfPnt(1, 81)
    for i in range(-40, 41):
        x = (1-cos(pi*i/40))/2
        y = .6*(.2969*sqrt(x)-.1260*x-.3516*x**2+.2843*x**3-.1036*x**4) + .01*x*x
        p.SetValue(i+41, gp_Pnt(1000*x, 1000*y*(1 if i>0 else -1), 0))
    fit = GeomAPI_Interpolate(p, False, 1.e-7)
    fit.Perform()
    wire = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(fit.Curve()).Edge(),
                                   BRepBuilderAPI_MakeEdge(fit.Curve().EndPoint(), fit.Curve().StartPoint()).Edge())
    return wire.Wire()


def wing():
    return BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(profile_wire(), True).Face(), gp_Vec(0,0,2000)).Shape()


if __name__ == "__main__":
    for unit in ("MM", "M"):
        writer = STEPControl_Writer()
        Interface_Static.SetCVal_s("write.step.unit", unit)
        writer.Model().SetWriteLengthUnit(1000. if unit=="M" else 1.)
        writer.Transfer(wing(), STEPControl_AsIs)
        writer.Write(str(Path(__file__).with_name("wing_"+unit.lower()+".step")))

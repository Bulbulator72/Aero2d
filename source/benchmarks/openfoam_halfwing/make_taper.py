"""Generate a synthetic swept wing in millimetres using the blunt reference profile."""
from math import sin, cos, radians
from pathlib import Path
from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.gp import gp_Trsf, gp_Pnt, gp_Vec, gp_Ax1, gp_Dir
from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
from OCP.TopoDS import TopoDS
from benchmarks.openfoam_halfwing.make_step import profile_wire


def wing(angle=0.):
    root = profile_wire()
    tr = gp_Trsf()
    a = radians(angle)
    tr.SetRotation(gp_Ax1(gp_Pnt(0,0,0),gp_Dir(0,0,1)),a)
    tr.SetScaleFactor(.7)
    tr.SetTranslationPart(gp_Vec(550+175*(1-cos(a)),-175*sin(a),2000))
    tip = TopoDS.Wire_s(BRepBuilderAPI_Transform(root,tr,True).Shape())
    loft = BRepOffsetAPI_ThruSections(True,True)
    loft.AddWire(root)
    loft.AddWire(tip)
    loft.Build()
    return loft.Shape()


if __name__=="__main__":
    for angle,name in [(0,"swept"),(4,"twisted")]:
        writer = STEPControl_Writer()
        writer.Transfer(wing(angle), STEPControl_AsIs)
        writer.Write(str(Path(__file__).with_name(f"wing_{name}.step")))

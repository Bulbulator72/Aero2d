"""Generate a synthetic swept wing in millimetres using the blunt reference profile."""
from pathlib import Path
from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.gp import gp_Trsf, gp_Pnt, gp_Vec
from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
from OCP.TopoDS import TopoDS
from benchmarks.openfoam_halfwing.make_step import profile_wire


def wing():
    root = profile_wire()
    tr = gp_Trsf()
    tr.SetScale(gp_Pnt(0,0,0),.7)
    tr.SetTranslationPart(gp_Vec(550,0,2000))
    tip = TopoDS.Wire_s(BRepBuilderAPI_Transform(root,tr,True).Shape())
    loft = BRepOffsetAPI_ThruSections(True,True)
    loft.AddWire(root)
    loft.AddWire(tip)
    loft.Build()
    return loft.Shape()


if __name__=="__main__":
    writer = STEPControl_Writer()
    writer.Transfer(wing(), STEPControl_AsIs)
    writer.Write(str(Path(__file__).with_name("wing_swept.step")))

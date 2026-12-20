"""Synthetic full-span two-body import fixture, not a validation geometry."""
from math import radians
from pathlib import Path
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform, BRepBuilderAPI_MakeFace
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TopoDS import TopoDS
from benchmarks.openfoam_halfwing.make_step import profile_wire, wing


def make(path):
    tr = gp_Trsf()
    tr.SetRotation(gp_Ax1(gp_Pnt(0,0,0), gp_Dir(0,0,1)), radians(-15))
    tr.SetScaleFactor(.3)
    tr.SetTranslationPart(gp_Vec(1050,-35,0))
    wire = TopoDS.Wire_s(BRepBuilderAPI_Transform(profile_wire(),tr,True).Shape())
    flap = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(wire,True).Face(),gp_Vec(0,0,2000))
    writer = STEPControl_Writer()
    for part in (wing(), flap.Shape()):
        writer.Transfer(part, STEPControl_AsIs)
    writer.Write(str(path))


if __name__ == "__main__":
    make(Path(__file__).with_name("wing_flap.step"))

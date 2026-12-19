"""Initial turbulence fields for the normalized incompressible Aero2D case."""
import json
import math
from pathlib import Path
import re

SA_RC = "SpalartAllmarasRC"
SA_MODELS = frozenset(("SpalartAllmaras", SA_RC))

MODELS = {
    "kOmegaSST": ("k-ω SST", ("k","omega")),
    "SpalartAllmaras": ("Spalart–Allmaras (SA)", ("nuTilda",)),
    SA_RC: ("Spalart–Allmaras RC (Spalart–Shur)", ("nuTilda",)),
    "kOmega": ("k-ω (стандартная)", ("k","omega")),
}
DEFAULT_MODEL="kOmegaSST"

def read_model(case):
    s=(Path(case)/"constant/turbulenceProperties").read_text(encoding="utf-8")
    s=re.sub(r"(?s)/\*.*?\*/|//[^\n]*","",s)
    items=re.findall(r"\bRASModel\s+(\w+)\s*;",s)
    if len(items)!=1 or items[0] not in MODELS:
        raise ValueError("Поддерживаются только модели OpenFOAM SST, SA, SA-RC и стандартная k-ω.")
    return items[0]

def fields_for(model):
    return ("Ux","Uy","p")+MODELS[model][1]

def checkpoint_fields(model):
    return ("U","p","nut","phi")+MODELS[model][1]

def validate_inlet(model,tu,ratio,sa_ratio):
    if model not in MODELS:
        raise ValueError("Неизвестная модель турбулентности OpenFOAM.")
    if model in SA_MODELS:
        if not math.isfinite(sa_ratio) or not 1e-6<=sa_ratio<=1000:
            raise ValueError("Введите ν̃/ν для SA (от 1e-6 до 1000).")
    elif not all(math.isfinite(x) for x in (tu,ratio)) or not 0<tu<=30 or ratio<=0:
        raise ValueError("OpenFOAM: укажите 0 < Tu ≤ 30% и положительное μt/μ.")

def configure_model(case,model,*,tu=0.1,ratio=0.1,sa_ratio=3):
    from .openfoam_bridge import header
    from .sst_inlet import sst_inlet_coefficients
    case=Path(case)
    validate_inlet(model,tu,ratio,sa_ratio)
    previous=read_model(case)
    boundary=(case/"constant/polyMesh/boundary").read_text(encoding="ascii")
    patches=dict(re.findall(r"\b(\w+)\s*\{\s*type\s+(\w+)\s*;",boundary))
    walls=[x for x,v in patches.items() if v=="wall"]
    if not walls or set(patches)!=set(walls+["farfield","frontAndBack"]) or patches.get("frontAndBack")!="empty":
        raise ValueError("Сменить модель можно только в 2D-проекте, подготовленном Aero2D.")
    ctrl=(case/"system/controlDict").read_text(encoding="utf-8")
    re_ctrl=re.search(r"\bmagUInf\s+([^;\s]+);",ctrl)
    if re_ctrl is None or float(re_ctrl[1])!=1:
        raise ValueError("Смена модели требует нормированного проекта Aero2D (U∞=1).")
    tr=(case/"constant/transportProperties").read_text(encoding="ascii")
    found=re.search(r"\bnu\s+(?:\[[^\]]+\]\s*)?([^;\s]+);",tr)
    if not found or not (math.isfinite(nu:=float(found[1])) and nu>0):
        raise ValueError("Не найдена положительная кинематическая вязкость.")
    def inlet(q):
        return f"type inletOutlet; inletValue uniform {q:.15g}; value uniform {q:.15g};"
    def field(name,dims,val,wall,outer):
        if not math.isfinite(val) or val<=0:
            raise ValueError("Невозможно вычислить положительное начальное поле турбулентности.")
        bc="".join(f" {w} {{ {wall} }}\n" for w in walls)
        return header("volScalarField",name)+(
            f"dimensions {dims};\ninternalField uniform {val:.15g};\nboundaryField\n"
            f"{{\n{bc} farfield {{ {outer} }}\n frontAndBack {{ type empty; }}\n}}\n")
    vdim="[0 2 -1 0 0 0 0]"
    initial={}
    if model in SA_MODELS:
        nt=nu*sa_ratio
        # fv1 = chi^3 / (chi^3 + Cv1^3), stock Cv1=7.1.
        nut=nt*sa_ratio**3/(sa_ratio**3+7.1**3)
        initial["nuTilda"]=field("nuTilda",vdim,nt,"type fixedValue; value uniform 0;",inlet(nt))
        wall="nutLowReWallFunction"
    else:
        k,omega=sst_inlet_coefficients(tu,ratio,1/nu)
        nut=nu*ratio
        initial["k"]=field("k","[0 2 -2 0 0 0 0]",k,"type kqRWallFunction; value uniform 0;",inlet(k))
        initial["omega"]=field("omega","[0 0 -1 0 0 0 0]",omega,
                               f"type omegaWallFunction; value uniform {omega:.15g};",inlet(omega))
        wall="nutLowReWallFunction"
    initial["nut"]=field("nut",vdim,nut,f"type {wall}; value uniform 0;","type calculated; value uniform 0;")
    schemes=case/"system/fvSchemes"
    content=schemes.read_text(encoding="utf-8")
    for field_name in MODELS[model][1]:
        if not re.search(rf"\bdiv\(phi,{field_name}\)",content):
            content,n=re.subn(r"\bdivSchemes\s*\{",lambda m:m[0]+f"\n div(phi,{field_name}) bounded Gauss upwind;",content)
            if n!=1:
                raise ValueError("Не найден однозначный блок divSchemes.")
    if model==SA_RC and "div(phiRC,S)" not in content:
        content,n=re.subn(r"\bdivSchemes\s*\{",lambda m:m[0]+"\n div(phiRC,S) Gauss linear;",content)
        if n!=1:
            raise ValueError("SA-RC: не найден однозначный блок divSchemes.")
    sol=case/"system/fvSolution"
    solution=sol.read_text(encoding="utf-8").replace("(U|k|omega)","(U|k|omega|nuTilda)")
    if "(U|k|omega|nuTilda)" not in solution:
        raise ValueError("Для смены модели нужны линейные настройки проекта Aero2D.")
    for factor in ("0.5","0.4"):
        old=f"U { '0.65' if factor=='0.5' else '0.55'}; k {factor}; omega {factor}; }}"
        solution=solution.replace(old,old[:-1]+f"nuTilda {factor}; }}")
    tp=case/"constant/turbulenceProperties"
    if previous!=model:
        # Keep standard coefficients when changing model, avoiding unrelated RAS overrides.
        s=header("dictionary","turbulenceProperties")+f"simulationType RAS;\nRAS {{ RASModel {model}; turbulence on; printCoeffs on; }}\n"
    else:
        s=tp.read_text(encoding="utf-8")
    for name in set().union(*(value[1] for value in MODELS.values())):
        if name not in initial:
            (case/"0"/name).unlink(missing_ok=True)
    for name,v in initial.items():
        (case/"0"/name).write_text(v,encoding="ascii")
    if model in SA_MODELS:
        (case/"0/nut").write_text(initial["nut"], encoding="ascii")
    tp.write_text(s,encoding="utf-8")
    schemes.write_text(content,encoding="utf-8")
    sol.write_text(solution,encoding="utf-8")
    path=case/"input-aero2d.json"
    data=json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    data.update(model=model,tu_percent=None if model in SA_MODELS else tu,
                viscosity_ratio=None if model in SA_MODELS else ratio,
                sa_ratio=sa_ratio if model in SA_MODELS else None)
    path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")

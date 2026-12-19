"""Load the explicitly selected SA-RC model, not an ordinary SA fallback."""
from pathlib import Path
import re
import shutil

NAME = "libincompressibleSpalartAllmarasRC"
MARKER = re.compile(r"(?m)^libs \([^\n]*\); // Aero2D SA-RC\n")

def configure_plugin(case, enabled, *, mingw=False):
    case=Path(case)
    path=case/"system/controlDict"
    old=path.read_text(encoding="utf-8")
    new=MARKER.sub("",old)
    if enabled:
        lib=NAME+(".dll" if mingw else ".so")
        if mingw:
            bundled=Path(__file__).with_name("openfoam_plugins")/lib
            if not bundled.is_file():
                raise RuntimeError("SA-RC: нет библиотеки для OpenFOAM v2312 MinGW. Обычная SA не будет запущена вместо неё.")
            dest=case/lib
            if not dest.is_file() or dest.read_bytes()!=bundled.read_bytes():
                shutil.copyfile(bundled,dest)
            lib="./"+lib
        # Both solvers load top-level libs before constructing the turbulence model.
        if re.search(r"(?m)^\s*libs\s*\(",new):
            # Aero2D's only other libs entries have 'type ...; libs (...)' on their line
            # or are indented in function-object blocks. A competing top-level block
            # should not be silently overwritten. 
            if re.search(r"(?m)^libs\s*\(",new):
                raise ValueError("SA-RC: в controlDict уже есть пользовательский блок libs.")
        # Keep the FOAM header first.
        ending=new.find("}",new.find("FoamFile"))
        if ending<0:
            raise ValueError("SA-RC: не найден заголовок controlDict.")
        new=new[:ending+1]+f'\nlibs ("{lib}"); // Aero2D SA-RC\n'+new[ending+1:].lstrip("\n")
    if new!=old:
        path.write_text(new,encoding="utf-8")

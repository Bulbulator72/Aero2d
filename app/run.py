"""Start the Windows CPU build, installing only the bundled packages on first use."""
from __future__ import annotations

import hashlib
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import traceback

APP = Path(__file__).resolve().parent
INSTALL = APP / "install"
ENV = APP / "env"
PYTHON = ENV / "Scripts" / "python.exe"
READY = ENV / ".ready"
HOME = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Aero2D"
DATA = HOME / "UserData"
VC_SHA256 = "cc0ff0eb1dc3f5188ae6300faef32bf5beeba4bdd6e8e445a9184072096b713b"
COMMIT = "52f48136aaf4d33b9a754fe5dd75f901c13e18df"
FILES = {"aero2d/__init__.py": "3ea8acba7b3dab5b11f2ddbbef6e7329f90ed4d47037fc3930b056b6d9efaf4f", "aero2d/_cblock_closed.py": "dfac3306db60fef2d78f2f2c33847cf821934dc9d4a2f6ecd1640768d5eec2f4", "aero2d/_cblock_slot.py": "8ad8e6ad54286f361ef59e0c998c94991d96224c53d2e57d20a7ad2ca6c59649", "aero2d/_native_cpu.py": "7599adde7d25f65824065eca861426f8e78c774874472639256b4c64262773e3", "aero2d/_structured_layers.py": "9269ea275b2c8ae15322fea85d840aa4777f7a82a453dc45206e18f3b5862e86", "aero2d/_structured_refine.py": "ee5006b7184b2fff1527ed6448588e1b308c8ed82908748e102cda3157e48e7a", "aero2d/adaptive_rans.py": "0a13603730c8b9dbb61fed6e7d7e3f6b39cfdaba76ae362bad4acf187e71954f", "aero2d/allquad.py": "29714acbcbb5fd71376c39e2eec49ce22e3ce93a87a3c734d699e2eecb5d02f3", "aero2d/animate.py": "314756658e0481177b512ce9534754a8e5854dd6df763276eccc5d7ed97e8e9f", "aero2d/bilu.py": "477c7f7ae167faaaa34e485485b6041ac5d12a201a081893566b92c85c9176b3", "aero2d/blclosure.py": "a5c710647d2b80522653c5e47d659f3c873fed98025f3df0899efb96e247605a", "aero2d/brush_check.py": "f0b7e7bf38355bd11722c50300a8c3a4be45d6eb34d1334740aad082b9a87d36", "aero2d/cblock.py": "073f0b25916d4f548ee751c7abe0cc6b190cdc0d3375363ac282e883183b4cc5", "aero2d/contour_checks.py": "8a77095f9d5549b5bb2a54ff3dc1e51b436fed11f0f772a8561164c5f5fb8f1c", "aero2d/controls.py": "2da6b1b27f861d34649c68a90b4d542074b273b9512ce3716160b5cd9018b1c6", "aero2d/core.py": "3001ed9e4e45bf5822d659b1e2a07ff684721d67b82cefcebdd7cdab009d34d3", "aero2d/data/airfoils/n63010a.dat": "3bd7cd6f926e111230d34d5b91fe7093e16b3672e45823086e7e108fbe4513af", "aero2d/data/airfoils/n63012a.dat": "83617a663733b1ad37d84fa5ca7194ff7eb478f9f48622b4fc7bf1fca0814ed4", "aero2d/data/airfoils/n63015a.dat": "a68bfd9e8eddd88d26f4be1eead568d18d638a6cabc117de549ed6e0860248c5", "aero2d/data/airfoils/n64008a.dat": "28c8fb2e3c313a4d4835f6007426950d9c308e1781cf70b0da39e7798b2a937d", "aero2d/data/airfoils/n64012.dat": "0dd60bc3c3262d5411a600070d8436c7670893d1b8fc34ee3476c5650f170b8e", "aero2d/data/airfoils/n64012a.dat": "b426364a571e3614065f261b61622949d8ff6c842a1aeefc8c0d58174f1d2149", "aero2d/data/airfoils/n64015.dat": "068131c9a4ef933062d43e61f9c96118f41cf50ce6511334a0465591cf835d73", "aero2d/data/airfoils/n64015a.dat": "61d31241416196d72c3108f188c56628ea1c2eef55c0543d820107070975ea88", "aero2d/data/airfoils/n66021.dat": "23bd40a69f2e63053eb3804f73a3409defe7afc4d82f286190db73999086f276", "aero2d/data/airfoils/naca633018.dat": "4edb5eb4ef9793139b4d7f68b5c278c1f9a255af10a6163680a5d7c69de3c923", "aero2d/data/airfoils/naca64a010.dat": "d11d118b0ba8729ce32c79b15fb9281144c24cfe2aa96390f7fa1a4a9c90f9cf", "aero2d/data/native/aero2d_cpu.dll": "5d604f49c3cff0e7b8e1226dc68b8f23b26e3ae0c67689d6926623de585f4bb7", "aero2d/euler.py": "b81221211a3a65f8940e40be475c22a0992b92cb84991654376eb5218f27b6e3", "aero2d/field.py": "aa7675ebcb1a91a6e9dff6383191cbfebc953122b2024b2665fff686a11fe001", "aero2d/geometry.py": "1efaa2425056f71a7ac07ebe9d21fdb9d76af7d7d91fa7d3ecf4a2a5ea3e5add", "aero2d/grid.py": "4913192a4d45508115f6859c53d2ea077caab28e09d0e1628a52406b007941f0", "aero2d/gui.py": "f5fabd8babaa26a0bb1e5e75857fcc7bb371689486233f40c3e76ee5379d2a14", "aero2d/gui_inverse.py": "19275ebd60bb615c041f2f04873201d649803d4592bbce7b85b3c4b90b39e0de", "aero2d/gui_mesh_brush.py": "7508b7d70200c8033c1c82b7081e292e207cf3562b5962f7ea08177d7467324f", "aero2d/gui_theme.py": "4520be3f0e41d442bf423c724af5ace2301aacbdf7e66520fd863dc654185781", "aero2d/icem_cgrid_envelope.py": "a92e01cb116430c4e049136cf386de1f413ff55d44ef308eea963cd4bc02495c", "aero2d/icem_cgrid_reference.py": "c9e87dfdf1ddb6ed479407ca0cf39ea08ef9f404652e3565f241464405f52539", "aero2d/icem_cgrid_separator.py": "b765532d34956577c7f010172ba1a1bc6e2b5bf8406baa3a9c1c8a1c0f6d1d8c", "aero2d/icem_cgrid_wakes.py": "9a0992edb1cff3d54452395341d5cc1d9fc0b03e5f2890b5d3668dd3a77740dd", "aero2d/icem_cgrid_wall_refine.py": "21a14bfe0936910a92069367ad981eb120b22a58307a8f2b4d946554a74d116d", "aero2d/icem_elastic.py": "1582d08b51c23048e0b9a6579243669ac13eae08bf95ca357e677f15df121bae", "aero2d/icem_mesh.py": "0a78aeebc28a27cfe6d9f573dc2626128c112500fe4ce3ae45eeacb10c6d2874", "aero2d/icem_multi.py": "85f6d9c5a8966673c4019dbc6c3836b92733b62c816bdc49d99ab7a8738b10e9", "aero2d/icem_ogrid.py": "4bc42f026fc4991984d169b71aa7f9fe4b629695c7aaefae5f59f866aa5a33ac", "aero2d/icem_ogrid_exterior.py": "d2c3ab97c27a6d825fec552ecb10244ab75c2318e99b68df53a28ea8b66d4e87", "aero2d/icem_ogrid_layers.py": "dd34bc5e8d2b2bf3a77439c8e77ad91b7ef16f34272e34efcb3e240930c62e54", "aero2d/icem_ogrid_refine.py": "f9df9228f6a1ac504e8dba7e57a75e6510ad313ad6c8ea5089c46fffa24c0f9c", "aero2d/icem_ogrid_wake.py": "8c40f73e472fd25f716f44ac7fe944ee7fdacd44fab8d8924c7c9d8d46eff41f", "aero2d/icem_pairing.py": "9b98fb6785749726b2cffc825991a49e1b33ea49d7714d0ab658aabd88d3b9c3", "aero2d/icem_quality.py": "1f2ff67d27e512f1916f669b0a97eff854cac53313e191889f71053d2048702e", "aero2d/icem_radial.py": "126894f32087037f05c564f3b9329bca4b2a544a88ebfe0db8c3dd59b5154f46", "aero2d/icem_single.py": "862bba21c34960c6394bc230d35ec9fc50b13109d1286fb3d7271bb240722e8d", "aero2d/implicit.py": "61c950e4a480a5130d23f3cd22ea6baf83c63ffddc7af71d7ae95d47fd890969", "aero2d/inverse_design.py": "be3f3ae03002052c9e46755d8d1ad735aa15a464dfbd73a1fd30ba4c1283e0a5", "aero2d/krylov.py": "6834d72437dd3dfa40b0edd91d4f8ebd333d1dc069b9cc3ba61be661fe443ceb", "aero2d/local_refine.py": "b30f86d8734a98b72825742be2d5f0c12c7e98de721b4c998b5d467852f9d798", "aero2d/mesh_brush.py": "48ec64cdce2d09b8f4cc61dd0476ad1c9c1787c5a2fef2002a2ef852ec48a6e9", "aero2d/mesh_check.py": "5e7f0cfe5e939f19fc676f702483e74b8a72ae1c303d0b1669e1b7c9be6515f2", "aero2d/mesh_diagnostics.py": "fefa9e60f991cbb6954015bfd3c188707591858ecf16d4529a8fcd1c446fe4b3", "aero2d/mesh_sections.py": "08b144bbfeaa35a9b236fb849d8fe01c770d93533f2e30e9efbaa079cf487660", "aero2d/multi.py": "25eaca7aac64036cedfe13ed6b62f5660cc41afdf9fa7e67bd001abef2e357f7", "aero2d/mviscous.py": "cb2785969fa602bc9dd5e5bcc7cc61b5228a1cbe4ca9f17a6cc04dd7c814ffb6", "aero2d/panel.py": "a7f1b33721b79bc82158335cc1d0af23a91c6c9241d3a589e4cfc512d5cd86c7", "aero2d/parallel.py": "a5473941efbd97cbb0f5fe7f71782426b6d3ebeeed84242e435a01b4e9803d07", "aero2d/plot_theme.py": "28ca21b858c8650bfbca5d8aad192d11307640aced54c23767ee5cc40a3b2d1e", "aero2d/rans.py": "8271d73606019ece7e5fdf4dd9e99c384681acd9b5fa4345afec609620756a19", "aero2d/rans_block_index.py": "8e42defd2ddd88ff92e346d110d8779413cd4ee68aef4901da5abb6c2f415b7f", "aero2d/rans_mesh.py": "4528f288273b2aebb8bf3d3429d74f4f66bb998be8d111c2c2a5ae08d7333d13", "aero2d/residual_window.py": "17b896876a487d7ef260e48a1d3cbf3158e7dcb0699f007c91a4627735f97cbd", "aero2d/separation.py": "caa13a2781c49ef2702c668e779778e093296098851bca226b670947e141c933", "aero2d/sources.py": "ee33928b79fbfc6e2727c800281d40c82909aa2fa6402c2ab91d9a2c9d63a676", "aero2d/sst_inlet.py": "28c00166a79a5038b77286933d503808629bfd28f22c8f267d1a9cfadaeb5923", "aero2d/structured_mesh.py": "346d5fc56c35144bab84c7d815694424bb7012c7997039ce3d2ca37b44abc185", "aero2d/viscous.py": "9272f78d767043c62adcfa71eee9b55780fef06371fb6b022f758663dcf7fd15", "aero2d/wall_distance.py": "7957c701569d654b5f4a4eac16631253bf1fff4d08adde7b144bf77d6165beed", "aero2d/wall_lines.py": "dd1f1770a491d86dadf88a5d34193f9ed66ed4fbba22b0281a5db0a48139509f", "aero2d/wall_yplus.py": "4e4ac91f686a3d75a587c4cf8cc9260d9e0b1ae66b85c15bb5a784ca03c4b8a3", "install/requirements.lock": "4fed143e15dbc4c5e3d9119867f402a713fae7827d8294a01f3fc16ee82a5ed9"}


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(APP))
    sys.dont_write_bytecode = True
    os.environ["MPLCONFIGDIR"] = str(HOME / "Cache" / "matplotlib")
    os.environ["AERO2D_JAX_CACHE"] = str(HOME / "Cache" / "jax")
    os.environ["JAX_PLATFORMS"] = "cpu"
    for name, digest in FILES.items():
        path = APP / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Файл {name} отсутствует или повреждён. Распакуйте весь архив заново.")


def install():
    import venv

    if sys.version_info[:2] != (3, 12) or sys.maxsize < 2**32 or sys.prefix != sys.base_prefix:
        raise RuntimeError("Нужен базовый Python 3.12 x64 с Tcl/Tk.")
    if not (INSTALL / "requirements.lock").is_file():
        raise RuntimeError("Не хватает установочных файлов. Распакуйте весь архив заново.")
    print("Создаю локальное окружение Python в папке программы…", flush=True)
    # This directory belongs only to the extracted copy. Never search for or
    # rename a virtual environment from an earlier installation.
    venv.EnvBuilder(with_pip=True, symlinks=False).create(ENV)
    command = [str(PYTHON), "-I", "-B", "-X", "utf8"]
    pip = command + ["-m", "pip", "--isolated", "--disable-pip-version-check", "--no-cache-dir"]
    subprocess.run(pip + ["install", "--no-input", "--no-index", "--only-binary=:all:",
                           "--require-hashes", "--find-links", str(INSTALL),
                           "--no-compile", "--progress-bar", "off",
                           "-r", str(INSTALL / "requirements.lock")], check=True)
    subprocess.run(pip + ["check"], check=True)
    print("Проверяю запуск окна, JAX и Gmsh…", flush=True)
    subprocess.run(command + [str(APP / "run.py"), "--check"], check=True)
    READY.write_text(sys.version.split()[0], encoding="ascii")
    print("Готово. Для следующих запусков используйте Aero2D.bat.", flush=True)


def open_app(check=False):
    from aero2d import gui, __version__
    if Path(gui.__file__).resolve() != APP / "aero2d" / "gui.py":
        raise RuntimeError("Загружена другая копия Aero2D.")
    gui.App.AUTOSAVE = str(DATA / "aero2d_autosave.a2d")
    gui.App.SETTINGS = str(DATA / ".aero2d_gui.json")
    print(f"Aero2D {__version__} ({COMMIT[:10]})  |  {gui.App.AUTOSAVE}", flush=True)
    if not check:
        gui.main()
        return

    import gmsh
    import jax
    import jax.numpy as jnp
    from aero2d import rans, gui_mesh_brush
    from aero2d._native_cpu import native_status
    from scipy.sparse.linalg import gmres
    from inspect import signature
    window = gui.App()
    try:
        window.withdraw()
        window.update_idletasks()
        if not hasattr(window, "mesh_brush"):
            raise RuntimeError("В окне отсутствует кисть сгущения.")
    finally:
        window.destroy()
    if "rtol" not in signature(gmres).parameters:
        raise RuntimeError("Эта версия SciPy не поддерживает gmres(rtol).")
    gmsh.initialize(["gmsh", "-nopopup"], readConfigFiles=False)
    try:
        gmsh.model.add("Aero2D")
    finally:
        gmsh.finalize()
    jax.config.update("jax_enable_x64", True)
    u = jnp.array([2., 3.], dtype=jnp.float64)
    v = jax.jit(lambda x: jnp.dot(x, x))(u)
    if v.dtype != jnp.float64 or float(v) != 13. or jax.default_backend() != "cpu":
        raise RuntimeError("Не прошла проверка вычислений JAX CPU FP64.")
    status = native_status()
    if os.environ.get("AERO2D_REQUIRE_NATIVE") == "1" and status["backend"] != "native-float64":
        raise RuntimeError(f"Не прошла проверка нативного ILU. {status.get('reason')}")
    print("Tk, Gmsh, JAX CPU FP64, RANS и кисть доступны. ILU:", status["backend"])


def main():
    try:
        prepare()
        if sys.argv[1:] == ["--install"]:
            install()
        else:
            open_app(check=sys.argv[1:] == ["--check"])
        return 0
    except Exception as exc:
        details = traceback.format_exc()
        print(details, file=sys.stderr)
        try:
            path = HOME / "last-error.log"
            path.write_text(details, encoding="utf-8-sig")
            print("Отчёт об ошибке:", path)
        except OSError:
            pass
        if (isinstance(exc, (ImportError, OSError, subprocess.CalledProcessError))
                and (INSTALL / "vc_redist.x64.exe").is_file()
                and hashlib.sha256((INSTALL / "vc_redist.x64.exe").read_bytes()).hexdigest() == VC_SHA256):
            print(r"При ошибке загрузки DLL запустите app\install\vc_redist.x64.exe и повторите запуск.")
        return 1


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())

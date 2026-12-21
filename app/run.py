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
HOME = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Aero2D_OpenFOAM_Preview"
DATA = HOME / "UserData"
VC_SHA256 = "cc0ff0eb1dc3f5188ae6300faef32bf5beeba4bdd6e8e445a9184072096b713b"
COMMIT = "bfa05a55620fee563a7f29e44c69e33a7aae6156"
FILES = {"aero2d/__init__.py": "fcfa0da478af36dc2e70f4cc8bf4ee895bd99a4d1ff6559716d0223108b2ec0c", "aero2d/_cblock_closed.py": "e7d63f904e897af71beb4033bf94915146a2b4fc06d84a3e40ee079146b4e24f", "aero2d/_cblock_slot.py": "6b6bafb305ac98fd34ea3d852fb7f5f0621f633b6f8a37d02e519f1cf0245fc9", "aero2d/_native_cpu.py": "ca6d4eed67367120f53b0a3a13c45e1e50393101311f08e47a3cef9006f13b84", "aero2d/_structured_layers.py": "9269ea275b2c8ae15322fea85d840aa4777f7a82a453dc45206e18f3b5862e86", "aero2d/_structured_refine.py": "ee5006b7184b2fff1527ed6448588e1b308c8ed82908748e102cda3157e48e7a", "aero2d/adaptive_rans.py": "0a13603730c8b9dbb61fed6e7d7e3f6b39cfdaba76ae362bad4acf187e71954f", "aero2d/allquad.py": "29714acbcbb5fd71376c39e2eec49ce22e3ce93a87a3c734d699e2eecb5d02f3", "aero2d/animate.py": "314756658e0481177b512ce9534754a8e5854dd6df763276eccc5d7ed97e8e9f", "aero2d/bilu.py": "ab6e8042cfe6cc6b27f8d64663c12325816ef38c097f4825139f3c38768b7d0a", "aero2d/blclosure.py": "a5c710647d2b80522653c5e47d659f3c873fed98025f3df0899efb96e247605a", "aero2d/brush_check.py": "f0b7e7bf38355bd11722c50300a8c3a4be45d6eb34d1334740aad082b9a87d36", "aero2d/cblock.py": "bf37a9b27e59f01791ab6dfbc6014f33d4bf1f491f6ee1ca47bbd505b9703304", "aero2d/contour_checks.py": "8a77095f9d5549b5bb2a54ff3dc1e51b436fed11f0f772a8561164c5f5fb8f1c", "aero2d/controls.py": "2da6b1b27f861d34649c68a90b4d542074b273b9512ce3716160b5cd9018b1c6", "aero2d/core.py": "0899bb16463f7ea199966c1af8fe9be21395d8bea4eebaa4d9dc2baace37089a", "aero2d/data/airfoils/n63010a.dat": "3bd7cd6f926e111230d34d5b91fe7093e16b3672e45823086e7e108fbe4513af", "aero2d/data/airfoils/n63012a.dat": "83617a663733b1ad37d84fa5ca7194ff7eb478f9f48622b4fc7bf1fca0814ed4", "aero2d/data/airfoils/n63015a.dat": "a68bfd9e8eddd88d26f4be1eead568d18d638a6cabc117de549ed6e0860248c5", "aero2d/data/airfoils/n64008a.dat": "28c8fb2e3c313a4d4835f6007426950d9c308e1781cf70b0da39e7798b2a937d", "aero2d/data/airfoils/n64012.dat": "0dd60bc3c3262d5411a600070d8436c7670893d1b8fc34ee3476c5650f170b8e", "aero2d/data/airfoils/n64012a.dat": "b426364a571e3614065f261b61622949d8ff6c842a1aeefc8c0d58174f1d2149", "aero2d/data/airfoils/n64015.dat": "068131c9a4ef933062d43e61f9c96118f41cf50ce6511334a0465591cf835d73", "aero2d/data/airfoils/n64015a.dat": "61d31241416196d72c3108f188c56628ea1c2eef55c0543d820107070975ea88", "aero2d/data/airfoils/n66021.dat": "23bd40a69f2e63053eb3804f73a3409defe7afc4d82f286190db73999086f276", "aero2d/data/airfoils/naca633018.dat": "4edb5eb4ef9793139b4d7f68b5c278c1f9a255af10a6163680a5d7c69de3c923", "aero2d/data/airfoils/naca64a010.dat": "d11d118b0ba8729ce32c79b15fb9281144c24cfe2aa96390f7fa1a4a9c90f9cf", "aero2d/data/halfwing/0/U": "98c4e246b96b1ccf0c2d175c27a61c3322f1042a056fe2995d47965879c5c611", "aero2d/data/halfwing/0/k": "b44ea45981b5a2f9b2d2814a4ccebe47ec9ed91e0285b2e752e0061e689fb95d", "aero2d/data/halfwing/0/nut": "1bed0dd0a4789ebcb8789e063a2df7282795b2ff6a1929cf060b3a44dd59f7ff", "aero2d/data/halfwing/0/omega": "608d29aa38a9d6e9d189147f65b899d72fa6afce19f658ec1f921c0fc46c6724", "aero2d/data/halfwing/0/p": "c0410af97521d6b682cf7e5c0b9bfe503f1b3e0ea8e4dc6f94aaa924079d67ff", "aero2d/data/halfwing/constant/transportProperties": "afe7ae1ff52b2262efd601dbb05a8e136263045ff562624323d78d072e99b9c0", "aero2d/data/halfwing/constant/turbulenceProperties": "46bd4201136a717cd8c0ba8f2ef78e24e41f478cfdd4ba06625e6c94ee0ef474", "aero2d/data/halfwing/system/controlDict": "1ba35306a3b27f1c3ca70ec35557b63022c342b7e56110b58a975c4423dc570d", "aero2d/data/halfwing/system/fvSchemes": "9e5e081e3d60e44551812c1dc421d15f1c7a4f4aaf51342285e562c66e5d6450", "aero2d/data/halfwing/system/fvSolution": "ef7916a6d68bad8e320c96a08ed52a5f4f335c9e7a69e8852749dfd8ccf40449", "aero2d/data/native/aero2d_cpu.dll": "5d604f49c3cff0e7b8e1226dc68b8f23b26e3ae0c67689d6926623de585f4bb7", "aero2d/data/native/aero2d_cpu_parallel.dll": "d4c97df4301754c6128054a4b2d8dfef77b6158aa2975032a98774e281da4fb6", "aero2d/domain_ilu_experiment.py": "0de28ecba232b41930266c59212821e5dc20e0ff65b182a6bc090d228fd7a923", "aero2d/euler.py": "b81221211a3a65f8940e40be475c22a0992b92cb84991654376eb5218f27b6e3", "aero2d/field.py": "aa7675ebcb1a91a6e9dff6383191cbfebc953122b2024b2665fff686a11fe001", "aero2d/fluent_import.py": "a05b3929464f00817bee4db2a165b96372e92e43367f40567a4405035cf922d6", "aero2d/fluent_mesh.py": "a133eb50ad0e68f9d7c6a82373b32c7e26d52f421662a4aecf0b075bbed046a0", "aero2d/geometry.py": "1efaa2425056f71a7ac07ebe9d21fdb9d76af7d7d91fa7d3ecf4a2a5ea3e5add", "aero2d/grid.py": "4913192a4d45508115f6859c53d2ea077caab28e09d0e1628a52406b007941f0", "aero2d/gui.py": "7d4a69c183bc3107b500c198ad0688a746d7158000436754c2e4cb9b09f666ea", "aero2d/gui_inverse.py": "19275ebd60bb615c041f2f04873201d649803d4592bbce7b85b3c4b90b39e0de", "aero2d/gui_mesh_brush.py": "905f58e7d69b8081d39d212681ea8007ece66b4aff4bfed3349a3cd37e9cd40b", "aero2d/gui_openfoam.py": "26634e36720c3f0a8c8ad7f10f5373b94a3e53f369028dd0f9f830540e50f985", "aero2d/gui_openfoam_live.py": "b2276f9521097dc446e76b06261fec669f14dd3d212bccd844b1a85fad9324c0", "aero2d/gui_profile_points.py": "eba056fb7353a193e5e8483dd5110d1bab0dd89f6770fb16fd776f26214c9fd2", "aero2d/gui_theme.py": "4520be3f0e41d442bf423c724af5ace2301aacbdf7e66520fd863dc654185781", "aero2d/gui_wing.py": "b18640e1a02351661e8b84571e7c1811e178e6282bb8aba7685137076e2bb522", "aero2d/gui_wing_quality.py": "e9fce6399b3cb939b467ba6c73399f4e5252f43fd6c5758e790a9b9c9a10a890", "aero2d/gui_wing_results.py": "4481c7f69b1fefec2c760ca4a1a2e371d3b03ad5fa3d51c6d3666bc3745d94fe", "aero2d/icem_cgrid_envelope.py": "a92e01cb116430c4e049136cf386de1f413ff55d44ef308eea963cd4bc02495c", "aero2d/icem_cgrid_reference.py": "c9e87dfdf1ddb6ed479407ca0cf39ea08ef9f404652e3565f241464405f52539", "aero2d/icem_cgrid_separator.py": "b765532d34956577c7f010172ba1a1bc6e2b5bf8406baa3a9c1c8a1c0f6d1d8c", "aero2d/icem_cgrid_wakes.py": "9a0992edb1cff3d54452395341d5cc1d9fc0b03e5f2890b5d3668dd3a77740dd", "aero2d/icem_cgrid_wall_refine.py": "21a14bfe0936910a92069367ad981eb120b22a58307a8f2b4d946554a74d116d", "aero2d/icem_elastic.py": "1582d08b51c23048e0b9a6579243669ac13eae08bf95ca357e677f15df121bae", "aero2d/icem_mesh.py": "0a78aeebc28a27cfe6d9f573dc2626128c112500fe4ce3ae45eeacb10c6d2874", "aero2d/icem_multi.py": "85f6d9c5a8966673c4019dbc6c3836b92733b62c816bdc49d99ab7a8738b10e9", "aero2d/icem_ogrid.py": "4bc42f026fc4991984d169b71aa7f9fe4b629695c7aaefae5f59f866aa5a33ac", "aero2d/icem_ogrid_exterior.py": "d2c3ab97c27a6d825fec552ecb10244ab75c2318e99b68df53a28ea8b66d4e87", "aero2d/icem_ogrid_layers.py": "dd34bc5e8d2b2bf3a77439c8e77ad91b7ef16f34272e34efcb3e240930c62e54", "aero2d/icem_ogrid_refine.py": "f9df9228f6a1ac504e8dba7e57a75e6510ad313ad6c8ea5089c46fffa24c0f9c", "aero2d/icem_ogrid_wake.py": "8c40f73e472fd25f716f44ac7fe944ee7fdacd44fab8d8924c7c9d8d46eff41f", "aero2d/icem_pairing.py": "9b98fb6785749726b2cffc825991a49e1b33ea49d7714d0ab658aabd88d3b9c3", "aero2d/icem_quality.py": "1f2ff67d27e512f1916f669b0a97eff854cac53313e191889f71053d2048702e", "aero2d/icem_radial.py": "126894f32087037f05c564f3b9329bca4b2a544a88ebfe0db8c3dd59b5154f46", "aero2d/icem_single.py": "862bba21c34960c6394bc230d35ec9fc50b13109d1286fb3d7271bb240722e8d", "aero2d/implicit.py": "61c950e4a480a5130d23f3cd22ea6baf83c63ffddc7af71d7ae95d47fd890969", "aero2d/inverse_design.py": "be3f3ae03002052c9e46755d8d1ad735aa15a464dfbd73a1fd30ba4c1283e0a5", "aero2d/krylov.py": "6834d72437dd3dfa40b0edd91d4f8ebd333d1dc069b9cc3ba61be661fe443ceb", "aero2d/local_refine.py": "b30f86d8734a98b72825742be2d5f0c12c7e98de721b4c998b5d467852f9d798", "aero2d/mesh_brush.py": "48ec64cdce2d09b8f4cc61dd0476ad1c9c1787c5a2fef2002a2ef852ec48a6e9", "aero2d/mesh_check.py": "5e7f0cfe5e939f19fc676f702483e74b8a72ae1c303d0b1669e1b7c9be6515f2", "aero2d/mesh_diagnostics.py": "fefa9e60f991cbb6954015bfd3c188707591858ecf16d4529a8fcd1c446fe4b3", "aero2d/mesh_sections.py": "08b144bbfeaa35a9b236fb849d8fe01c770d93533f2e30e9efbaa079cf487660", "aero2d/multi.py": "25eaca7aac64036cedfe13ed6b62f5660cc41afdf9fa7e67bd001abef2e357f7", "aero2d/mviscous.py": "cb2785969fa602bc9dd5e5bcc7cc61b5228a1cbe4ca9f17a6cc04dd7c814ffb6", "aero2d/openfoam_bridge.py": "fb0901eec115520925f60c71803fa01f0c72371d10d722749c3faeac4dd6e584", "aero2d/openfoam_field.py": "beb3ce5971e622b3c098c02134a60d5edc2cf36fde9a736a0cbe1fd28b7f7d03", "aero2d/openfoam_initial.py": "ef43f9bc64ebbc4c7d906d69e489f03bc32553bfd86b9d2d715678369c9ad998", "aero2d/openfoam_live.py": "e5036c328eb94f8d1d0733003ff0fda28510ebd7398f20956513d47cf115fac2", "aero2d/openfoam_monitor.py": "d564844ac95c5d84cb046466002e3fe90075889de87d3089ea670adc0a5351c6", "aero2d/openfoam_overlays.py": "5b77be3ef71d332a6f014e5d6be4a1d1676d2b2e01443c91d04444b1c82c7394", "aero2d/openfoam_plugins/libincompressibleSpalartAllmarasRC.dll": "5efd2c4feae6b3826a2cdb1a29ff3947c82161e02141b44edd29e276cf44c763", "aero2d/openfoam_resume.py": "5380433e1d91add878f1d0b610d87c5fe72774c9f4a0db0320d91a77f7fe47f1", "aero2d/openfoam_sarc.py": "51afb78d5c42d8b0b8536296bbc17c33444415a6f3d67d0a3cb52e04f23c76a3", "aero2d/openfoam_stop.py": "c309cb8258fa764deaee94dc7effde82e59478657619c6c9a9f4c26feafb7ab9", "aero2d/openfoam_tab.py": "c0f34806fe047eb42d1d2d8dc4ceb79e9e68e929e08f31a944618b337c98d463", "aero2d/openfoam_table.py": "19d3ab6b702f69a61edc4c2ce97934f3ed29d451eaa15adc8f322cb0fc593e83", "aero2d/openfoam_turbulence.py": "b38946ebae7ef7720cd09cb6b5950d75df91f71ea34239b55344b67b42a99430", "aero2d/openfoam_wall_drag.py": "fb39c639ed788d9c44b55b87b0e1374fcbd5456d2193d504d7a3cf6fb6333054", "aero2d/panel.py": "a7f1b33721b79bc82158335cc1d0af23a91c6c9241d3a589e4cfc512d5cd86c7", "aero2d/parallel.py": "a5473941efbd97cbb0f5fe7f71782426b6d3ebeeed84242e435a01b4e9803d07", "aero2d/plot_theme.py": "28ca21b858c8650bfbca5d8aad192d11307640aced54c23767ee5cc40a3b2d1e", "aero2d/profile_points.py": "26da424426f3bc302a643381984ea699fd2036175ef8ddd0c7a9c9f4b8c25823", "aero2d/rans.py": "fd68c7f2496791982e25c8307ed256e4c4ea9fc5147c0e198e77a1cd81f81e6a", "aero2d/rans_block_index.py": "8e42defd2ddd88ff92e346d110d8779413cd4ee68aef4901da5abb6c2f415b7f", "aero2d/rans_initialization.py": "fe2f4017b50a7d9c5237d1992441e7f0b5154401f44bae55fb182a41da67b772", "aero2d/rans_mesh.py": "1da2881cc162b8b09c688d0d7eaa6ad3b9cc5c3914e20c83282eeeb8125ed140", "aero2d/residual_window.py": "17b896876a487d7ef260e48a1d3cbf3158e7dcb0699f007c91a4627735f97cbd", "aero2d/separation.py": "caa13a2781c49ef2702c668e779778e093296098851bca226b670947e141c933", "aero2d/sources.py": "ee33928b79fbfc6e2727c800281d40c82909aa2fa6402c2ab91d9a2c9d63a676", "aero2d/sst_inlet.py": "28c00166a79a5038b77286933d503808629bfd28f22c8f267d1a9cfadaeb5923", "aero2d/structured_mesh.py": "346d5fc56c35144bab84c7d815694424bb7012c7997039ce3d2ca37b44abc185", "aero2d/viscous.py": "9272f78d767043c62adcfa71eee9b55780fef06371fb6b022f758663dcf7fd15", "aero2d/wall_distance.py": "7957c701569d654b5f4a4eac16631253bf1fff4d08adde7b144bf77d6165beed", "aero2d/wall_lines.py": "dd1f1770a491d86dadf88a5d34193f9ed66ed4fbba22b0281a5db0a48139509f", "aero2d/wall_yplus.py": "4e4ac91f686a3d75a587c4cf8cc9260d9e0b1ae66b85c15bb5a784ca03c4b8a3", "aero2d/wing_auto.py": "833b302f97ff2385d5b7549b06da418cff78345d3bb280251acf7b0b3da0b0bc", "aero2d/wing_cad.py": "142b34521944c321403e98b3cb0c1e98f86b26f255ac18880e909f9b49192014", "aero2d/wing_cases.py": "bff479eff394fac8e0180a8ea2136cdbca726d8998d7beba0576122c156420e6", "aero2d/wing_cblock.py": "d7969d9887c8d3fd10728a861117496ccef4289bb69653f89ce816a67bf004dc", "aero2d/wing_determinants.py": "dde3572d15055dbe50c9f2a4d883ef52d49542521ec782fd2d23c34fb4f89402", "aero2d/wing_flap.py": "e9bce1248eaaadc94c105f20696d72e4121b0404351c02e641dc209c0f3973e6", "aero2d/wing_foam.py": "cceb6d950d9166c5b4ee9b56f2165419142b35cdeb7014b759e84eb15ed13d0c", "aero2d/wing_history.py": "74c0c5439bd1f26ca390eb9a31f0c070c134b407bd860b85385ece9251581142", "aero2d/wing_import.py": "1ed3b929250a95c778d3393b267d9cbc298030c8b1e5f001a69dddc98b5ef96a", "aero2d/wing_layers.py": "2e558025f5e27689417267930a0b65682a54b15e5a209f39f1fa77f3fceacca3", "aero2d/wing_matching.py": "fde174fd885df9265c3472af3ae0d32cae478e157a9bdef2dfab6b2dd7bc233d", "aero2d/wing_mesh.py": "7a48353d8fe0a37ccae6bb38cde528ffedd4cbe56d47a6626d97a2ac3ef575f5", "aero2d/wing_quality.py": "a28faab3bae0ea01b46c8c2e28d411c16f21f3735c9bad70f0fbca7dc1c2a536", "aero2d/wing_refine.py": "47ced3811ccf3558b12eb8525d6ff6a69c7ed0692a650e59bcf6334320215f30", "aero2d/wing_results.py": "05b0ceb1fabf6ce3d943df7dc43138435b2615bb36fba4d464ee9bee0dec212b", "aero2d/wing_run.py": "3c1b5d19eea2cc0f9591b4313776c7d463d3425bf82c720adf2bd54eb32793b0", "aero2d/wing_start.py": "743be20cae6481206e4a027769616b108ed669176a0baaaf76297c0e7f296fc5", "aero2d/wing_view.py": "6a5eef50145fb4042fb57dce88be431c7789793e9715296843f2ff094850a932", "install/requirements.lock": "5b9886981c9f3888f9f5ff5154bfb1131bd4d6e80ab1d4a02d5e5e71ba4a3da3"}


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
    gui.App.AUTOSAVE = str(DATA / "aero2d_local_ilu_autosave.a2d")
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
        from aero2d import wing_cad, wing_foam
        from aero2d.gui_wing import WingWindow
        wing = WingWindow(window)
        wing.withdraw()
        example = APP.parent / "source/benchmarks/openfoam_halfwing/wing_mm.step"
        body, = wing_cad.load(example).bodies
        wing_cad.solid(body)
        for name in ("0/U", "0/p", "0/k", "0/omega", "0/nut", "constant/transportProperties",
                     "constant/turbulenceProperties", "system/controlDict", "system/fvSchemes", "system/fvSolution"):
            if not (wing_foam.TEMPLATE / name).is_file():
                raise RuntimeError(f"Нет шаблона OpenFOAM {name}")
        print("3D STEP + OpenFOAM templates OK", wing_cad.bounds(body))
        wing.destroy()
        window.update_idletasks()
        if not hasattr(window, "mesh_brush"):
            raise RuntimeError("В окне отсутствует кисть сгущения.")
        if not hasattr(window, "profile_points"):
            raise RuntimeError("В окне отсутствует редактор точек контура.")
        # Import/export now share a packed row in a separate file panel.
        # A packed widget has no grid row; compare layout only within its parent.
        import_button = window.mesh_import_button
        export_button = window.mesh_export_button
        points_toolbar = window.profile_points.toolbar
        if (import_button.master != export_button.master
                or import_button.master == points_toolbar.master
                or any(not widget.winfo_manager()
                       for widget in (import_button, export_button, points_toolbar))):
            raise RuntimeError("Нарушена компоновка кнопок сетки и редактора точек контура.")
        if window.solver_settings()["initialization"] != "freestream":
            raise RuntimeError("Нарушена настройка инициализации по умолчанию.")
        window.rans_initialization.set("Потенциальная")
        if window.solver_settings()["initialization"] != "potential":
            raise RuntimeError("Переключатель инициализации не отвечает.")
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

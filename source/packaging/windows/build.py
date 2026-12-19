"""Build an offline x64 CPU kit from the committed tree and a hash-locked runtime."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def locked_file(cache, name, spec, fetch):
    if Path(name).name != name or not name.endswith((".whl", ".exe")):
        raise ValueError(f"Bad runtime path {name}")
    file = cache / name
    if not file.exists() and fetch:
        if not spec["url"].startswith("https://"):
            raise ValueError(name)
        with urlopen(spec["url"], timeout=120) as response:
            data = response.read()
        if sha(data) != spec["sha256"]:
            raise ValueError(f"Download hash mismatch for {name}")
        cache.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data)
    data = file.read_bytes()
    if sha(data) != spec["sha256"]:
        raise ValueError(f"Runtime hash mismatch for {name}")
    return data


def build(cache, output, fetch=False):
    revision = git("rev-parse", "HEAD").decode().strip()
    if git("status", "--porcelain", "--", "aero2d", "packaging/windows").strip():
        raise ValueError("Commit runtime and packaging changes before building")
    # Use the committed bytes even on hosts with a CRLF checkout.
    data = git("-c", "core.autocrlf=false", "archive", "--format=zip", revision)
    with zipfile.ZipFile(BytesIO(data)) as archive:
        files = {"app/"+n: archive.read(n) for n in archive.namelist()
                 if re.fullmatch(r"aero2d/[^/]+\.py|aero2d/data/halfwing/[^/]+/[^/]+|aero2d/data/airfoils/[^/]+\.dat|aero2d/data/native/aero2d_cpu(?:_parallel)?\.dll|aero2d/openfoam_plugins/[^/]+\.dll", n)}
        template = archive.read("packaging/windows/run.py.in").decode()
        launcher = archive.read("packaging/windows/Aero2D.bat").decode()
        runtime = json.loads(archive.read("packaging/windows/runtime.json"))
        lock = archive.read("packaging/windows/requirements.lock")
        dll = json.loads(archive.read("aero2d/data/native/aero2d_cpu.dll.json"))
    if sha(files["app/aero2d/data/native/aero2d_cpu.dll"]) != dll["binary_sha256"]:
        raise ValueError("Native module hash mismatch")
    version = re.search(rb'^__version__ = "([^"]+)"', files["app/aero2d/__init__.py"], re.M)[1].decode()
    if set(re.findall(r"sha256:([a-f0-9]{64})", lock.decode())) != {
            v["sha256"] for n, v in runtime.items() if n.endswith(".whl")}:
        raise ValueError("Requirements and wheels differ")
    files["app/install/requirements.lock"] = lock
    hashes = {name[4:]: sha(content) for name, content in files.items()}
    files["app/run.py"] = template.replace("__COMMIT__", revision).replace("__FILE_HASHES__", json.dumps(hashes)).encode()
    files["Aero2D.bat"] = launcher.replace("\r\n", "\n").replace("\n", "\r\n").encode()
    for name, spec in runtime.items():
        files["app/install/"+name] = locked_file(cache, name, spec, fetch)
    # Preserve the complete checkout for development, separate from the verified runtime.
    with zipfile.ZipFile(BytesIO(data)) as archive:
        files.update({"source/" + n: archive.read(n) for n in archive.namelist() if not n.endswith("/")})
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x") as z:
        for name, content in sorted(files.items()):
            info = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            # Wheels and installers already contain compressed data. Storing files
            # verbatim avoids different deflate streams across zlib builds.
            z.writestr(info, content, compress_type=zipfile.ZIP_STORED)
    manifest = {n: sha(v) for n, v in sorted(files.items())}
    with zipfile.ZipFile(output) as z:
        if len(set(n.casefold() for n in z.namelist())) != len(files) or {
                n: sha(z.read(n)) for n in z.namelist()} != manifest:
            raise ValueError("Archive verification failed")
    report = dict(commit=revision, version=version, sha256=sha(output.read_bytes()), files=manifest)
    output.with_suffix(".manifest.json").write_bytes((json.dumps(report, indent=2)+"\n").encode("utf-8"))
    print(output, version, revision, report["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="directory with the pinned wheels and installers")
    parser.add_argument("output", type=Path)
    parser.add_argument("--fetch", action="store_true", help="download missing runtime files by pinned URL")
    args = parser.parse_args()
    build(args.cache, args.output, args.fetch)

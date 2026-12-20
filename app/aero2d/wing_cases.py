"""Per-user parent directory for new 3D cases. Never reuse a case."""
import json
import os
from pathlib import Path
import tempfile


def load(settings):
    try:
        path = json.loads(settings.read_text(encoding="utf-8"))["root"]
        if isinstance(path,str) and path and Path(path).is_absolute():
            return Path(path)
    except (OSError,ValueError,TypeError,KeyError):
        pass
    return None


def save(settings,root):
    settings.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=settings.parent,delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_text(json.dumps({"root":str(root)}),encoding="utf-8")
        os.replace(tmp,settings)
    finally:
        tmp.unlink(missing_ok=True)


def validate(path):
    root = Path(path).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Выбран файл вместо папки")
    if not str(root).isascii():
        raise ValueError("Для OpenFOAM нужен путь латиницей")
    if any(c.isspace() for c in str(root)):
        raise ValueError("OpenFOAM не поддерживает пробелы в пути кейса")
    if any(c in str(root) for c in "\"'$;{}"):
        raise ValueError("В пути OpenFOAM недопустимы кавычки и символы $ ; { }")
    # Probe actual directory creation, including Windows ACLs and network drives.
    with tempfile.TemporaryDirectory(dir=root,prefix="wing_probe_"):
        pass
    return root

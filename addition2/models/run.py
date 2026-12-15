"""Shared inference context and final-checkpoint command entry point."""
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path
import tempfile
ROOT=Path(__file__).resolve().parent

def sha256(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as dest:
        json.dump(value, dest, indent=2, allow_nan=False)
        dest.write("\n")
    Path(dest.name).replace(path)


@dataclass
class Run:
    model: dict
    build: Path
    tables: Path
    smoke: bool
    threads: int

    def asset(self, key):
        return ROOT / self.model[key]

    def table(self, mode):
        return str(self.tables / (mode + ".bin")) if mode in ("hp", "lp") else ""


def versions():
    result = {}
    for name in ("numpy", "onnxruntime", "ai-edge-litert", "tokenizers", "pillow", "pyarrow"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return result



if __name__ == '__main__':
    from evaluation.evaluate import main
    main()

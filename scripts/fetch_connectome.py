"""Fetch exactly the three pinned FlyWire model files, without repository history."""

import hashlib
import json
from pathlib import Path
import shutil
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
DEST = Path("/home/mark/tmp/human-fly/sources/flywire-v783")


def hashes(path: Path):
    size = path.stat().st_size
    blob = hashlib.sha1(f"blob {size}\0".encode())
    sha256 = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            blob.update(block)
            sha256.update(block)
    return {"bytes": size, "git_blob_sha1": blob.hexdigest(), "sha256": sha256.hexdigest()}


def main():
    pins = json.loads((ROOT / "configs/connectome-assets.json").read_text())
    DEST.mkdir(parents=True, exist_ok=True)
    manifest = {"commit": pins["commit"], "files": {}}
    for name, pin in pins["files"].items():
        path = DEST / name
        if not path.exists():
            url = f"https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/{pins['commit']}/{name}"
            part = path.with_suffix(path.suffix + ".part")
            with urllib.request.urlopen(url, timeout=30) as response, part.open("wb") as out:
                shutil.copyfileobj(response, out)
            found = hashes(part)
            if any(found[k] != v for k, v in pin.items()):
                raise RuntimeError(f"Pinned file mismatch: {name}")
            part.replace(path)
        found = hashes(path)
        if any(found[k] != v for k, v in pin.items()):
            raise RuntimeError(f"Cached file mismatch: {name}")
        manifest["files"][name] = found
        print(name, json.dumps(found), flush=True)
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

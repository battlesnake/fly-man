"""Fetch pinned public sources/checkpoints into the project's scratch directory."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import urllib.request
import zipfile


ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path("/home/mark/tmp/human-fly")
PINS = json.loads((ROOT / "configs/assets.json").read_text())


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(variant="legs"):
    source = SCRATCH / "sources/msgym"
    source.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        git("clone", "--no-checkout", PINS["msgym"]["url"], str(source))
        git("-C", str(source), "checkout", "--detach", PINS["msgym"]["commit"])
    if git("-C", str(source), "rev-parse", "HEAD") != PINS["msgym"]["commit"]:
        raise RuntimeError("Existing msgym checkout is not at the pinned revision")
    if git("-C", str(source), "status", "--porcelain", "--untracked-files=no", "--ignore-submodules=all"):
        raise RuntimeError("Existing source contains tracked changes; preserve and inspect them")
    body = source / "msgym/MS-Human-700"
    # A cancelled recursive clone can leave a registered submodule with no HEAD.
    if (body / ".git").exists():
        head = subprocess.run(["git", "-C", str(body), "rev-parse", "--verify", "HEAD"], capture_output=True)
        if head.returncode:
            if any(p.name != ".git" for p in body.iterdir()):
                raise RuntimeError("Incomplete submodule contains files; inspect before repair")
            git("-C", str(body), "fetch", "origin", PINS["msgym"]["model_submodule_commit"])
            git("-C", str(body), "checkout", "--detach", PINS["msgym"]["model_submodule_commit"])
    git("-C", str(source), "submodule", "update", "--init", "--recursive")
    if git("-C", str(body), "rev-parse", "HEAD") != PINS["msgym"]["model_submodule_commit"]:
        raise RuntimeError("Body submodule does not match its pin")
    asset = PINS[f"locomotion_{variant}_teacher"]
    teacher_name = "LocomotionLegs" if variant == "legs" else "LocomotionFull"
    archive = SCRATCH / "downloads" / f"{teacher_name}.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        part = archive.with_suffix(".zip.part")
        with urllib.request.urlopen(asset["url"], timeout=30) as response, part.open("wb") as out:
            shutil.copyfileobj(response, out)
        if digest(part) != asset["sha256"]:
            raise RuntimeError("Downloaded teacher checksum differs from the pin")
        part.replace(archive)
    if digest(archive) != asset["sha256"]:
        raise RuntimeError("Cached teacher checksum differs from the pin")
    target = (SCRATCH / "sources/checkpoints").resolve()
    with zipfile.ZipFile(archive) as contents:
        for entry in contents.infolist():
            path = (target / entry.filename).resolve()
            if not path.is_relative_to(target) or (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise RuntimeError("Unsafe archive entry")
            if entry.is_dir():
                path.mkdir(parents=True, exist_ok=True)
                continue
            data = contents.read(entry)
            if path.exists() and path.read_bytes() != data:
                raise RuntimeError(f"Preserving modified checkpoint file: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_bytes(data)
    print(json.dumps({"msgym": str(source), "teacher": str(target / teacher_name),
                      "archive_sha256": asset["sha256"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("legs", "full"), default="legs")
    main(parser.parse_args().variant)
